//! Renderer-side access to published geometry and its draw receipts.

use std::mem::size_of;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::super::mirrors::{MeshMirror, Mirrors};
use super::frames::PassPins;
use super::stream_error;
use crate::error::RenderError;
use crate::uniforms::{MAX_LOCAL_SHADOW_LAYERS, MAX_SHADOW_CASCADES};
use engine_core::Projection;
use engine_core::glam::{Mat4, Vec3, Vec4};

use super::Renderer;
use crate::handle::{MeshHandle, NodeHandle, Scoped};
use crate::scene::Scene;
use crate::streaming::Reservation;
use crate::streaming::geometry::{
    CutPage, GeometryInfo, GeometrySample, GeometryStats, ReceiptFallback, ResidentCut,
};
use crate::streaming::session::{FrameId, GeometryCandidate, SessionError, StreamSession};
use crate::streaming::texture::{CookedError, TextureRuntime};

pub(in crate::renderer) struct GeometryDrawPin {
    pub(super) slot: usize,
    pub(in crate::renderer) candidate: GeometryCandidate,
    pub(in crate::renderer) vertices: Range<u32>,
    pub(in crate::renderer) indices: Range<u32>,
    pub(in crate::renderer) color: bool,
}

impl Renderer {
    /// Returns the current paged geometry status for a mesh in this Scene.
    pub fn geometry_info(&self, scene: &Scene, mesh: Scoped<MeshHandle>) -> Option<GeometryInfo> {
        let handle = scene.resolve(mesh).ok()?;
        scene.paged_mesh(handle)?;
        let streaming = self.streaming.as_ref()?;
        let cooked = streaming.cooked.as_ref()?;
        if cooked.scene_id != Some(scene.id())
            || streaming.session.device_generation() != Some(cooked.generation)
        {
            return None;
        }
        cooked.geometry.as_ref()?.info(handle)
    }

    /// The device generation and revision of the current per-mesh geometry diagnostics.
    ///
    /// This changes independently of aggregate transfer and draw counters.
    #[doc(hidden)]
    pub fn geometry_diagnostics_revision(&self) -> Option<(u64, u64)> {
        let streaming = self.streaming.as_ref()?;
        let cooked = streaming.cooked.as_ref()?;
        if streaming.session.device_generation() != Some(cooked.generation) {
            return None;
        }
        Some((cooked.generation, cooked.geometry.as_ref()?.info_revision()))
    }

    /// Returns current-generation residency and upload counts for paged geometry.
    pub fn geometry_stats(&self) -> Option<GeometryStats> {
        let streaming = self.streaming.as_ref()?;
        let cooked = streaming.cooked.as_ref()?;
        if streaming.session.device_generation() != Some(cooked.generation) {
            return None;
        }
        let mut stats = cooked.geometry.as_ref()?.stats();
        stats.flushed_bytes = cooked
            .uploads
            .geometry_flushed
            .bytes
            .load(Ordering::Relaxed);
        stats.flushed_pages = cooked
            .uploads
            .geometry_flushed
            .pages
            .load(Ordering::Relaxed);
        stats.submitted_bytes = cooked
            .uploads
            .geometry_submitted
            .bytes
            .load(Ordering::Relaxed);
        stats.submitted_pages = cooked
            .uploads
            .geometry_submitted
            .pages
            .load(Ordering::Relaxed);
        let [main, depth, directional, local] = cooked.geometry_work;
        [stats.main_draw_calls, stats.main_triangles] = main;
        [stats.depth_draw_calls, stats.depth_triangles] = depth;
        [
            stats.directional_shadow_draw_calls,
            stats.directional_shadow_triangles,
        ] = directional;
        [stats.local_shadow_draw_calls, stats.local_shadow_triangles] = local;
        Some(stats)
    }

    pub(in crate::renderer) fn geometry_receipt_overflow(&self, reads: &super::DrawReads) -> bool {
        self.streaming
            .as_ref()
            .and_then(|streaming| streaming.recording.as_ref())
            .is_some_and(|recording| !reads.geometry_fits_empty(&recording.frame))
    }

    pub(in crate::renderer) fn relieve_geometry_receipt(
        &mut self,
        cut: &ResidentCut,
        reads: &super::DrawReads,
        view: super::ReceiptView,
        try_roots: bool,
    ) -> Result<bool, RenderError> {
        let Some(streaming) = self.streaming.as_mut() else {
            return Ok(false);
        };
        let Some(recording) = streaming.recording.as_ref() else {
            return Ok(false);
        };
        if reads.geometry_fits_empty(&recording.frame) {
            return Ok(false);
        }
        let stamp = streaming.geometry_receipt_stamp(view);
        let runtime = streaming
            .cooked
            .as_mut()
            .and_then(|cooked| cooked.geometry.as_mut())
            .ok_or_else(|| stream_error(SessionError::FrameState))?;
        let epoch = cut.epoch();
        let roots_only = if try_roots {
            reads.detail_relief(&recording.frame, |mesh| runtime.root_page_count(mesh))
        } else {
            Vec::new()
        };
        let changed = !roots_only.is_empty()
            && runtime
                .limit_receipt(
                    &streaming.session,
                    epoch,
                    roots_only.into_iter(),
                    ReceiptFallback::RootsOnly,
                )
                .map_err(stream_error)?;
        if changed {
            streaming.geometry_receipt_view = Some(stamp);
        }
        if !changed || runtime.cut().epoch() == epoch {
            let victim = reads
                .suppression_victim(&recording.frame)
                .ok_or_else(|| stream_error(SessionError::Capacity))?;
            let suppressed = runtime
                .limit_receipt(
                    &streaming.session,
                    epoch,
                    std::iter::once(victim),
                    ReceiptFallback::Suppress,
                )
                .map_err(stream_error)?;
            if suppressed {
                streaming.geometry_receipt_view = Some(stamp);
            }
            if !suppressed || runtime.cut().epoch() == epoch {
                return Err(stream_error(SessionError::Capacity));
            }
        }
        streaming.clear_capacity_block();
        Ok(true)
    }

    pub(in crate::renderer) fn record_geometry_paint(
        &mut self,
        scene: &Scene,
        cut: &ResidentCut,
        work: [[u64; 2]; 4],
        extent: [u32; 2],
        shadows: ShadowProjections,
    ) -> Result<(), RenderError> {
        let streaming = self
            .streaming
            .as_mut()
            .ok_or_else(|| stream_error(SessionError::FrameState))?;
        let recording = streaming
            .recording
            .as_mut()
            .ok_or_else(|| stream_error(SessionError::FrameState))?;
        recording
            .frame
            .record_geometry_paint(scene.id(), scene.revision(), cut.epoch(), work)
            .map_err(stream_error)?;
        let cooked = streaming
            .cooked
            .as_mut()
            .ok_or_else(|| stream_error(SessionError::FrameState))?;
        let stamp = GeometryViewStamp {
            scene: scene.id(),
            revision: scene.revision(),
            epoch: cut.epoch(),
            view: cooked.views.selected,
            extent,
        };
        let frame = recording.frame.id();
        let views = cooked
            .geometry_views
            .as_mut()
            .ok_or_else(|| stream_error(SessionError::FrameState))?;
        views.record(stamp, shadows, frame)?;
        Ok(())
    }

    pub(in crate::renderer) fn advance_geometry_demand(&mut self, scene: &Scene) -> bool {
        let Some(streaming) = &mut self.streaming else {
            return false;
        };
        let Some(cooked) = &mut streaming.cooked else {
            return false;
        };
        let (Some(runtime), Some(views)) = (&mut cooked.geometry, &mut cooked.geometry_views)
        else {
            return false;
        };
        let Some(view) = views.active_mut() else {
            return false;
        };
        if !view.accepted
            || view.complete
            || view.stamp.scene != scene.id()
            || view.stamp.revision != scene.revision()
            || view.stamp.epoch != runtime.cut().epoch()
        {
            return false;
        }
        let slot = view.stamp.view;
        if runtime.begin_view(slot, !view.begun).is_err() {
            return false;
        }
        view.begun = true;
        let extent = view.stamp.extent;
        let camera = scene.camera();
        let aspect = extent[0] as f32 / extent[1] as f32;
        let (perspective, near) = match camera.projection {
            Projection::Perspective { near, .. } => (true, near),
            Projection::Orthographic { near, .. } => (false, near),
        };
        let main = ViewProjection {
            view: camera.view_matrix(),
            projection: camera.projection_matrix(aspect),
            extent,
            perspective,
            near,
        };
        for _ in 0..cooked.limits.max_view_samples {
            let local_start = 1 + MAX_SHADOW_CASCADES;
            let projection = match view.layer {
                0 => Some(main),
                layer if layer < local_start => view.shadows.directional[layer - 1],
                layer if layer < local_start + MAX_LOCAL_SHADOW_LAYERS => {
                    view.shadows.local[layer - local_start]
                }
                _ => {
                    view.complete = true;
                    runtime.finish_view(&streaming.session, slot, true);
                    return false;
                }
            };
            let row = match (view.layer, projection) {
                (_, None) => None,
                (0, Some(_)) => self.draws.get(view.draw).map(|draw| {
                    let color = self
                        .mirrors
                        .materials
                        .get(draw.material as usize)
                        .and_then(Option::as_ref)
                        .and_then(|material| material.gpu.as_ref())
                        .is_some_and(|material| material.state.color_write);
                    (draw.mesh, draw.node, draw.instances, color, color)
                }),
                (layer, Some(_)) => {
                    let (draws, bit) = if layer < local_start {
                        (&self.shadow_draws, layer - 1)
                    } else {
                        (&self.local_shadow_draws, layer - local_start)
                    };
                    draws.get(view.draw).map(|draw| {
                        (
                            draw.mesh,
                            draw.node,
                            draw.instances,
                            draw.mask & (1_u32 << bit) != 0,
                            false,
                        )
                    })
                }
            };
            let Some((projection, (mesh, node, instances, used, color))) = projection.zip(row)
            else {
                if !runtime.spend_view_scan(slot) {
                    return true;
                }
                view.layer += 1;
                view.draw = 0;
                view.instance = 0;
                continue;
            };
            let placement = self
                .mirrors
                .paged_meshes
                .get(&mesh)
                .filter(|mesh| used && runtime.cut().pages(mesh.handle).is_some())
                .zip(scene.nodes.live_generation(node))
                .zip(scene.nodes.get_by_index(node));
            let Some(((mesh, generation), placement)) = placement else {
                if !runtime.spend_view_scan(slot) {
                    return true;
                }
                view.draw += 1;
                view.instance = 0;
                continue;
            };
            let transform = match &placement.instances {
                Some(instances) => {
                    placement.transform * instances[view.instance as usize].transform
                }
                None => placement.transform,
            };
            let node = NodeHandle::from_raw_parts(node, generation);
            let sample = GeometrySample {
                view: slot,
                mesh: mesh.handle,
                node,
                instance: view.instance,
                placement: scene.placement_key(node, view.instance),
                population_revision: scene.population_revision(),
                model: transform,
                view_matrix: projection.view,
                projection: projection.projection,
                extent: projection.extent,
                perspective: projection.perspective,
                near: projection.near,
                bias: scene.lod_bias(),
                color,
            };
            if !runtime.observe(sample) {
                return true;
            }
            view.instance += 1;
            if view.instance == instances {
                view.draw += 1;
                view.instance = 0;
            }
        }
        true
    }

    pub(in crate::renderer) fn geometry_cut(&self) -> Option<Arc<ResidentCut>> {
        Some(self.streaming.as_ref()?.geometry_runtime()?.cut_snapshot())
    }
}

#[derive(Clone, Copy, PartialEq)]
struct ViewProjection {
    view: Mat4,
    projection: Mat4,
    extent: [u32; 2],
    perspective: bool,
    near: f32,
}

#[derive(Default, PartialEq)]
pub(in crate::renderer) struct ShadowProjections {
    directional: [Option<ViewProjection>; MAX_SHADOW_CASCADES],
    local: [Option<ViewProjection>; MAX_LOCAL_SHADOW_LAYERS],
}

impl ShadowProjections {
    pub(in crate::renderer) fn new(
        directional: Option<&(super::super::shadows::Cascades, u32)>,
        local: Option<&super::super::local_shadows::LocalShadowPlan>,
    ) -> Self {
        let mut result = Self::default();
        if let Some((cascades, size)) = directional {
            for (dest, fit) in result
                .directional
                .iter_mut()
                .zip(&cascades.fits[..cascades.count])
            {
                // Orthographic projected error needs the actual texel scale, and
                // rotating into the light view preserves the model's linear stretch.
                let scale = 2.0 / (fit.texel * *size as f32);
                *dest = Some(ViewProjection {
                    view: Mat4::IDENTITY,
                    projection: Mat4::from_scale(Vec3::new(scale, scale, 1.0)),
                    extent: [*size; 2],
                    perspective: false,
                    near: 0.0,
                });
            }
        }
        if let Some(plan) = local {
            let size = plan.size();
            for (dest, matrix) in result.local.iter_mut().zip(plan.view_proj()) {
                // The local map uses a centered perspective projection. Its
                // clip X/Y rows are scaled view axes and W is negative view Z.
                let [x, y, _, w] = matrix.transpose().to_cols_array_2d().map(Vec4::from_array);
                let scale_x = x.truncate().length();
                let scale_y = y.truncate().length();
                let view = Mat4::from_cols(x / scale_x, y / scale_y, -w, Vec4::W).transpose();
                let projection = *matrix * view.inverse();
                *dest = Some(ViewProjection {
                    view,
                    projection,
                    extent: [size; 2],
                    perspective: true,
                    near: projection.w_axis.z / projection.z_axis.z,
                });
            }
        }
        result
    }
}

#[derive(PartialEq)]
struct GeometryViewStamp {
    scene: u64,
    revision: u64,
    epoch: u64,
    view: u32,
    extent: [u32; 2],
}

pub(in crate::renderer::streaming) struct GeometryViews {
    slots: Vec<Option<GeometryView>>,
    active: Option<usize>,
    _charge: (Reservation, Reservation),
}

impl GeometryViews {
    pub(super) fn new(
        texture: &TextureRuntime,
        session: &StreamSession,
        count: u32,
    ) -> Result<Self, CookedError> {
        let count = count as usize;
        let bytes = size_of::<Option<GeometryView>>()
            .checked_mul(count)
            .ok_or(SessionError::TooLarge)?;
        let charge = texture.reserve_view_storage(session, bytes as u64)?;
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(count)
            .map_err(|_| SessionError::Capacity)?;
        slots.resize_with(count, || None);
        Ok(Self {
            slots,
            active: None,
            _charge: charge,
        })
    }

    fn record(
        &mut self,
        stamp: GeometryViewStamp,
        shadows: ShadowProjections,
        frame: FrameId,
    ) -> Result<(), RenderError> {
        let index = stamp.view as usize;
        let slot = self
            .slots
            .get_mut(index)
            .ok_or_else(|| stream_error(SessionError::Capacity))?;
        if let Some(view) = slot
            && view.stamp == stamp
            && view.shadows == shadows
        {
            view.frame = frame;
            view.accepted = false;
        } else {
            *slot = Some(GeometryView {
                stamp,
                frame,
                accepted: false,
                begun: false,
                complete: false,
                shadows,
                layer: 0,
                draw: 0,
                instance: 0,
            });
        }
        self.active = Some(index);
        Ok(())
    }

    fn active_mut(&mut self) -> Option<&mut GeometryView> {
        self.slots.get_mut(self.active?)?.as_mut()
    }

    pub(super) fn invalidate_draws(&mut self) {
        self.active = None;
    }

    pub(super) fn clear(&mut self, view: u32) -> bool {
        let index = view as usize;
        if self.active == Some(index) {
            self.active = None;
        }
        self.slots.get_mut(index).and_then(Option::take).is_some()
    }

    pub(super) fn accept(&mut self, frame: FrameId, epoch: u64) -> bool {
        let Some(view) = self.active_mut() else {
            return false;
        };
        if frame != view.frame || epoch != view.stamp.epoch {
            return false;
        }
        view.accepted = true;
        !view.complete
    }
}

struct GeometryView {
    stamp: GeometryViewStamp,
    frame: FrameId,
    accepted: bool,
    begun: bool,
    complete: bool,
    shadows: ShadowProjections,
    layer: usize,
    draw: usize,
    instance: u32,
}

#[derive(Clone, Copy)]
pub(in crate::renderer) struct GeometryRead {
    pub(in crate::renderer) mesh: MeshHandle,
    pub(in crate::renderer) binding: u64,
    pub(in crate::renderer) ranges: usize,
}

pub(in crate::renderer) enum DrawMesh<'a> {
    Ordinary(&'a MeshMirror),
    Paged(PagedDraw<'a>),
}

impl<'a> DrawMesh<'a> {
    pub(in crate::renderer) fn resolve(
        mirrors: &'a Mirrors,
        cut: Option<&'a ResidentCut>,
        index: u32,
    ) -> Option<Self> {
        if let Some(mesh) = mirrors.meshes.get(index as usize).and_then(Option::as_ref) {
            return Some(Self::Ordinary(mesh));
        }
        let layout = mirrors.paged_meshes.get(&index)?;
        let cut = cut?;
        let (first_page, pages) = cut.draw_pages(layout.handle)?;
        let cut_page_count = cut.draw_page_count();
        let binding = pages.first()?.candidate.intent().target().binding_epoch;
        if pages.is_empty()
            || first_page
                .checked_add(pages.len())
                .is_none_or(|end| end > cut_page_count)
            || pages.iter().any(|page| {
                let intent = page.candidate.intent();
                let target = intent.target();
                !intent.current()
                    || target.binding_epoch != binding
                    || target.slot != index
                    || target.generation != layout.handle.generation()
                    || target.logical_revision != layout.asset_revision
            })
        {
            return None;
        }
        Some(Self::Paged(PagedDraw {
            pages,
            first_page,
            cut_page_count,
            read: GeometryRead {
                mesh: layout.handle,
                binding,
                ranges: pages.len(),
            },
            epoch: cut.epoch(),
        }))
    }

    pub(in crate::renderer) fn geometry_read(&self) -> Option<GeometryRead> {
        match self {
            Self::Ordinary(_) => None,
            Self::Paged(draw) => Some(draw.read),
        }
    }
}

pub(in crate::renderer) struct PagedDraw<'a> {
    pages: &'a [CutPage],
    first_page: usize,
    cut_page_count: usize,
    read: GeometryRead,
    epoch: u64,
}

impl PagedDraw<'_> {
    pub(in crate::renderer) fn resolved_pages(&self) -> (usize, &[CutPage]) {
        (self.first_page, self.pages)
    }

    /// Preserve instance order when a placement needs several draws, so
    /// switching between page and reference drawing preserves ties and blending.
    pub(in crate::renderer) fn encode(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        instances: Range<u32>,
        pins: &mut PassPins,
        color: bool,
    ) -> Result<(u32, u64), RenderError> {
        self.encode_with_batching(pass, instances, pins, color, true)
    }

    pub(in crate::renderer) fn encode_with_batching(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        instances: Range<u32>,
        pins: &mut PassPins,
        color: bool,
        allow_batches: bool,
    ) -> Result<(u32, u64), RenderError> {
        if instances.is_empty() {
            return Ok((0, 0));
        }
        let reference = crate::draw_list::reference();
        let repeat = self.pages.len() > 1 || (reference && self.pages[0].meshlets.len() > 1);
        let instance_count = instances.end - instances.start;
        for (slot, page) in (self.first_page..).zip(self.pages) {
            let last = page
                .meshlets
                .last()
                .ok_or_else(|| stream_error(SessionError::InvalidResource))?;
            self.pin(
                pins,
                slot,
                &page.candidate,
                last.first_vertex + last.vertex_count,
                last.first_index + last.index_count,
                color,
            )?;
        }
        let mut calls = 0_u32;
        let mut triangles = 0_u64;
        for placement in instances
            .clone()
            .take(if repeat { instance_count as usize } else { 1 })
        {
            let span = if repeat {
                placement..placement + 1
            } else {
                instances.clone()
            };
            let mut pages = self.pages.iter().peekable();
            while let Some(page) = pages.next() {
                let binding = page
                    .candidate
                    .gpu_binding()
                    .ok_or_else(|| stream_error(SessionError::InvalidResource))?;
                let count = binding.slab_indices.end - binding.slab_indices.start;
                let index_count =
                    if let Some(slab) = binding.slab.filter(|_| allow_batches && !reference) {
                        let mut range = binding.slab_indices;
                        // Only combine adjacent ranges in cut order. A missing
                        // sibling or different LOD remains its own draw boundary.
                        while let Some(next) =
                            pages.peek().and_then(|page| page.candidate.gpu_binding())
                        {
                            if next.slab.is_none_or(|next| !std::ptr::eq(slab, next))
                                || range.end != next.slab_indices.start
                            {
                                break;
                            }
                            range.end = next.slab_indices.end;
                            pages.next();
                        }
                        pass.set_vertex_buffer(0, binding.buffer.slice(..binding.slab_vertex_end));
                        pass.set_index_buffer(
                            binding.buffer.slice(binding.slab_vertex_end..),
                            wgpu::IndexFormat::Uint32,
                        );
                        let indices = range.end - range.start;
                        pass.draw_indexed(range, 0, span.clone());
                        calls = calls.saturating_add(1);
                        indices
                    } else {
                        // Preserve page-local vertex_index for material vertex
                        // shaders and the meshlet reference path.
                        pass.set_vertex_buffer(0, binding.buffer.slice(binding.vertices));
                        pass.set_index_buffer(
                            binding.buffer.slice(binding.page_indices),
                            wgpu::IndexFormat::Uint32,
                        );
                        let base = -binding.vertex_prefix;
                        if reference {
                            for meshlet in page.meshlets.iter() {
                                pass.draw_indexed(
                                    meshlet.first_index..meshlet.first_index + meshlet.index_count,
                                    base,
                                    span.clone(),
                                );
                                calls = calls.saturating_add(1);
                            }
                        } else {
                            pass.draw_indexed(0..count, base, span.clone());
                            calls = calls.saturating_add(1);
                        }
                        count
                    };
                triangles = triangles
                    .saturating_add(u64::from(index_count / 3) * u64::from(span.end - span.start));
            }
        }
        pins.geometry_work[0] = pins.geometry_work[0].saturating_add(u64::from(calls));
        pins.geometry_work[1] = pins.geometry_work[1].saturating_add(triangles);
        Ok((calls, triangles))
    }

    pub(in crate::renderer) fn pin(
        &self,
        pins: &mut PassPins,
        slot: usize,
        candidate: &GeometryCandidate,
        vertices: u32,
        indices: u32,
        color: bool,
    ) -> Result<(), RenderError> {
        if pins.geometry_cut.is_some_and(|prior| prior != self.epoch) {
            return Err(stream_error(SessionError::StaleTarget));
        }
        if pins.geometry_cut.is_none() {
            // The frozen cut bounds the table independently of placements.
            let slots = &mut pins.geometry_slots;
            slots
                .try_reserve_exact(self.cut_page_count.saturating_sub(slots.len()))
                .map_err(|_| stream_error(SessionError::Capacity))?;
            slots.resize(self.cut_page_count, usize::MAX);
            pins.geometry_cut = Some(self.epoch);
        }
        let index = pins
            .geometry_slots
            .get_mut(slot)
            .ok_or_else(|| stream_error(SessionError::InvalidUse))?;
        if *index != usize::MAX {
            let pin = pins
                .geometry
                .get_mut(*index)
                .ok_or_else(|| stream_error(SessionError::InvalidUse))?;
            if pin.candidate.lease().id() != candidate.lease().id()
                || !Arc::ptr_eq(pin.candidate.intent(), candidate.intent())
                || pin.vertices != (0..vertices)
                || pin.indices != (0..indices)
            {
                return Err(stream_error(SessionError::InvalidUse));
            }
            pin.color |= color;
        } else {
            *index = pins.geometry.len();
            pins.geometry.push(GeometryDrawPin {
                slot,
                candidate: candidate.clone(),
                vertices: 0..vertices,
                indices: 0..indices,
                color,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
