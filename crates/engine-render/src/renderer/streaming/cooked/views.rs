//! Bounded camera demand over the renderer's final drawing lists.

mod sweep;

use std::mem::size_of;

use sweep::{Cursor, Placement, Traversal};

use engine_core::Aabb;
use engine_core::glam::{Mat4, Vec2, Vec4};

use super::Renderer;
use crate::draw_list::DrawItem;
use crate::error::RenderError;
use crate::handle::MeshHandle;
use crate::renderer::local_shadows::LocalShadowPlan;
use crate::renderer::mirrors::MaterialMirror;
use crate::renderer::shadows::{Cascades, ShadowDraw};
use crate::scene::{MeshUsage, Scene, cooked::CookedMaterialKind};
use crate::streaming::session::{SessionError, StreamSession};
use crate::streaming::texture::{CookedError, Coverage, TextureRuntime};
use crate::streaming::{Reservation, StreamError};
use crate::uniforms::{MAX_LOCAL_SHADOW_LAYERS, MAX_SHADOW_CASCADES};

const STABLE_STEPS: u8 = 3;

pub(in crate::renderer::streaming) struct CookedViews {
    pub(in crate::renderer::streaming) selected: u32,
    available: Option<u32>,
    fresh_frame: bool,
    wake_queued: bool,
    slots: Vec<Option<Sweep>>,
    charge: Option<(Reservation, Reservation)>,
    max_views: u32,
    max_samples: u32,
}

impl CookedViews {
    pub(super) fn new(max_views: u32, max_samples: u32) -> Self {
        Self {
            selected: 0,
            available: None,
            fresh_frame: false,
            wake_queued: false,
            slots: Vec::new(),
            charge: None,
            max_views,
            max_samples,
        }
    }

    pub(in crate::renderer::streaming) fn allocate(
        &mut self,
        runtime: &TextureRuntime,
        session: &StreamSession,
    ) -> Result<(), CookedError> {
        if self.charge.is_some() {
            return Ok(());
        }
        let count = self.max_views as usize;
        let bytes = count
            .checked_mul(size_of::<Option<Sweep>>())
            .ok_or(CookedError::TooLarge("view traversal"))?;
        let charge = runtime.reserve_view_storage(session, bytes as u64)?;
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(count)
            .map_err(|_| StreamError::Allocation)?;
        if slots.capacity() > count {
            return Err(CookedError::TooLarge("view traversal"));
        }
        slots.resize_with(count, || None);
        self.slots = slots;
        self.charge = Some(charge);
        Ok(())
    }

    pub(in crate::renderer::streaming) fn release(&mut self) {
        self.available = None;
        self.fresh_frame = false;
        self.wake_queued = false;
        self.slots = Vec::new();
        self.charge = None;
    }

    pub(in crate::renderer::streaming) fn coverage_revision_changed(
        &self,
        runtime: &TextureRuntime,
    ) -> bool {
        self.available
            .and_then(|slot| self.slots[slot as usize].as_ref())
            .is_some_and(|sweep| {
                runtime
                    .coverage_revision()
                    .is_some_and(|revision| revision != sweep.stamp.coverage_revision)
            })
    }
}

#[derive(Clone, Copy, Default, PartialEq)]
struct ShadowViews {
    directional: ShadowView<MAX_SHADOW_CASCADES>,
    local: ShadowView<MAX_LOCAL_SHADOW_LAYERS>,
}

#[derive(Clone, Copy, PartialEq)]
struct ShadowView<const LAYERS: usize> {
    matrices: [Mat4; LAYERS],
    size: u32,
    draws: usize,
}

impl<const LAYERS: usize> Default for ShadowView<LAYERS> {
    fn default() -> Self {
        Self {
            matrices: [Mat4::IDENTITY; LAYERS],
            size: 0,
            draws: 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Stamp {
    scene: u64,
    revision: u64,
    stream_revision: u64,
    coverage_revision: u64,
    extent: [u32; 2],
    format: wgpu::TextureFormat,
    count: usize,
    shadows: ShadowViews,
    emissive: bool,
}

struct Sweep {
    stamp: Stamp,
    traversal: Traversal,
    confirmations: u8,
    fresh: bool,
}

impl Sweep {
    fn new(stamp: Stamp, next_probe: Cursor) -> Self {
        Self {
            stamp,
            traversal: Traversal::new(
                stamp.count + stamp.shadows.directional.draws + stamp.shadows.local.draws,
                next_probe,
            ),
            confirmations: 0,
            fresh: true,
        }
    }

    fn pending(&self) -> bool {
        self.confirmations < STABLE_STEPS
    }
}

struct CoverageInput<'a> {
    scene: &'a Scene,
    draws: &'a [DrawItem],
    shadow_draws: [&'a [ShadowDraw]; 2],
    materials: &'a [Option<MaterialMirror>],
}

impl CoverageInput<'_> {
    fn observe(
        &self,
        session: &StreamSession,
        runtime: &mut TextureRuntime,
        slot: u32,
        sweep: &mut Sweep,
        budget: u32,
        new_frame: bool,
    ) -> Result<bool, CookedError> {
        let stamp = sweep.stamp;
        runtime.begin_view_step(slot, std::mem::take(&mut sweep.fresh), new_frame)?;
        let [width, height] = stamp.extent;
        let projection = self
            .scene
            .camera()
            .view_projection(width as f32 / height as f32);
        let half_extent = Vec2::new(width as f32, height as f32) * 0.5;
        let complete = sweep.traversal.step(budget, |draw, placement| {
            if let Some(item) = self.draws.get(draw) {
                return self.observe_placement(
                    runtime,
                    item,
                    placement,
                    projection,
                    half_extent,
                    stamp.emissive,
                );
            }
            let shadow = draw - stamp.count;
            let directional = &stamp.shadows.directional;
            if shadow < directional.draws {
                self.observe_shadow(
                    runtime,
                    &self.shadow_draws[0][shadow],
                    placement,
                    directional,
                )
            } else {
                self.observe_shadow(
                    runtime,
                    &self.shadow_draws[1][shadow - directional.draws],
                    placement,
                    &stamp.shadows.local,
                )
            }
        });
        runtime.finish_view_step(session, complete);
        sweep.confirmations = u8::from(complete);
        Ok(sweep.pending())
    }

    fn observe_placement(
        &self,
        runtime: &mut TextureRuntime,
        draw: &DrawItem,
        placement: Placement,
        projection: Mat4,
        half_extent: Vec2,
        emissive: bool,
    ) -> u32 {
        let Some(index) = placement.index(draw.instances) else {
            return draw.instances;
        };
        let Some(node) = self.scene.nodes.get_by_index(draw.node) else {
            return 0;
        };
        if self
            .materials
            .get(draw.material as usize)
            .and_then(Option::as_ref)
            .and_then(|mirror| mirror.gpu.as_ref())
            .is_none_or(|material| !material.state.color_write)
        {
            return 0;
        }
        let Some(material) = self.scene.cooked_material(node.material) else {
            return 0;
        };
        let mut bindings = match material.kind {
            CookedMaterialKind::Pbr(bindings) => bindings,
            CookedMaterialKind::Preview(binding) => [Some(binding), None, None, None, None],
        };
        if !emissive {
            bindings[4] = None;
        }
        let bindings = bindings.map(|binding| {
            binding.filter(|binding| runtime.has_coverage_binding(binding.texture.handle()))
        });
        if bindings.iter().all(Option::is_none) {
            return 0;
        }

        let transform = node
            .instances
            .as_ref()
            .and_then(|instances| instances.get(index))
            .map_or(node.transform, |instance| {
                node.transform * instance.transform
            });
        let (uv, pixels) = self.bounds_sample(draw.mesh, projection * transform, half_extent);
        if let Some(pixels) = pixels {
            runtime.observe_placement(bindings.map(|binding| {
                binding.map(|binding| Coverage {
                    texture: binding.texture.handle(),
                    pixels,
                    uv,
                })
            }));
        }
        draw.instances
    }

    fn observe_shadow<const LAYERS: usize>(
        &self,
        runtime: &mut TextureRuntime,
        draw: &ShadowDraw,
        placement: Placement,
        view: &ShadowView<LAYERS>,
    ) -> u32 {
        let Some(index) = placement.index(draw.instances) else {
            return draw.instances;
        };
        let Some(node) = self
            .scene
            .nodes
            .get_by_index(draw.node)
            .filter(|_| draw.material.is_some())
        else {
            return 0;
        };
        let Some(material) = self.scene.cooked_material(node.material) else {
            return 0;
        };
        let binding = match material.kind {
            CookedMaterialKind::Pbr(bindings) => bindings[0],
            CookedMaterialKind::Preview(binding) => Some(binding),
        };
        let Some(binding) = binding.filter(|b| runtime.has_coverage_binding(b.texture.handle()))
        else {
            return 0;
        };
        let transform = node
            .instances
            .as_ref()
            .and_then(|instances| instances.get(index))
            .map_or(node.transform, |instance| {
                node.transform * instance.transform
            });
        let extent = Vec2::splat(view.size as f32 * 0.5);
        let (bounds, uv) = self.mesh_coverage(draw.mesh);
        let pixels = view
            .matrices
            .iter()
            .enumerate()
            .filter(|(layer, _)| draw.mask & (1 << layer) != 0)
            .filter_map(|(_, matrix)| {
                bounds.map_or(Some([0.0; 2]), |bounds| {
                    projected_pixels(bounds, *matrix * transform, extent)
                })
            })
            .reduce(|a, b| [a[0].max(b[0]), a[1].max(b[1])]);
        if let Some(pixels) = pixels {
            let mut samples = [None; 5];
            samples[0] = Some(Coverage {
                texture: binding.texture.handle(),
                pixels,
                uv,
            });
            runtime.observe_placement(samples);
        }
        draw.instances
    }

    fn bounds_sample(
        &self,
        mesh: u32,
        transform: Mat4,
        half_extent: Vec2,
    ) -> ([f32; 2], Option<[f32; 2]>) {
        let (bounds, uv) = self.mesh_coverage(mesh);
        let pixels = bounds.map_or(Some([0.0; 2]), |bounds| {
            projected_pixels(bounds, transform, half_extent)
        });
        (uv, pixels)
    }

    fn mesh_coverage(&self, mesh: u32) -> (Option<Aabb>, [f32; 2]) {
        let fallback = (None, [0.0; 2]);
        let Some(generation) = self.scene.meshes.live_generation(mesh) else {
            return fallback;
        };
        let Some(mesh_data) = self.scene.meshes.get(mesh, generation) else {
            return fallback;
        };
        let bounds = mesh_data.info.bounds;
        if mesh_data.info.usage != MeshUsage::Static || bounds.is_empty() {
            return fallback;
        }
        let uv = self
            .scene
            .cooked_uv_spans(MeshHandle::from_raw_parts(mesh, generation))
            .unwrap_or([0.0; 2]);
        (Some(bounds), uv)
    }
}

fn projected_pixels(bounds: Aabb, transform: Mat4, half_extent: Vec2) -> Option<[f32; 2]> {
    let corners = bounds.corners().map(|point| transform * point.extend(1.0));
    if corners.iter().any(|point| !point.is_finite()) {
        return Some([f32::INFINITY; 2]);
    }
    let outside: [fn(Vec4) -> bool; 6] = [
        |p| p.x < -p.w,
        |p| p.x > p.w,
        |p| p.y < -p.w,
        |p| p.y > p.w,
        |p| p.z < 0.0,
        |p| p.z > p.w,
    ];
    if outside
        .into_iter()
        .any(|side| corners.iter().copied().all(side))
    {
        return None;
    }
    if corners.iter().any(|point| point.w <= 0.0 || point.z <= 0.0) {
        return Some([f32::INFINITY; 2]);
    }
    let (min, max) = corners.into_iter().fold(
        (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY)),
        |(min, max), point| {
            let projected = Vec2::new(point.x, point.y) / point.w;
            (min.min(projected), max.max(projected))
        },
    );
    // The UV summaries are axis spans, with no guarantee that U follows screen X.
    // Use the larger projected span to protect tilted or reversed UV charts.
    Some([((max - min) * half_extent).max_element(); 2])
}

impl Renderer {
    /// Selects a bounded viewport slot for subsequent cooked texture demand.
    pub fn set_cooked_view(&mut self, view: u32) -> Result<(), CookedError> {
        let streaming = self
            .streaming
            .as_mut()
            .ok_or(SessionError::HostNotAttached)?;
        let cooked = streaming
            .cooked
            .as_ref()
            .ok_or(SessionError::HostNotAttached)?;
        if view >= cooked.views.max_views {
            return Err(CookedError::InvalidLimits);
        }
        let changed = cooked.views.selected != view;
        let rearm = cooked.geometry.is_some() && changed;
        if rearm {
            streaming.reset_geometry_receipt()?;
            streaming.clear_capacity_block();
        }
        streaming
            .cooked
            .as_mut()
            .ok_or(SessionError::HostNotAttached)?
            .views
            .selected = view;
        if rearm && (streaming.geometry_needs_paint() || streaming.has_ready_uploads()) {
            streaming.session.notify_service();
        }
        if changed {
            self.forget_cluster_view();
        }
        Ok(())
    }

    /// Clears a viewport's cooked detail demand, including unfinished observations.
    pub fn clear_cooked_view(&mut self, view: u32) -> bool {
        let Some(streaming) = &mut self.streaming else {
            return false;
        };
        let Some(cooked) = &mut streaming.cooked else {
            return false;
        };
        if cooked.views.available == Some(view) {
            cooked.views.available = None;
            cooked.views.wake_queued = false;
        }
        let local = cooked
            .views
            .slots
            .get_mut(view as usize)
            .and_then(Option::take)
            .is_some();
        let demand = cooked
            .runtime
            .as_mut()
            .is_some_and(|runtime| runtime.clear_view(&streaming.session, view));
        let geometry_cursor = cooked
            .geometry_views
            .as_mut()
            .is_some_and(|views| views.clear(view));
        let geometry = cooked
            .geometry
            .as_mut()
            .is_some_and(|runtime| runtime.clear_view(&streaming.session, view));
        let invalidate_cluster = cooked.views.selected == view;
        let cleared = local || demand || geometry || geometry_cursor;
        let reset = if cleared
            && streaming
                .geometry_receipt_view
                .is_some_and(|stamp| stamp.selected_view == view)
        {
            streaming.reset_geometry_receipt()
        } else {
            Ok(false)
        };
        if geometry || geometry_cursor {
            streaming.clear_capacity_block();
        }
        if demand || geometry {
            streaming.cancel_stale_uploads();
            streaming.prune_texture_selections();
            self.prune_stream_materials();
        }
        match reset {
            Ok(true) => {
                if let Some(streaming) = &self.streaming {
                    streaming.session.notify_service();
                }
            }
            Err(error) => self.record(super::super::stream_error(error)),
            Ok(false) => {}
        }
        if invalidate_cluster {
            self.forget_cluster_view();
        }
        cleared
    }

    pub(in crate::renderer) fn invalidate_cooked_draw_snapshot(&mut self) {
        if let Some(cooked) = self
            .streaming
            .as_mut()
            .and_then(|streaming| streaming.cooked.as_mut())
        {
            cooked.views.available = None;
            if let Some(geometry) = &mut cooked.geometry_views {
                geometry.invalidate_draws();
            }
        }
    }

    // Capture the final list at the end of draw construction, after LOD and sorting.
    // CPU service evaluates this exact list before the next recording can reuse it.
    pub(in crate::renderer) fn observe_cooked_draws(
        &mut self,
        scene: &Scene,
        device: &wgpu::Device,
        extent: [u32; 2],
        format: wgpu::TextureFormat,
        directional: Option<&(Cascades, u32)>,
        local: Option<&LocalShadowPlan>,
    ) {
        let stream_revision = self.stream_epoch();
        let Some(streaming) = &mut self.streaming else {
            return;
        };
        let Some(cooked) = &mut streaming.cooked else {
            return;
        };
        let Some(runtime) = cooked
            .runtime
            .as_ref()
            .filter(|_| !cooked.installs.is_empty())
        else {
            return;
        };
        let Some(coverage_revision) = runtime.coverage_revision() else {
            return;
        };
        let mut shadows = ShadowViews::default();
        let has_mask = |draws: &[ShadowDraw]| draws.iter().any(|draw| draw.material.is_some());
        if let Some((cascades, size)) = directional
            && has_mask(&self.shadow_draws)
        {
            shadows.directional = ShadowView {
                matrices: cascades.fits.map(|fit| fit.view_proj),
                size: *size,
                draws: self.shadow_draws.len(),
            };
        }
        if let Some(plan) = local
            && has_mask(&self.local_shadow_draws)
        {
            let layers = plan.view_proj();
            shadows.local.matrices[..layers.len()].copy_from_slice(layers);
            shadows.local.size = plan.size();
            shadows.local.draws = self.local_shadow_draws.len();
        }
        let views = &mut cooked.views;
        let slot = views.selected;
        let stamp = Stamp {
            scene: scene.id(),
            revision: scene.revision(),
            stream_revision,
            coverage_revision,
            extent,
            format,
            count: self.draws.len(),
            shadows,
            emissive: crate::pipeline::supports_cooked_emissive(&device.limits()),
        };
        let Some(sweep) = views.slots.get_mut(slot as usize) else {
            return;
        };
        match sweep {
            Some(old) if old.stamp == stamp => {}
            Some(old) if old.stamp.scene == stamp.scene => {
                *old = Sweep::new(stamp, old.traversal.next_probe());
            }
            _ => *sweep = Some(Sweep::new(stamp, Cursor::default())),
        }
        views.available = Some(slot);
        views.fresh_frame = true;
        if (sweep.as_ref().is_some_and(Sweep::pending)
            || views.slots.iter().flatten().take(2).count() > 1)
            && !std::mem::replace(&mut views.wake_queued, true)
        {
            streaming.session.notify_service();
        }
    }

    pub(in crate::renderer) fn advance_cooked_coverage(&mut self, scene: &Scene) -> bool {
        let stream_revision = self.stream_epoch();
        let Some(streaming) = &mut self.streaming else {
            return false;
        };
        let Some(cooked) = &mut streaming.cooked else {
            return false;
        };
        let views = &mut cooked.views;
        views.wake_queued = false;
        let Some(slot) = views.available else {
            return false;
        };
        let Some(runtime) = &mut cooked.runtime else {
            return false;
        };
        let Some(sweep) = &mut views.slots[slot as usize] else {
            return false;
        };
        let mut stamp = sweep.stamp;
        if stamp.scene != scene.id()
            || stamp.revision != scene.revision()
            || stamp.stream_revision != stream_revision
            || stamp.count != self.draws.len()
            || (stamp.shadows.directional.draws != 0
                && stamp.shadows.directional.draws != self.shadow_draws.len())
            || (stamp.shadows.local.draws != 0
                && stamp.shadows.local.draws != self.local_shadow_draws.len())
        {
            views.available = None;
            runtime.mark_view_incomplete(&streaming.session, slot);
            return false;
        }
        let Some(revision) = runtime.coverage_revision() else {
            views.available = None;
            runtime.mark_view_incomplete(&streaming.session, slot);
            return false;
        };
        if revision != stamp.coverage_revision {
            stamp.coverage_revision = revision;
            *sweep = Sweep::new(stamp, sweep.traversal.next_probe());
        }
        let input = CoverageInput {
            scene,
            draws: &self.draws,
            shadow_draws: [&self.shadow_draws, &self.local_shadow_draws],
            materials: &self.mirrors.materials,
        };
        let fresh_frame = std::mem::take(&mut views.fresh_frame);
        let result = if sweep.confirmations != 0 {
            if fresh_frame {
                runtime.touch_view(&streaming.session, slot);
            }
            if sweep.pending() {
                runtime.confirm_view(&streaming.session);
                sweep.confirmations += 1;
            }
            Ok(sweep.pending())
        } else {
            input.observe(
                &streaming.session,
                runtime,
                slot,
                sweep,
                views.max_samples,
                fresh_frame,
            )
        };
        if fresh_frame {
            for (index, sweep) in views.slots.iter_mut().enumerate() {
                if index != slot as usize && !runtime.has_view(index as u32) {
                    *sweep = None;
                }
            }
        }
        match result {
            Ok(more) => more,
            Err(error) => {
                views.available = None;
                self.record(RenderError::ResourceUnavailable(format!(
                    "cooked texture view: {error}"
                )));
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::glam::Vec3;

    #[test]
    fn projects_the_actual_view_and_conservatively_handles_near_crossings() {
        let extent = Vec2::new(192.0, 96.0);
        let bounds = Aabb::new(Vec3::new(-0.5, -0.25, 0.1), Vec3::new(0.5, 0.25, 0.3));
        assert_eq!(
            projected_pixels(bounds, Mat4::IDENTITY, extent),
            Some([192.0; 2])
        );
        let offscreen = Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0));
        assert_eq!(projected_pixels(bounds, offscreen, extent), None);
        let near_plane = Mat4::from_translation(Vec3::new(0.0, 0.0, -0.2));
        assert_eq!(
            projected_pixels(bounds, near_plane, extent),
            Some([f32::INFINITY; 2])
        );
    }
}
