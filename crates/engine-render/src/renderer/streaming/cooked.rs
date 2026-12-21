//! Renderer-local cooked texture selection and guarded GPU storage.

mod stage;
pub(super) mod uses;
mod views;

use views::CookedViews;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::Renderer;
use crate::handle::{MaterialHandle, Scoped, TextureHandle};
use crate::scene::{Scene, cooked::CookedMaterialKind};
use crate::streaming::SourceId;
use crate::streaming::codec::{NativeEncoding, TextureCapabilities};
use crate::streaming::geometry::GeometryRuntime;
use crate::streaming::manifest::{AssetKey, Sampler};
use crate::streaming::session::{
    AllocationId, ResidentLease, SessionError, StreamSession, TextureIntent,
};
use crate::streaming::texture::{
    AssetTicket, CookedAsset, CookedError, CookedInstance, ResidentInfo, TextureLimits,
    TextureRuntime, TextureStats,
};

pub(in crate::renderer) use stage::{PhysicalTexture, TextureIdentity, TextureSelection};

pub(in crate::renderer) struct TexturePin {
    pub(in crate::renderer) handle: TextureHandle,
    pub(in crate::renderer) lease: ResidentLease,
    pub(in crate::renderer) epoch: u64,
}

pub(in crate::renderer) struct SampledView<'a> {
    pub(in crate::renderer) view: &'a wgpu::TextureView,
    pub(in crate::renderer) lease: &'a ResidentLease,
    pub(in crate::renderer) epoch: u64,
    pub(in crate::renderer) encoding: NativeEncoding,
    pub(in crate::renderer) base: u32,
    pub(in crate::renderer) dimensions: [u32; 2],
}

pub(in crate::renderer) struct CookedSlots<'a> {
    pub(in crate::renderer) slots: [Option<(TextureHandle, Sampler, SampledView<'a>)>; 5],
    pub(in crate::renderer) epoch: u64,
}

pub(super) struct Cooked {
    pub(super) runtime: Option<TextureRuntime>,
    pub(super) geometry: Option<Box<GeometryRuntime>>,
    pub(super) geometry_next: bool,
    pub(super) geometry_work: [[u64; 2]; 4],
    pub(super) geometry_views: Option<super::geometry::GeometryViews>,
    pub(super) limits: TextureLimits,
    pub(super) uploads: Arc<UploadTotals>,
    device: Option<wgpu::Device>,
    pub(super) generation: u64,
    pub(super) scene_id: Option<u64>,
    pub(super) selection: BTreeMap<TextureHandle, (AllocationId, u64)>,
    pub(super) proposals: BTreeMap<TextureHandle, TextureIdentity>,
    pub(super) recorded_revision: u64,
    view_epoch_floor: u64,
    pub(super) views: CookedViews,
    pub(super) installs: Vec<CookedInstance>,
    pub(super) needs_rebind: bool,
    service_ceiling: u64,
}

impl Cooked {
    pub(super) fn matches(&self, device: &wgpu::Device, generation: u64) -> bool {
        self.device.as_ref() == Some(device) && self.generation == generation
    }

    pub(super) fn suspend(&mut self, session: &StreamSession) {
        self.device = None;
        self.scene_id = None;
        if let Some(runtime) = &mut self.runtime {
            self.view_epoch_floor = runtime.carry_view_epoch(self.view_epoch_floor);
        }
        self.runtime = None;
        if let Some(mut geometry) = self.geometry.take() {
            geometry.invalidate(session);
        }
        self.geometry_next = false;
        self.geometry_work = [[0; 2]; 4];
        self.geometry_views = None;
        self.selection.clear();
        self.proposals.clear();
        self.recorded_revision = 0;
        self.views.release();
        self.needs_rebind = true;
    }

    pub(super) fn bind_instance(
        &mut self,
        session: &StreamSession,
        scene: &Scene,
        instance: &CookedInstance,
        already_bound: bool,
    ) -> Result<bool, CookedError> {
        let paged = scene.cooked_install(instance)?.is_paged();
        let has_textures = !instance.textures().is_empty();
        let runtime = self.runtime.as_mut().ok_or(SessionError::WrongDevice)?;
        if has_textures {
            self.views.allocate(runtime, session)?;
        }
        let result = (|| {
            runtime.bind_cooked(session, scene, instance)?;
            if let Some(geometry) = self.geometry.as_mut() {
                geometry.set_shared_obligations(
                    runtime.geometry_obligations(session.texture_consumer()),
                    session.logical_buffer_cost(),
                );
                if paged {
                    geometry.bind(session, scene, instance)?;
                } else if has_textures {
                    geometry.check_shared_roots(session)?;
                }
            } else if paged {
                let device_limits = self
                    .device
                    .as_ref()
                    .ok_or(SessionError::WrongDevice)?
                    .limits();
                let mut geometry = GeometryRuntime::new(
                    session,
                    &self.limits,
                    self.service_ceiling,
                    runtime.retained_budget(),
                )?;
                geometry.set_buffer_limits(
                    device_limits.max_buffer_size,
                    device_limits.max_storage_buffer_binding_size,
                );
                geometry.set_shared_obligations(
                    runtime.geometry_obligations(session.texture_consumer()),
                    session.logical_buffer_cost(),
                );
                let views =
                    super::geometry::GeometryViews::new(runtime, session, self.limits.max_views)?;
                geometry.bind(session, scene, instance)?;
                self.geometry_views = Some(views);
                self.geometry = Some(Box::new(geometry));
            }
            Ok(paged || has_textures)
        })();
        if result.is_err() && !already_bound {
            runtime.unbind_cooked(session, scene, instance);
            if !self
                .installs
                .iter()
                .any(|bound| !bound.textures().is_empty())
            {
                self.views.release();
            }
        }
        result
    }
}

// A receipt can outlive Renderer and can be quarantined without reaching its
// publication callback. Record actual write consumption where the guard is held.
#[derive(Default)]
pub(super) struct UploadTotals {
    pub(super) flushed: AtomicU64,
    pub(super) submitted: AtomicU64,
    pub(super) copied: AtomicU64,
    pub(super) geometry_flushed: GeometryUploadTotals,
    pub(super) geometry_submitted: GeometryUploadTotals,
}

#[derive(Default)]
pub(super) struct GeometryUploadTotals {
    pub(super) pages: AtomicU64,
    pub(super) bytes: AtomicU64,
}

impl UploadTotals {
    pub(super) fn add(counter: &AtomicU64, bytes: u64) {
        let _ = counter.try_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
            Some(value.saturating_add(bytes))
        });
    }
}

impl Renderer {
    /// Checks whether the session can record another cooked texture frame.
    ///
    /// A compatible deferred recording already owns its frame slot. When capacity is
    /// unavailable, the session registers its existing completion or budget wake.
    pub fn cooked_frame_available(&self) -> bool {
        self.streaming.as_ref().is_none_or(|streaming| {
            streaming.texture_runtime().is_none()
                || streaming.has_deferred_uploads()
                || streaming
                    .session
                    .texture_frame_available(self.device_generation)
        })
    }

    /// Reports currently admissible cooked texture work that needs a frame.
    pub fn cooked_frame_ready(&self) -> bool {
        self.streaming.as_ref().is_some_and(|streaming| {
            streaming.texture_runtime().is_some()
                && (streaming.has_deferred_uploads()
                    | streaming.has_ready_textures()
                    | streaming.has_ready_geometry()
                    | streaming.texture_needs_paint()
                    | streaming.geometry_needs_paint())
        })
    }

    /// Enables pack-only cooked texture streaming on the renderer's current device.
    ///
    /// Supply capabilities queried from that device and its creating adapter.
    /// The renderer must already have an attached stream session.
    pub fn enable_cooked(
        &mut self,
        caps: TextureCapabilities,
        limits: TextureLimits,
    ) -> Result<(), CookedError> {
        let device = self.device.clone().ok_or(SessionError::WrongDevice)?;
        self.enable_cooked_for_device(&device, caps, limits)
    }

    /// Enables cooked streaming using the trusted host's current device and capability snapshot.
    ///
    /// After device replacement the host must first activate a ledger for the new renderer
    /// generation. The next encode verifies that it uses the same device supplied here.
    pub fn enable_cooked_for_device(
        &mut self,
        device: &wgpu::Device,
        caps: TextureCapabilities,
        limits: TextureLimits,
    ) -> Result<(), CookedError> {
        let streaming = self
            .streaming
            .as_mut()
            .ok_or(SessionError::HostNotAttached)?;
        if !streaming.session.supports_cooked_recording() {
            return Err(CookedError::InvalidLimits);
        }
        if self.device.as_ref().is_some_and(|active| active != device)
            || streaming.session.device_generation() != Some(self.device_generation)
            || caps.caps().device_features != device.features()
            || caps.caps().max_texture_dimension_2d != device.limits().max_texture_dimension_2d
            || !caps.caps().adapter_features.contains(device.features())
        {
            return Err(SessionError::WrongDevice.into());
        }

        if let Some(cooked) = &streaming.cooked
            && cooked.runtime.is_some()
        {
            return if cooked.matches(device, self.device_generation) {
                Ok(())
            } else {
                Err(SessionError::WrongDevice.into())
            };
        }
        let ceiling = streaming
            .cooked
            .as_ref()
            .map_or(u64::MAX, |cooked| cooked.service_ceiling);
        let views = CookedViews::new(limits.max_views, limits.max_view_samples);
        let mut runtime = TextureRuntime::new(
            streaming.session.owner(),
            self.device_generation,
            streaming.session.texture_ledgers(),
            caps,
            limits.clone(),
            ceiling,
        )?;
        let (installs, view_epoch_floor) = streaming.cooked.take().map_or_else(
            || (Vec::new(), 0),
            |old| (old.installs, old.view_epoch_floor),
        );
        runtime.carry_view_epoch(view_epoch_floor);
        let needs_rebind = !installs.is_empty();
        streaming.cooked = Some(Box::new(Cooked {
            runtime: Some(runtime),
            geometry: None,
            geometry_next: false,
            geometry_work: [[0; 2]; 4],
            geometry_views: None,
            limits,
            uploads: Arc::new(UploadTotals::default()),
            device: Some(device.clone()),
            generation: self.device_generation,
            scene_id: None,
            selection: BTreeMap::new(),
            proposals: BTreeMap::new(),
            recorded_revision: 0,
            view_epoch_floor,
            views,
            installs,
            needs_rebind,
            service_ceiling: ceiling,
        }));
        Ok(())
    }

    /// Sets the permanent cooked page and upload ceiling independently of a frame's grant.
    pub fn set_cooked_service_ceiling(&mut self, bytes: u64) -> Result<(), CookedError> {
        let streaming = self
            .streaming
            .as_mut()
            .ok_or(SessionError::HostNotAttached)?;
        if bytes == 0 {
            return Err(CookedError::InvalidLimits);
        }
        let cooked = streaming
            .cooked
            .as_mut()
            .ok_or(SessionError::HostNotAttached)?;
        cooked.limits.clone().checked(bytes)?;
        if let Some(geometry) = &mut cooked.geometry {
            geometry.set_service_ceiling(&streaming.session, bytes)?;
        }
        if let Some(runtime) = &mut cooked.runtime {
            runtime.set_service_ceiling(&streaming.session, bytes)?;
        }
        cooked.service_ceiling = bytes;
        Ok(())
    }

    /// Requests the verified metadata and optional geometry of an asset.
    pub fn request_cooked(
        &mut self,
        scene: &Scene,
        source: SourceId,
        key: AssetKey,
    ) -> Result<AssetTicket, CookedError> {
        self.validate_stream_bindings(scene);
        let streaming = self
            .streaming
            .as_mut()
            .ok_or(SessionError::HostNotAttached)?;
        let runtime = active_runtime(&mut streaming.cooked, &streaming.session)?;
        runtime.request_cooked(streaming.session.texture_consumer(), scene, source, key)
    }

    /// Takes a finished asset or reports its error once. Pending requests return None.
    pub fn take_cooked(&mut self, ticket: AssetTicket) -> Result<Option<CookedAsset>, CookedError> {
        let streaming = self
            .streaming
            .as_mut()
            .ok_or(SessionError::HostNotAttached)?;
        if ticket.owner() != streaming.session.owner() {
            return Err(CookedError::WrongOwner);
        }
        if ticket.device_generation() != self.device_generation {
            return Err(CookedError::StaleTicket);
        }
        active_runtime(&mut streaming.cooked, &streaming.session)?.take_cooked(ticket)
    }

    /// Cancels one outstanding asset request owned by this renderer.
    pub fn cancel_cooked(&mut self, ticket: AssetTicket) -> bool {
        let Some(streaming) = &mut self.streaming else {
            return false;
        };
        streaming
            .cooked
            .as_mut()
            .and_then(|cooked| cooked.runtime.as_mut())
            .is_some_and(|runtime| {
                runtime.cancel_cooked(streaming.session.texture_consumer(), ticket)
            })
    }

    /// Binds a cooked Scene installation for this renderer.
    pub fn bind_cooked(
        &mut self,
        scene: &Scene,
        instance: &CookedInstance,
    ) -> Result<(), CookedError> {
        self.validate_stream_bindings(scene);
        let streaming = self
            .streaming
            .as_mut()
            .ok_or(SessionError::HostNotAttached)?;
        active_runtime(&mut streaming.cooked, &streaming.session)?;
        let cooked = streaming.cooked.as_mut().ok_or(SessionError::WrongDevice)?;
        let already_bound = cooked
            .installs
            .iter()
            .any(|bound| Arc::ptr_eq(&bound.0, &instance.0));
        if cooked.bind_instance(&streaming.session, scene, instance, already_bound)?
            && !already_bound
        {
            cooked.installs.push(instance.clone());
            streaming.geometry_binding_revision =
                streaming.geometry_binding_revision.saturating_add(1);
            streaming.clear_capacity_block();
            self.forget_cluster_view();
        }
        Ok(())
    }

    /// Cancels one cooked installation's texture work and restores the Scene fallbacks.
    pub fn unbind_cooked(&mut self, scene: &Scene, instance: &CookedInstance) -> bool {
        let Some(streaming) = &mut self.streaming else {
            return false;
        };
        let Some(cooked) = &mut streaming.cooked else {
            return false;
        };
        if instance.0.scene != scene.id() {
            return false;
        }
        let before = cooked.installs.len();
        cooked
            .installs
            .retain(|bound| !Arc::ptr_eq(&bound.0, &instance.0));
        let changed = cooked
            .runtime
            .as_mut()
            .is_some_and(|runtime| runtime.unbind_cooked(&streaming.session, scene, instance))
            | cooked
                .geometry
                .as_mut()
                .is_some_and(|runtime| runtime.unbind(&streaming.session, scene, instance))
            | (before != cooked.installs.len());
        if changed {
            streaming.geometry_binding_revision =
                streaming.geometry_binding_revision.saturating_add(1);
            if !cooked
                .installs
                .iter()
                .any(|instance| !instance.textures().is_empty())
            {
                cooked.views.release();
            }
            streaming.clear_capacity_block();
            streaming.cancel_stale_uploads();
            streaming.prune_texture_selections();
            self.prune_stream_materials();
            self.forget_cluster_view();
        }
        changed
    }

    /// Sets or clears an explicit demand for a cooked texture's source mip base.
    pub fn request_texture_base(
        &mut self,
        scene: &Scene,
        texture: Scoped<TextureHandle>,
        base: Option<u32>,
    ) -> Result<(), CookedError> {
        self.validate_stream_bindings(scene);
        let streaming = self
            .streaming
            .as_mut()
            .ok_or(SessionError::HostNotAttached)?;
        let runtime = active_runtime(&mut streaming.cooked, &streaming.session)?;
        let result = runtime.request_texture_base(&streaming.session, scene, texture, base);
        streaming.cancel_stale_uploads();
        result
    }

    /// Reports the effective texture residency and demand for this same Scene.
    pub fn resident_info(
        &self,
        scene: &Scene,
        texture: Scoped<TextureHandle>,
    ) -> Option<ResidentInfo> {
        let handle = scene.resolve(texture).ok()?;
        scene.cooked_texture(handle)?;
        let streaming = self.streaming.as_ref()?;
        let cooked = streaming.cooked.as_ref()?;
        if cooked.scene_id != Some(scene.id())
            || streaming.session.device_generation() != Some(cooked.generation)
        {
            return None;
        }
        cooked.runtime.as_ref()?.resident_info(handle)
    }

    /// Returns bounded cooked texture accounting for the current renderer generation.
    pub fn texture_stats(&self) -> Option<TextureStats> {
        let cooked = self.streaming.as_ref()?.cooked.as_ref()?;
        let mut stats = cooked.runtime.as_ref()?.stats();
        stats.flushed_bytes = cooked.uploads.flushed.load(Ordering::Relaxed);
        stats.submitted_bytes = cooked.uploads.submitted.load(Ordering::Relaxed);
        stats.copied_mip_bytes = cooked.uploads.copied.load(Ordering::Relaxed);
        Some(stats)
    }

    pub(in crate::renderer) fn cooked_slots(
        &self,
        scene: &Scene,
        handle: MaterialHandle,
    ) -> Option<CookedSlots<'_>> {
        let slots = cooked_material_slots(scene, handle).map(|binding| {
            let (texture, sampler) = binding?;
            Some((texture, sampler, self.sampled_view(texture)?))
        });
        if slots.iter().all(Option::is_none) {
            return None;
        }
        Some(CookedSlots {
            slots,
            epoch: self.stream_epoch(),
        })
    }

    pub(in crate::renderer) fn sampled_view(
        &self,
        handle: TextureHandle,
    ) -> Option<SampledView<'_>> {
        self.streaming
            .as_ref()?
            .recording
            .as_ref()?
            .sampled_view(handle)
    }
}

pub(super) fn cooked_material_slots(
    scene: &Scene,
    handle: MaterialHandle,
) -> [Option<(TextureHandle, Sampler)>; 5] {
    let Some(cooked) = scene.cooked_material(handle) else {
        return [None; 5];
    };
    let bindings = match cooked.kind {
        CookedMaterialKind::Pbr(bindings) => bindings,
        CookedMaterialKind::Preview(binding) => [Some(binding), None, None, None, None],
    };
    bindings.map(|slot| {
        let binding = slot?;
        let texture = scene.resolve(binding.texture).ok()?;
        scene.cooked_texture(texture)?;
        Some((texture, binding.sampler))
    })
}

fn active_runtime<'a>(
    cooked: &'a mut Option<Box<Cooked>>,
    session: &crate::streaming::session::StreamSession,
) -> Result<&'a mut TextureRuntime, CookedError> {
    let cooked = cooked.as_mut().ok_or(SessionError::HostNotAttached)?;
    if session.device_generation() != Some(cooked.generation) {
        return Err(SessionError::WrongDevice.into());
    }
    Ok(cooked.runtime.as_mut().ok_or(SessionError::WrongDevice)?)
}

pub(super) fn texture_handle(intent: &TextureIntent) -> TextureHandle {
    let target = intent.target();
    TextureHandle::from_raw_parts(target.slot, target.generation)
}

pub(super) fn texture_is_live(scene: &Scene, intent: &TextureIntent, generation: u64) -> bool {
    let target = intent.target();
    target.scene_id == scene.id()
        && target.device_generation == generation
        && scene
            .cooked_texture(texture_handle(intent))
            .is_some_and(|binding| binding.revision == target.logical_revision)
}
