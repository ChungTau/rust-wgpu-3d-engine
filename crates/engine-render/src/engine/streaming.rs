//! Native submit observation and bounded service for the desktop engine.

use std::time::Duration;

use super::{Engine, observe_completion};
use crate::context::GpuContext;
use crate::error::RenderError;
use crate::handle::{BufferHandle, Scoped, TextureHandle};
use crate::renderer::{Renderer, StreamFrameReceipt};
use crate::scene::Scene;
use crate::streaming::{
    Budget, ResourceKey, SourceId,
    manifest::AssetKey,
    session::{
        CompletionSource, OwnerId, Retirement, ServiceReport, SessionError, SessionStats,
        StreamSession, SubmittedFrame,
    },
    texture::{
        AssetTicket, CookedAsset, CookedError, CookedInstance, ResidentInfo, TextureLimits,
        TextureStats,
    },
};

const SERVICE_EVENTS: u32 = 8;
const SERVICE_BYTES: u64 = 16 << 20;
const COVERAGE_BURST: u8 = 32;
const COMPLETION_RETRY: Duration = Duration::from_millis(2);

pub(super) struct StreamHost {
    retirement: Retirement,
    owner: OwnerId,
    more_service: bool,
    coverage_burst: u8,
    coverage_retry: bool,
    cooked_ceiling: u64,
    cooked_limits: Option<TextureLimits>,
    ready_installs: Vec<(AssetTicket, CookedAsset)>,
    install_bytes: u64,
    presenting: bool,
    deferred_publication: Option<SubmittedFrame>,
    pub(super) error: Option<RenderError>,
}

impl StreamHost {
    fn watch_generation(&self, context: &GpuContext, generation: u64) {
        context
            .errors()
            .on_destroyed(self.retirement.device_teardown_observer(generation));
    }

    pub(super) fn submitted(
        &mut self,
        context: &GpuContext,
        renderer: &mut Renderer,
        scene: &Scene,
        mut receipt: StreamFrameReceipt,
    ) {
        let id = receipt.id();
        let token = id.completion(CompletionSource::WGPU, id.serial);
        match receipt.mark_submitted(&[token]) {
            Ok(submitted) => {
                observe_completion(context.queue(), context.errors(), &self.retirement, token);
                if self.presenting {
                    self.deferred_publication = Some(submitted);
                } else {
                    self.publish(renderer, scene, submitted);
                }
            }
            Err(error) => self.error = Some(stream_render_error(error)),
        }
    }

    pub(super) fn begin_present(&mut self) {
        self.presenting = self.cooked_limits.is_some();
    }

    pub(super) fn finish_present(
        &mut self,
        accepted: bool,
        renderer: &mut Renderer,
        scene: &Scene,
    ) {
        self.presenting = false;
        if let Some(frame) = self.deferred_publication.take()
            && accepted
        {
            self.publish(renderer, scene, frame);
        }
    }

    fn publish(&mut self, renderer: &mut Renderer, scene: &Scene, mut submitted: SubmittedFrame) {
        match renderer.publish_stream_frame(scene, &mut submitted) {
            Ok(count) => {
                // Publication may unblock detail, or leave other work ready after this frame.
                // Give the dispatcher one bounded pass even if completion already arrived.
                self.coverage_retry = false;
                self.more_service |= renderer.cooked_frame_ready()
                    || self.cooked_limits.is_some()
                    || (count != 0
                        && renderer
                            .streaming_stats()
                            .is_some_and(|stats| stats.ready_buffers != 0));
            }
            Err(error) => self.error = Some(stream_render_error(error)),
        }
    }

    fn upload_ceiling(&self) -> u64 {
        if self.cooked_limits.is_some() {
            SERVICE_BYTES.max(self.cooked_ceiling)
        } else {
            SERVICE_BYTES
        }
    }

    pub(super) fn geometry_submitted(&mut self, renderer: &mut Renderer) {
        if std::mem::take(&mut self.install_bytes) != 0 {
            renderer.set_host_stream_upload_allowance(Some(self.upload_ceiling()));
        }
    }
}

pub(super) fn stream_render_error(error: SessionError) -> RenderError {
    RenderError::ResourceUnavailable(format!("desktop streaming: {error}"))
}

pub(super) fn native_submission_evidence(context: &GpuContext) -> bool {
    !cfg!(target_arch = "wasm32") || context.adapter_info().backend != wgpu::Backend::BrowserWebGpu
}

impl Engine {
    /// Attaches streaming and claims this session's exclusive submission- and completion-observer
    /// authority. Native queue submission evidence is required. A rejected attachment leaves the
    /// engine on its ordinary Scene path.
    ///
    /// For an event loop, subscribe the session's consumer with a callback that wakes the engine's
    /// owner thread. On wake call [`Engine::render_frame`] or [`Engine::service_streaming`], even if
    /// [`Engine::needs_frame`] was previously false. After each service honor any
    /// [`Engine::streaming_service_delay`] separately from redraw eligibility.
    pub fn attach_streaming(&mut self, session: StreamSession) -> Result<(), SessionError> {
        if !native_submission_evidence(&self.context) {
            return Err(SessionError::UnsupportedBackend);
        }
        if self.context.is_device_lost() {
            return Err(SessionError::WrongDevice);
        }
        let owner = session.owner();
        let retirement = self.renderer.attach_streaming(session)?;
        self.renderer
            .set_host_stream_upload_allowance(Some(SERVICE_BYTES));
        let host = StreamHost {
            retirement,
            owner,
            more_service: true,
            coverage_burst: 0,
            coverage_retry: false,
            cooked_ceiling: SERVICE_BYTES,
            cooked_limits: None,
            ready_installs: Vec::new(),
            install_bytes: 0,
            presenting: false,
            deferred_publication: None,
            error: None,
        };
        host.watch_generation(&self.context, self.renderer.device_generation());
        self.stream_host = Some(Box::new(host));
        Ok(())
    }

    /// Changes the permanent cooked page and upload ceiling for an attached host.
    ///
    /// Set this before enabling cooked streaming when a profile needs more than 16 MiB.
    /// Reducing the ceiling cancels over-limit pending texture work. The buffer cap is unchanged.
    pub fn set_cooked_ceiling(&mut self, bytes: u64) -> Result<(), CookedError> {
        let host = self
            .stream_host
            .as_mut()
            .ok_or(SessionError::HostNotAttached)?;
        if bytes == 0 {
            return Err(CookedError::InvalidLimits);
        }
        if self.renderer.texture_stats().is_some() {
            self.renderer.set_cooked_service_ceiling(bytes)?;
        }
        host.cooked_ceiling = bytes;
        host.coverage_retry = false;
        host.more_service = true;
        Ok(())
    }

    /// Enables opt-in, pack-only cooked streaming on the attached desktop host.
    pub fn enable_cooked(&mut self, limits: TextureLimits) -> Result<(), CookedError> {
        let host = self
            .stream_host
            .as_mut()
            .ok_or(SessionError::HostNotAttached)?;
        if self.context.is_device_lost() {
            return Err(SessionError::WrongDevice.into());
        }
        if self.scene.retention() != crate::ResourceRetention::KeepCpuCopies {
            return Err(SessionError::InvalidResource.into());
        }
        if host.cooked_limits.is_some() {
            return Err(SessionError::HostAlreadyAttached.into());
        }
        self.renderer.enable_cooked_for_device(
            self.context.device(),
            self.context.texture_capabilities(),
            limits.clone(),
        )?;
        self.renderer
            .set_cooked_service_ceiling(host.cooked_ceiling)?;
        host.cooked_limits = Some(limits);
        Ok(())
    }

    /// Requests the verified manifest and geometry of a cooked asset.
    pub fn request_cooked(
        &mut self,
        source: SourceId,
        key: AssetKey,
    ) -> Result<AssetTicket, CookedError> {
        let host = self
            .stream_host
            .as_mut()
            .ok_or(SessionError::HostNotAttached)?;
        if self.context.is_device_lost() {
            return Err(SessionError::WrongDevice.into());
        }
        let ticket = self.renderer.request_cooked(&self.scene, source, key)?;
        host.coverage_retry = false;
        host.more_service = true;
        Ok(ticket)
    }

    /// Installs one ready asset and binds it for drawing. Poll the ticket again if its data
    /// is still pending or the coming frame cannot also accommodate its geometry.
    pub fn install_cooked(
        &mut self,
        ticket: AssetTicket,
    ) -> Result<Option<CookedInstance>, CookedError> {
        let host = self
            .stream_host
            .as_mut()
            .ok_or(SessionError::HostNotAttached)?;
        if self.context.is_device_lost() {
            return Err(SessionError::WrongDevice.into());
        }
        if ticket.owner() != host.owner {
            return Err(CookedError::WrongOwner);
        }
        if ticket.scene_id() != self.scene.id()
            || ticket.device_generation() != self.renderer.device_generation()
        {
            return Err(CookedError::StaleTicket);
        }
        let ready = host
            .ready_installs
            .iter()
            .position(|(ready, _)| *ready == ticket);
        let asset = if let Some(index) = ready {
            host.ready_installs.swap_remove(index).1
        } else {
            if host
                .cooked_limits
                .as_ref()
                .is_some_and(|limits| host.ready_installs.len() >= limits.max_assets as usize)
            {
                return Err(SessionError::Capacity.into());
            }
            match self.renderer.take_cooked(ticket)? {
                Some(asset) => asset,
                None => return Ok(None),
            }
        };
        let bytes = asset.geometry_upload_bytes();
        let ceiling = self
            .renderer
            .texture_stats()
            .ok_or(SessionError::WrongDevice)?
            .max_upload_bytes;
        if bytes > ceiling {
            return Err(CookedError::TooLarge("geometry upload"));
        }
        if bytes > ceiling.saturating_sub(host.install_bytes) {
            host.ready_installs.push((ticket, asset));
            return Ok(None);
        }
        let instance = self.scene.add_cooked(&asset)?;
        if let Err(error) = self.renderer.bind_cooked(&self.scene, &instance) {
            self.scene.remove_cooked(&instance)?;
            return Err(error);
        }
        host.install_bytes += bytes;
        host.coverage_retry = false;
        host.more_service = true;
        self.scheduler.request_frame();
        Ok(Some(instance))
    }

    /// Removes one installed asset and its streamed texture bindings.
    pub fn remove_cooked(&mut self, instance: &CookedInstance) -> Result<(), CookedError> {
        self.stream_host
            .as_ref()
            .ok_or(SessionError::HostNotAttached)?;
        self.scene.remove_cooked(instance)?;
        self.renderer.unbind_cooked(&self.scene, instance);
        self.scheduler.request_frame();
        Ok(())
    }

    /// Cancels an outstanding cooked request or a temporarily blocked install.
    pub fn cancel_cooked(&mut self, ticket: AssetTicket) -> bool {
        let Some(host) = &mut self.stream_host else {
            return false;
        };
        if let Some(index) = host
            .ready_installs
            .iter()
            .position(|(ready, _)| *ready == ticket)
        {
            host.ready_installs.swap_remove(index);
            return true;
        }
        self.renderer.cancel_cooked(ticket)
    }

    /// Reports the logical texture and its last positively published physical image.
    pub fn resident_info(&self, texture: Scoped<TextureHandle>) -> Option<ResidentInfo> {
        if self.context.is_device_lost() {
            return None;
        }
        self.renderer.resident_info(&self.scene, texture)
    }

    /// Current cooked feature, residency and accounting diagnostics.
    pub fn texture_stats(&self) -> Option<TextureStats> {
        if self.context.is_device_lost() {
            return None;
        }
        self.renderer.texture_stats()
    }

    /// Binds an exact scoped storage buffer to a whole `Bytes` page from an attached stream.
    ///
    /// The padded buffer can be at most 16 MiB, subject to the source, device and session limits.
    /// Pending or failed content leaves the Scene fallback or last valid resident visible.
    pub fn bind_stream_buffer(
        &mut self,
        handle: Scoped<BufferHandle>,
        key: ResourceKey,
    ) -> Result<(), SessionError> {
        let host = self
            .stream_host
            .as_mut()
            .ok_or(SessionError::HostNotAttached)?;
        let raw = self
            .scene
            .resolve(handle)
            .map_err(|_| SessionError::StaleTarget)?;
        let bytes = self
            .scene
            .buffer_data(raw)
            .ok_or(SessionError::StaleTarget)?;
        if bytes.len() as u64 > SERVICE_BYTES {
            return Err(SessionError::TooLarge);
        }
        self.renderer.bind_stream_buffer(&self.scene, handle, key)?;
        host.coverage_retry = false;
        host.more_service = true;
        Ok(())
    }

    /// Cancels one exact demand and requests a frame with its Scene fallback.
    pub fn unbind_stream_buffer(&mut self, handle: Scoped<BufferHandle>) -> bool {
        if self.stream_host.is_none() || !self.renderer.unbind_stream_buffer(&self.scene, handle) {
            return false;
        }
        self.scheduler.request_frame();
        true
    }

    /// Services at most the supplied event and payload budgets without waiting on I/O or the GPU.
    /// Requests a frame only when the renderer has a visible change it could use.
    ///
    /// The engine's render entry points already service up to 8 events and 16 MiB per call.
    pub fn service_streaming(&mut self, max_events: u32, max_bytes: u64) -> ServiceReport {
        let size = self.size();
        let hidden = self.scheduler.is_paused() || size.0 == 0 || size.1 == 0;
        let Some(host) = &mut self.stream_host else {
            return ServiceReport::default();
        };
        if self.context.is_device_lost() {
            host.more_service = false;
            return ServiceReport::default();
        }
        if host
            .retirement
            .has_in_flight_for(self.renderer.device_generation())
        {
            let _ = super::poll_once(self.context.device());
        }
        if !host.ready_installs.is_empty() {
            let scene = self.scene.id();
            let generation = self.renderer.device_generation();
            host.ready_installs.retain(|(ticket, _)| {
                ticket.scene_id() == scene && ticket.device_generation() == generation
            });
        }
        if host.cooked_limits.is_some() && hidden {
            self.renderer.clear_cooked_view(0);
        }
        self.renderer.set_host_stream_upload_allowance(Some(
            host.upload_ceiling().saturating_sub(host.install_bytes),
        ));
        let (report, coverage_only) =
            self.renderer
                .service_streaming_work(&self.scene, max_events, max_bytes);
        host.more_service = report.more;
        host.coverage_burst = if coverage_only {
            host.coverage_burst + 1
        } else {
            0
        };
        host.coverage_retry = host.coverage_burst == COVERAGE_BURST;
        if host.coverage_retry {
            host.coverage_burst = 0;
        }
        if report.changed {
            self.scheduler.request_frame();
        }
        report
    }

    pub(super) fn service_streaming_for_render(&mut self) {
        if self.stream_host.is_some() {
            let page_ceiling = self
                .renderer
                .texture_stats()
                .map_or(0, |stats| stats.max_page_bytes);
            self.service_streaming(SERVICE_EVENTS, SERVICE_BYTES.max(page_ceiling));
        }
    }

    /// Time until the next streaming-only service opportunity, if any.
    ///
    /// A zero duration means another bounded drain can make progress immediately.
    /// Long runs of CPU-only coverage and pending native completion callbacks use a
    /// short delayed poll. Once idle, wait for the consumer's wake callback or a new request.
    pub fn streaming_service_delay(&self) -> Option<Duration> {
        let host = self.stream_host.as_ref()?;
        if self.context.is_device_lost() {
            None
        } else if host.more_service {
            Some(if host.coverage_retry {
                COMPLETION_RETRY
            } else {
                Duration::ZERO
            })
        } else {
            host.retirement
                .has_in_flight_for(self.renderer.device_generation())
                .then_some(COMPLETION_RETRY)
        }
    }

    /// Streaming accounting for the attached session and its device and global ledgers.
    pub fn streaming_stats(&self) -> Option<SessionStats> {
        self.stream_host.as_ref()?;
        self.renderer.streaming_stats()
    }

    /// Trims published streamed residency to `target_bytes` if possible and requests a frame
    /// with the Scene fallback. Returns the logical bytes removed. In-flight charges remain
    /// until there is positive backend evidence.
    pub fn trim_streaming(&mut self, target_bytes: u64) -> u64 {
        if self.stream_host.is_none() {
            return 0;
        }
        let removed = self.renderer.trim_streaming(target_bytes);
        if removed != 0 {
            self.scheduler.request_frame();
        }
        removed
    }

    /// Selects the streaming ledger for a newly recovered device.
    ///
    /// Rebind desired buffers after success. References to old-device allocations continue
    /// charging their original ledger until that device supplies completion or teardown evidence.
    pub fn replace_streaming_device(&mut self, budget: Budget) -> Result<(), SessionError> {
        let host = self
            .stream_host
            .as_mut()
            .ok_or(SessionError::HostNotAttached)?;
        if !native_submission_evidence(&self.context) {
            return Err(SessionError::UnsupportedBackend);
        }
        if self.context.is_device_lost() {
            return Err(SessionError::WrongDevice);
        }
        self.renderer.replace_streaming_device(budget)?;
        host.watch_generation(&self.context, self.renderer.device_generation());
        host.ready_installs.clear();
        host.install_bytes = 0;
        if let Some(limits) = host.cooked_limits.clone() {
            let enabled = self
                .renderer
                .enable_cooked_for_device(
                    self.context.device(),
                    self.context.texture_capabilities(),
                    limits,
                )
                .and_then(|()| {
                    self.renderer
                        .set_cooked_service_ceiling(host.cooked_ceiling)
                });
            if let Err(error) = enabled {
                host.error = Some(RenderError::ResourceUnavailable(format!(
                    "recovering desktop cooked streaming: {error}"
                )));
            }
            host.coverage_retry = false;
            host.more_service = true;
            self.scheduler.request_frame();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Instant;

    use engine_core::{ModelData, ModelPrimitive, glam::Vec2, primitives};

    use super::*;
    use crate::streaming::{
        Cost, Key, MemorySource, PackLimits, PackWriter, PageSpec, StreamHub, StreamLimits,
        manifest::{AssetManifest, Geometry, Limits},
        session::SessionLimits,
    };
    use crate::{EngineConfig, FrameOutcome, GpuConfig, RenderMode, SkipReason};

    fn headless_engine() -> Option<Engine> {
        match Engine::new_headless(
            &GpuConfig::default(),
            EngineConfig {
                mode: RenderMode::OnDemand,
                headless_size: (32, 32),
                ..EngineConfig::default()
            },
        ) {
            Ok(engine) => Some(engine),
            Err(RenderError::Gpu(error))
                if std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") =>
            {
                eprintln!("SKIPPED (no GPU adapter): {error}");
                None
            }
            Err(error) => panic!("failed to create native test engine: {error}"),
        }
    }

    #[test]
    fn caller_stream_allowance_survives_drains_and_geometry_submission() {
        let Some(mut engine) = headless_engine() else {
            return;
        };
        let cost = Cost {
            cpu: 1 << 20,
            staging: 1 << 10,
            gpu: 1 << 10,
            slots: 32,
        };
        const PAGE_BYTES: u64 = 16;
        let hub = StreamHub::new(
            Budget::new(cost),
            StreamLimits {
                max_root_bytes: 3 * PAGE_BYTES,
                ..StreamLimits::default()
            },
        )
        .unwrap();
        let thread = std::thread::current();
        let consumer = hub.subscribe(Arc::new(move || thread.unpark())).unwrap();
        engine
            .attach_streaming(
                StreamSession::new(consumer, Budget::new(cost), SessionLimits::default()).unwrap(),
            )
            .unwrap();

        let source = SourceId {
            namespace: 0x7437,
            version: 1,
        };
        let indices = [1, 2, 3];
        let payloads = indices.map(|index| vec![index; index as usize * PAGE_BYTES as usize]);
        let pages = indices.map(|index| {
            [PageSpec::whole(
                Key {
                    asset: 1,
                    revision: 1,
                    variant: 0,
                    kind: 1,
                    part: u32::from(index),
                },
                u64::from(index) * PAGE_BYTES,
            )]
        });
        let pack_limits = PackLimits {
            max_directory_bytes: 512,
            max_entries: 3,
            max_dependencies: 0,
            max_page_bytes: 3 * PAGE_BYTES,
            max_decoded_bytes: 6 * PAGE_BYTES,
            max_dependency_depth: 1,
        };
        let mut writer = PackWriter::new(pack_limits);
        for (payload, page) in payloads.iter().zip(&pages) {
            writer.push_blob(payload, page).unwrap();
        }
        let dir =
            std::env::var_os("CARGO_TARGET_DIR").map_or_else(std::env::temp_dir, PathBuf::from);
        let path = dir.join(format!("w3d-stream-grant-{}.w3d", std::process::id()));
        writer.finish(&path).unwrap();
        let data = std::fs::read(&path).unwrap();
        std::fs::remove_file(path).unwrap();

        let start = Instant::now();
        for (payload, page) in payloads.iter().zip(pages) {
            let handle = engine.scene.add_buffer(vec![0; payload.len()]);
            engine
                .bind_stream_buffer(
                    engine.scene.scoped(handle),
                    ResourceKey {
                        source,
                        key: page[0].key,
                    },
                )
                .unwrap();
        }
        let tick = |engine: &mut Engine| engine.render_frame(start.elapsed()).unwrap();
        assert!(matches!(tick(&mut engine), FrameOutcome::Rendered(_)));
        engine.renderer.set_stream_upload_allowance(Some(0));
        hub.open(
            Arc::new(MemorySource::new(source, data.into())),
            pack_limits,
        )
        .unwrap();

        while engine.streaming_stats().unwrap().ready_buffers != 3 {
            assert!(
                !engine
                    .service_streaming(SERVICE_EVENTS, SERVICE_BYTES)
                    .changed
            );
            assert!(start.elapsed() < Duration::from_secs(5));
            std::thread::park_timeout(Duration::from_millis(2));
        }
        assert_eq!(tick(&mut engine), FrameOutcome::Skipped(SkipReason::Idle));

        // Exercise both clearing orders while all three pages are ready.
        let host = engine.stream_host.as_mut().unwrap();
        let ceiling = host.upload_ceiling();
        host.install_bytes = ceiling;
        assert!(
            !engine
                .service_streaming(SERVICE_EVENTS, SERVICE_BYTES)
                .changed
        );
        let renderer_ready = |engine: &mut Engine| {
            engine
                .renderer
                .service_streaming(&engine.scene, 0, 0)
                .changed
        };
        engine.renderer.set_stream_upload_allowance(None);
        assert!(!renderer_ready(&mut engine));
        engine.renderer.set_stream_upload_allowance(Some(0));
        engine.renderer.set_host_stream_upload_allowance(None);
        assert!(!renderer_ready(&mut engine));

        // Debit the host as a geometry install would. The caller still caps new renderer writes.
        engine.stream_host.as_mut().unwrap().install_bytes = ceiling - PAGE_BYTES;
        engine
            .renderer
            .set_stream_upload_allowance(Some(2 * PAGE_BYTES));
        let resident = |engine: &Engine| {
            engine
                .context
                .device()
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            engine.streaming_stats().unwrap().resident_buffers
        };
        assert!(matches!(tick(&mut engine), FrameOutcome::Rendered(_)));
        assert_eq!(resident(&engine), 1);
        assert!(
            renderer_ready(&mut engine),
            "submit restores the host grant"
        );
        assert!(matches!(tick(&mut engine), FrameOutcome::Rendered(_)));
        assert_eq!(resident(&engine), 2);
        assert!(!renderer_ready(&mut engine));
        assert_eq!(tick(&mut engine), FrameOutcome::Skipped(SkipReason::Idle));

        engine.renderer.set_stream_upload_allowance(None);
        assert!(matches!(tick(&mut engine), FrameOutcome::Rendered(_)));
        assert_eq!(resident(&engine), 3);
        assert_eq!(tick(&mut engine), FrameOutcome::Skipped(SkipReason::Idle));
        assert_eq!(engine.submissions(), 4);
    }

    #[test]
    fn engine_cooked_install_retains_temporarily_blocked_geometry_and_rebinds_on_recovery() {
        let Some(mut engine) = headless_engine() else {
            return;
        };
        let limits = TextureLimits::default();
        assert!(matches!(
            engine.enable_cooked(limits.clone()),
            Err(CookedError::Session(SessionError::HostNotAttached))
        ));
        let cost = Cost {
            cpu: 64 << 20,
            staging: 1 << 20,
            gpu: 1 << 20,
            slots: 128,
        };
        let hub = StreamHub::new(Budget::new(cost), StreamLimits::default()).unwrap();
        let thread = std::thread::current();
        let consumer = hub.subscribe(Arc::new(move || thread.unpark())).unwrap();
        engine
            .attach_streaming(
                StreamSession::new(consumer, Budget::new(cost), SessionLimits::default()).unwrap(),
            )
            .unwrap();
        assert!(matches!(
            engine.set_cooked_ceiling(0),
            Err(CookedError::InvalidLimits)
        ));

        let pack_limits = PackLimits::default();
        let mut writer = PackWriter::new(pack_limits);
        let keys = [
            AssetKey {
                asset: 1,
                revision: 1,
            },
            AssetKey {
                asset: 2,
                revision: 1,
            },
        ];
        let model = ModelData {
            primitives: vec![ModelPrimitive::new(primitives::plane(Vec2::ONE, 8))],
            ..ModelData::default()
        };
        let pages = keys.map(|key| {
            let (reference, geometry) = Geometry::from_model(&model, Limits::default())
                .unwrap()
                .encode_page(key, Limits::default())
                .unwrap();
            let manifest = AssetManifest {
                key,
                geometry: Some(reference),
                materials: Vec::new(),
                textures: Vec::new(),
            }
            .encode_page(Limits::default())
            .unwrap();
            (manifest, geometry)
        });
        for (manifest, geometry) in &pages {
            manifest.push_to(&mut writer).unwrap();
            geometry.push_to(&mut writer).unwrap();
        }
        let dir =
            std::env::var_os("CARGO_TARGET_DIR").map_or_else(std::env::temp_dir, PathBuf::from);
        let path = dir.join(format!("w3d-cooked-host-{}.w3d", std::process::id()));
        writer.finish(&path).unwrap();
        let data = std::fs::read(&path).unwrap();
        std::fs::remove_file(path).unwrap();

        let source = SourceId {
            namespace: 0x7436,
            version: 1,
        };
        hub.open(
            Arc::new(MemorySource::new(source, data.into())),
            pack_limits,
        )
        .unwrap();
        engine.set_cooked_ceiling(8 << 10).unwrap();
        engine.enable_cooked(limits).unwrap();
        assert_eq!(engine.texture_stats().unwrap().max_upload_bytes, 8 << 10);

        let [first, second] = keys.map(|key| engine.request_cooked(source, key).unwrap());
        let timeout = Duration::from_secs(5);
        let start = Instant::now();
        let geometry_bytes = pages
            .iter()
            .map(|(_, geometry)| geometry.bytes().len() as u64)
            .sum();
        while engine.texture_stats().unwrap().geometry_bytes < geometry_bytes {
            assert!(
                start.elapsed() < timeout,
                "geometry did not reach the bounded host"
            );
            let report = engine.service_streaming(8, 16 << 20);
            if !report.more {
                std::thread::park_timeout(Duration::from_millis(2));
            }
        }

        let first_instance = engine
            .install_cooked(first)
            .unwrap()
            .expect("one geometry fits");
        assert!(
            engine.install_cooked(second).unwrap().is_none(),
            "both geometries exceed one grant"
        );
        assert!(
            engine
                .stream_host
                .as_ref()
                .unwrap()
                .ready_installs
                .iter()
                .any(|(ticket, _)| *ticket == second)
        );
        assert_eq!(engine.scene().node_count(), 1);
        assert!(matches!(
            engine.render_frame(start.elapsed()).unwrap(),
            FrameOutcome::Rendered(_)
        ));
        let second_instance = engine
            .install_cooked(second)
            .unwrap()
            .expect("new grant after submit");
        assert_eq!(engine.scene().node_count(), 2);
        assert!(matches!(
            engine.install_cooked(second),
            Err(CookedError::StaleTicket)
        ));

        engine.recover_device().unwrap();
        engine.replace_streaming_device(Budget::new(cost)).unwrap();
        assert_eq!(engine.texture_stats().unwrap().max_page_bytes, 8 << 10);
        assert!(matches!(
            engine.install_cooked(first),
            Err(CookedError::StaleTicket)
        ));
        assert!(matches!(
            engine.render_frame(start.elapsed()).unwrap(),
            FrameOutcome::Rendered(_)
        ));
        engine.remove_cooked(&first_instance).unwrap();
        engine.remove_cooked(&second_instance).unwrap();
        assert_eq!(engine.scene().node_count(), 0);
    }
}
