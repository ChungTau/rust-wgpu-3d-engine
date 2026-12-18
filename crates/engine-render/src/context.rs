//! Instance, adapter, device and queue creation, plus device-level error
//! collection.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::error::GpuError;
use crate::shader::{device_immediate_size, MAX_IMMEDIATE_SIZE};
use crate::streaming::codec::{optional_texture_features, TextureCapabilities};
use crate::target::normalize_sample_count;

/// Maximum number of uncaptured errors kept by [`GpuErrors`].
const MAX_ERRORS: usize = 64;

/// Which device limits to request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LimitsPolicy {
    /// WebGPU downlevel defaults, with texture size limits raised to what
    /// the adapter supports. Portable across mobile and desktop GPUs.
    #[default]
    Downlevel,
    /// Everything the adapter supports.
    Adapter,
}

/// How to pick and create the GPU device.
#[derive(Clone, Debug)]
pub struct GpuConfig {
    /// Backends to consider.
    pub backends: wgpu::Backends,
    /// Adapter power preference.
    pub power_preference: wgpu::PowerPreference,
    /// Use a software (fallback) adapter.
    pub force_fallback_adapter: bool,
    /// Device limits.
    pub limits: LimitsPolicy,
    /// Extra device features to require (creation fails if unsupported).
    pub required_features: wgpu::Features,
    /// Memory allocation strategy hint.
    pub memory_hints: wgpu::MemoryHints,
    /// Bytes of per-draw immediate data to enable (`var<immediate>` in
    /// WGSL, filled from [`Node::immediates`](crate::Node::immediates)).
    ///
    /// 0 (the default) leaves immediate data off. Otherwise it must be a
    /// multiple of 4 and at most [`MAX_IMMEDIATE_SIZE`]; the device is then
    /// created with [`wgpu::Features::IMMEDIATES`] and a
    /// `max_immediate_size` of at least this many bytes, and creation fails
    /// with [`GpuError::RequestDevice`] if the adapter cannot provide them.
    /// Shaders whose immediate block is larger than the device allows are
    /// rejected when their pipeline is created.
    pub immediate_size: u32,
    /// **Experimental.** Enables [`wgpu::Features::PASSTHROUGH_SHADERS`],
    /// which shaders with an MSL fragment stage need
    /// (`ValidatedShader::with_msl_fragment`, feature `experimental-metal`).
    /// Device creation fails with [`GpuError::RequestDevice`] if the adapter
    /// lacks it. Off by default.
    pub passthrough_shaders: bool,
    /// Requests [`wgpu::Features::TIMESTAMP_QUERY`] when the adapter offers
    /// it, so GPU time can be measured
    /// ([`EngineConfig::gpu_timing`](crate::EngineConfig::gpu_timing),
    /// [`Renderer::write_main_pass_timestamps`](crate::Renderer::write_main_pass_timestamps)).
    /// Unlike the other requests it never fails: without the feature,
    /// [`GpuCapabilities::timestamp_queries`] is false and nothing is
    /// timed. Off by default.
    pub timestamp_queries: bool,
}

impl Default for GpuConfig {
    /// Primary backends (Metal, Vulkan, DX12), high performance, downlevel
    /// limits, no extra features.
    fn default() -> Self {
        Self {
            backends: wgpu::Backends::PRIMARY,
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            limits: LimitsPolicy::Downlevel,
            required_features: wgpu::Features::empty(),
            memory_hints: wgpu::MemoryHints::Performance,
            immediate_size: 0,
            passthrough_shaders: false,
            timestamp_queries: false,
        }
    }
}

/// Adds [`wgpu::Features::PASSTHROUGH_SHADERS`] to `features` if `enabled`,
/// failing if the adapter (`adapter_features`) lacks it.
pub fn require_passthrough_shaders(
    enabled: bool,
    adapter_features: wgpu::Features,
    features: &mut wgpu::Features,
) -> Result<(), GpuError> {
    if !enabled {
        return Ok(());
    }
    if !adapter_features.contains(wgpu::Features::PASSTHROUGH_SHADERS) {
        return Err(GpuError::RequestDevice(
            "the adapter does not support passthrough shaders (Features::PASSTHROUGH_SHADERS)"
                .into(),
        ));
    }
    *features |= wgpu::Features::PASSTHROUGH_SHADERS;
    Ok(())
}

/// Adds what `immediate_size` bytes of immediate data need to a device
/// request: [`wgpu::Features::IMMEDIATES`] in `features` and a
/// `max_immediate_size` of at least `immediate_size` in `limits`.
///
/// Does nothing for 0. Fails if `immediate_size` is not a multiple of 4,
/// exceeds [`MAX_IMMEDIATE_SIZE`], or is more than the adapter supports
/// (`adapter_features`, `adapter_limits`).
pub fn require_immediates(
    immediate_size: u32,
    adapter_features: wgpu::Features,
    adapter_limits: &wgpu::Limits,
    features: &mut wgpu::Features,
    limits: &mut wgpu::Limits,
) -> Result<(), GpuError> {
    if immediate_size == 0 {
        return Ok(());
    }
    if !immediate_size.is_multiple_of(wgpu::IMMEDIATE_DATA_ALIGNMENT)
        || immediate_size > MAX_IMMEDIATE_SIZE
    {
        return Err(GpuError::RequestDevice(format!(
            "immediate_size {immediate_size} must be a multiple of {} and at most {MAX_IMMEDIATE_SIZE}",
            wgpu::IMMEDIATE_DATA_ALIGNMENT
        )));
    }
    if !adapter_features.contains(wgpu::Features::IMMEDIATES) {
        return Err(GpuError::RequestDevice(
            "the adapter does not support immediate data (Features::IMMEDIATES)".into(),
        ));
    }
    if adapter_limits.max_immediate_size < immediate_size {
        return Err(GpuError::RequestDevice(format!(
            "immediate_size {immediate_size} exceeds the adapter's max_immediate_size {}",
            adapter_limits.max_immediate_size
        )));
    }
    *features |= wgpu::Features::IMMEDIATES;
    limits.max_immediate_size = limits.max_immediate_size.max(immediate_size);
    Ok(())
}

/// What the device can do, captured at creation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuCapabilities {
    /// Adapter name.
    pub adapter_name: String,
    /// Backend in use.
    pub backend: wgpu::Backend,
    /// Kind of adapter.
    pub device_type: wgpu::DeviceType,
    /// Maximum 2D texture width/height.
    pub max_texture_dimension_2d: u32,
    /// Maximum storage buffer binding size in bytes.
    pub max_storage_buffer_binding_size: u64,
    /// Whether the device can run compute shaders with storage buffers.
    pub compute: bool,
    /// Bytes of immediate data a pipeline can use: the device's
    /// `max_immediate_size`, capped at [`MAX_IMMEDIATE_SIZE`]; 0 unless
    /// [`GpuConfig::immediate_size`] was set.
    pub max_immediate_size: u32,
    /// Whether shaders with an MSL fragment stage can be used: the device
    /// has [`wgpu::Features::PASSTHROUGH_SHADERS`] on Metal.
    pub msl_fragment_shaders: bool,
    /// Whether GPU time can be measured: the device has
    /// [`wgpu::Features::TIMESTAMP_QUERY`] (requested with
    /// [`GpuConfig::timestamp_queries`]).
    pub timestamp_queries: bool,
}

#[derive(Default)]
struct ErrorState {
    errors: Mutex<Vec<String>>,
    dropped: AtomicU64,
    lost: AtomicBool,
    loss: Mutex<DeviceLoss>,
}

#[derive(Default)]
struct DeviceLoss {
    reason: Option<(wgpu::DeviceLostReason, String)>,
    destroyed: Option<Box<dyn FnOnce() + Send>>,
}

impl ErrorState {
    fn report_loss(&self, reason: wgpu::DeviceLostReason, message: String) {
        let mut loss = self.loss.lock().unwrap_or_else(|e| e.into_inner());
        let destroyed = reason == wgpu::DeviceLostReason::Destroyed;
        loss.reason = Some((reason, message));
        self.lost.store(true, Ordering::SeqCst);
        let observer = loss.destroyed.take();
        drop(loss);
        if destroyed {
            if let Some(observer) = observer {
                observer();
            }
        }
    }
}

/// Collects errors that escaped every error scope and records device loss.
///
/// Installed on every device the [`GpuContext`] creates, replacing wgpu's
/// default handler (which panics). Cheap to clone; clones share state.
#[derive(Clone, Default)]
pub struct GpuErrors {
    state: Arc<ErrorState>,
}

impl std::fmt::Debug for GpuErrors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuErrors")
            .field("device_lost", &self.is_device_lost())
            .finish_non_exhaustive()
    }
}

impl GpuErrors {
    /// Creates a collector and installs it on `device` (uncaptured error
    /// handler and device-lost callback).
    pub fn install(device: &wgpu::Device) -> Self {
        let errors = Self::default();
        let state = Arc::clone(&errors.state);
        device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
            let mut list = state.errors.lock().unwrap_or_else(|e| e.into_inner());
            if list.len() < MAX_ERRORS {
                list.push(error.to_string());
            } else {
                state.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }));
        let state = Arc::clone(&errors.state);
        device.set_device_lost_callback(move |reason, message| {
            state.report_loss(reason, message);
        });
        errors
    }

    /// Takes the uncaptured errors collected so far (at most 64 are kept).
    pub fn take(&self) -> Vec<String> {
        std::mem::take(&mut *self.state.errors.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Number of errors dropped because more than 64 were pending.
    pub fn dropped(&self) -> u64 {
        self.state.dropped.load(Ordering::Relaxed)
    }

    /// Whether the device reported itself lost (or was destroyed).
    pub fn is_device_lost(&self) -> bool {
        self.state.lost.load(Ordering::SeqCst)
    }

    /// The reason given when the device was lost.
    pub fn device_lost_reason(&self) -> Option<String> {
        self.state
            .loss
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reason
            .as_ref()
            .map(|(reason, message)| format!("{reason:?}: {message}"))
    }

    // wgpu-core emits Destroyed only after the invalid device's queue is empty
    // and release_gpu_resources has run. Unknown (including HAL loss) is not proof.
    pub(crate) fn on_destroyed(&self, observer: impl FnOnce() + Send + 'static) {
        let mut loss = self.state.loss.lock().unwrap_or_else(|e| e.into_inner());
        match loss.reason.as_ref().map(|(reason, _)| reason) {
            None => loss.destroyed = Some(Box::new(observer)),
            Some(wgpu::DeviceLostReason::Destroyed) => {
                drop(loss);
                observer();
            }
            Some(_) => {}
        }
    }
}

/// An instance, adapter, device and queue.
#[derive(Debug)]
pub struct GpuContext {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    errors: GpuErrors,
    config: GpuConfig,
    wanted_textures: wgpu::Features,
}

fn instance_for(config: &GpuConfig) -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = config.backends;
    wgpu::Instance::new(desc)
}

async fn open_device(
    instance: &wgpu::Instance,
    config: &GpuConfig,
    surface: Option<&wgpu::Surface<'_>>,
    wanted_textures: wgpu::Features,
) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), GpuError> {
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: config.power_preference,
            force_fallback_adapter: config.force_fallback_adapter,
            compatible_surface: surface,
            apply_limit_buckets: false,
        })
        .await
        .map_err(|e| GpuError::NoAdapter(e.to_string()))?;
    let adapter_limits = adapter.limits();
    let mut required_limits = match config.limits {
        LimitsPolicy::Adapter => adapter_limits.clone(),
        LimitsPolicy::Downlevel => {
            wgpu::Limits::downlevel_defaults().using_resolution(adapter_limits.clone())
        }
    };
    let offered = adapter.features();
    let mut required_features =
        config.required_features | optional_texture_features(wanted_textures, offered);
    require_immediates(
        config.immediate_size,
        offered,
        &adapter_limits,
        &mut required_features,
        &mut required_limits,
    )?;
    require_passthrough_shaders(config.passthrough_shaders, offered, &mut required_features)?;
    if config.timestamp_queries && offered.contains(wgpu::Features::TIMESTAMP_QUERY) {
        required_features |= wgpu::Features::TIMESTAMP_QUERY;
    }
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("engine device"),
            required_features,
            required_limits,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: config.memory_hints.clone(),
            trace: wgpu::Trace::Off,
            default_queue: wgpu::QueueDescriptor::default(),
        })
        .await
        .map_err(|e| GpuError::RequestDevice(e.to_string()))?;
    Ok((adapter, device, queue))
}

impl GpuContext {
    /// Creates a context without a surface (offscreen rendering, tests),
    /// blocking until the device is ready.
    pub fn new_headless(config: &GpuConfig) -> Result<Self, GpuError> {
        pollster::block_on(Self::new_headless_async(config))
    }

    /// Async version of [`GpuContext::new_headless`].
    pub async fn new_headless_async(config: &GpuConfig) -> Result<Self, GpuError> {
        Self::new_headless_with_textures_async(config, wgpu::Features::empty()).await
    }

    /// Creates a headless context with the optional cooked texture features offered
    /// by the adapter.
    pub fn new_headless_with_textures(
        config: &GpuConfig,
        wanted: wgpu::Features,
    ) -> Result<Self, GpuError> {
        pollster::block_on(Self::new_headless_with_textures_async(config, wanted))
    }

    /// Async version of [`GpuContext::new_headless_with_textures`].
    pub async fn new_headless_with_textures_async(
        config: &GpuConfig,
        wanted: wgpu::Features,
    ) -> Result<Self, GpuError> {
        let instance = instance_for(config);
        let (adapter, device, queue) = open_device(&instance, config, None, wanted).await?;
        Ok(Self::assemble(
            instance,
            adapter,
            device,
            queue,
            config.clone(),
            wanted,
        ))
    }

    /// Creates a context and a surface for `target` (any window type
    /// implementing the raw-window-handle traits), picking an adapter that
    /// can present to it. Blocks until the device is ready.
    pub fn with_surface_target(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        config: &GpuConfig,
    ) -> Result<(Self, wgpu::Surface<'static>), GpuError> {
        Self::with_surface_target_and_textures(target, config, wgpu::Features::empty())
    }

    /// Creates a context and surface with the optional cooked texture features
    /// offered by the adapter.
    pub fn with_surface_target_and_textures(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        config: &GpuConfig,
        wanted: wgpu::Features,
    ) -> Result<(Self, wgpu::Surface<'static>), GpuError> {
        let instance = instance_for(config);
        let surface = instance
            .create_surface(target)
            .map_err(|e| GpuError::CreateSurface(e.to_string()))?;
        Self::finish_with_surface(instance, surface, config, wanted)
    }

    /// Like [`GpuContext::with_surface_target`] for raw handles (e.g. a
    /// `CAMetalLayer` owned by a native host).
    ///
    /// # Safety
    ///
    /// The handles in `target` must be valid and stay valid until the
    /// returned surface is dropped (see [`wgpu::SurfaceTargetUnsafe`]).
    #[allow(unsafe_code)]
    pub unsafe fn with_unsafe_surface_target(
        target: wgpu::SurfaceTargetUnsafe,
        config: &GpuConfig,
    ) -> Result<(Self, wgpu::Surface<'static>), GpuError> {
        let instance = instance_for(config);
        // SAFETY: forwarded to the caller.
        let surface = unsafe { instance.create_surface_unsafe(target) }
            .map_err(|e| GpuError::CreateSurface(e.to_string()))?;
        Self::finish_with_surface(instance, surface, config, wgpu::Features::empty())
    }

    fn finish_with_surface(
        instance: wgpu::Instance,
        surface: wgpu::Surface<'static>,
        config: &GpuConfig,
        wanted: wgpu::Features,
    ) -> Result<(Self, wgpu::Surface<'static>), GpuError> {
        let (adapter, device, queue) =
            pollster::block_on(open_device(&instance, config, Some(&surface), wanted))?;
        if !adapter.is_surface_supported(&surface) {
            return Err(GpuError::SurfaceUnsupported);
        }
        Ok((
            Self::assemble(instance, adapter, device, queue, config.clone(), wanted),
            surface,
        ))
    }

    /// Wraps objects created by the host. Installs a [`GpuErrors`]
    /// collector on `device`.
    pub fn from_parts(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
    ) -> Self {
        Self::assemble(
            instance,
            adapter,
            device,
            queue,
            GpuConfig::default(),
            wgpu::Features::empty(),
        )
    }

    fn assemble(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
        config: GpuConfig,
        wanted_textures: wgpu::Features,
    ) -> Self {
        let errors = GpuErrors::install(&device);
        Self {
            instance,
            adapter,
            device,
            queue,
            errors,
            config,
            wanted_textures,
        }
    }

    /// Creates another surface on this context's instance.
    pub fn create_surface(
        &self,
        target: impl Into<wgpu::SurfaceTarget<'static>>,
    ) -> Result<wgpu::Surface<'static>, GpuError> {
        let surface = self
            .instance
            .create_surface(target)
            .map_err(|e| GpuError::CreateSurface(e.to_string()))?;
        if !self.adapter.is_surface_supported(&surface) {
            return Err(GpuError::SurfaceUnsupported);
        }
        Ok(surface)
    }

    /// Replaces a lost device with a new one from the same instance (and a
    /// new adapter, compatible with `surface` if given). Every GPU object
    /// created from the old device is invalid afterwards: call
    /// [`Renderer::invalidate_device`](crate::Renderer::invalidate_device)
    /// and reconfigure surfaces.
    pub fn recreate_device(&mut self, surface: Option<&wgpu::Surface<'_>>) -> Result<(), GpuError> {
        let (adapter, device, queue) = pollster::block_on(open_device(
            &self.instance,
            &self.config,
            surface,
            self.wanted_textures,
        ))?;
        self.errors = GpuErrors::install(&device);
        self.adapter = adapter;
        self.device = device;
        self.queue = queue;
        Ok(())
    }

    /// Queries native cooked texture support for the current device.
    pub fn texture_capabilities(&self) -> TextureCapabilities {
        TextureCapabilities::query(&self.adapter, &self.device, self.wanted_textures)
    }

    /// The instance.
    pub fn instance(&self) -> &wgpu::Instance {
        &self.instance
    }

    /// The adapter.
    pub fn adapter(&self) -> &wgpu::Adapter {
        &self.adapter
    }

    /// The device.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// The queue.
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// The device's error collector.
    pub fn errors(&self) -> &GpuErrors {
        &self.errors
    }

    /// Whether the device was lost.
    pub fn is_device_lost(&self) -> bool {
        self.errors.is_device_lost()
    }

    /// Adapter information.
    pub fn adapter_info(&self) -> wgpu::AdapterInfo {
        self.adapter.get_info()
    }

    /// A summary of what the device supports.
    pub fn capabilities(&self) -> GpuCapabilities {
        let info = self.adapter.get_info();
        let limits = self.device.limits();
        GpuCapabilities {
            adapter_name: info.name,
            backend: info.backend,
            device_type: info.device_type,
            max_texture_dimension_2d: limits.max_texture_dimension_2d,
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            compute: limits.max_compute_workgroups_per_dimension > 0
                && limits.max_storage_buffers_per_shader_stage > 0,
            max_immediate_size: device_immediate_size(&self.device),
            msl_fragment_shaders: info.backend == wgpu::Backend::Metal
                && self
                    .device
                    .features()
                    .contains(wgpu::Features::PASSTHROUGH_SHADERS),
            timestamp_queries: self
                .device
                .features()
                .contains(wgpu::Features::TIMESTAMP_QUERY),
        }
    }

    /// The highest MSAA sample count ≤ `requested` supported for every
    /// format in `formats` (1 if none is).
    pub fn clamp_sample_count(&self, requested: u32, formats: &[wgpu::TextureFormat]) -> u32 {
        let mut samples = normalize_sample_count(requested);
        while samples > 1 {
            let supported = formats.iter().all(|f| {
                self.adapter
                    .get_texture_format_features(*f)
                    .flags
                    .sample_count_supported(samples)
            });
            if supported {
                break;
            }
            samples /= 2;
        }
        samples
    }

    /// Waits up to `timeout` for work already submitted to this device.
    /// Returns `Ok(true)` when it finishes and `Ok(false)` on a timeout.
    pub fn wait_idle_timeout(&self, timeout: Duration) -> Result<bool, crate::RenderError> {
        let poll_type = if timeout.is_zero() {
            wgpu::PollType::Poll
        } else {
            wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(timeout),
            }
        };
        match self.device.poll(poll_type) {
            Ok(status) => Ok(status.wait_finished()),
            Err(wgpu::PollError::Timeout) => Ok(false),
            Err(e) => Err(crate::RenderError::Validation(e.to_string())),
        }
    }

    /// Blocks until all submitted work has finished.
    pub fn wait_idle(&self) -> Result<(), crate::RenderError> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|e| crate::RenderError::Validation(e.to_string()))
    }
}

#[cfg(test)]
mod streaming_loss_tests {
    use super::*;

    #[test]
    fn only_destroyed_delivers_teardown_to_early_and_late_observers() {
        for reason in [
            wgpu::DeviceLostReason::Unknown,
            wgpu::DeviceLostReason::Destroyed,
        ] {
            let destroyed = reason == wgpu::DeviceLostReason::Destroyed;
            let errors = GpuErrors::default();
            let count = Arc::new(AtomicU64::new(0));
            let before = count.clone();
            errors.on_destroyed(move || {
                before.fetch_add(1, Ordering::Relaxed);
            });
            errors.state.report_loss(reason, String::new());
            assert!(errors.is_device_lost());
            assert_eq!(count.load(Ordering::Relaxed), u64::from(destroyed));

            let after = count.clone();
            errors.on_destroyed(move || {
                after.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(count.load(Ordering::Relaxed), 2 * u64::from(destroyed));
        }
    }
}

#[cfg(test)]
mod texture_capability_tests {
    use super::*;
    use crate::streaming::codec::TextureFormat;
    use wgpu::{Features, TextureFormatFeatureFlags, TextureFormatFeatures, TextureUsages};

    fn available(context: Result<GpuContext, GpuError>) -> Option<GpuContext> {
        match context {
            Ok(context) => Some(context),
            Err(error @ GpuError::NoAdapter(_))
                if std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") =>
            {
                eprintln!("SKIPPED (no GPU adapter): {error}");
                None
            }
            Err(error) => panic!("failed to create texture test context: {error}"),
        }
    }

    fn assert_device_caps(context: &GpuContext, wanted: Features) -> TextureCapabilities {
        let snapshot = context.texture_capabilities();
        assert_eq!(snapshot.wanted(), wanted);
        let caps = snapshot.caps();
        assert_eq!(caps.adapter_features, context.adapter().features());
        assert_eq!(caps.device_features, context.device().features());
        assert_eq!(
            caps.max_texture_dimension_2d,
            context.device().limits().max_texture_dimension_2d
        );
        snapshot
    }

    fn assert_effective_formats(context: &GpuContext, snapshot: &TextureCapabilities) {
        let use_adapter = context
            .device()
            .features()
            .contains(Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
            || !context
                .adapter()
                .get_downlevel_capabilities()
                .flags
                .contains(wgpu::DownlevelFlags::WEBGPU_TEXTURE_FORMAT_SUPPORT);
        let empty = TextureFormatFeatures {
            allowed_usages: TextureUsages::empty(),
            flags: TextureFormatFeatureFlags::empty(),
        };
        let enabled = context.device().features();
        let texture_usage = TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING;
        for &native in TextureFormat::ALL {
            let Some(format) = native.wgpu_format() else {
                continue;
            };
            let actual = snapshot.format_features(format);
            if !enabled.contains(format.required_features()) {
                assert_eq!(actual, empty, "{native:?}");
                continue;
            }
            let guaranteed = format.guaranteed_format_features(enabled);
            let expected = if use_adapter {
                let mut adapter = context.adapter().get_texture_format_features(format);
                if matches!(native, TextureFormat::R32Float | TextureFormat::Rgba32Float)
                    && !enabled.contains(Features::FLOAT32_FILTERABLE)
                {
                    adapter.flags.remove(TextureFormatFeatureFlags::FILTERABLE);
                }
                adapter
            } else {
                guaranteed
            };
            assert_eq!(actual, expected, "{native:?}");

            if actual.allowed_usages.contains(texture_usage) {
                let (width, height) = native.block_dimensions();
                let (_, error) = crate::scope::capture(context.device(), || {
                    context.device().create_texture(&wgpu::TextureDescriptor {
                        label: Some("native texture capability test"),
                        size: wgpu::Extent3d {
                            width,
                            height,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
                        format,
                        usage: texture_usage,
                        view_formats: &[],
                    })
                });
                assert!(error.is_none(), "{native:?}: {error:?}");
            }
        }
        for format in [
            wgpu::TextureFormat::Bc5RgSnorm,
            wgpu::TextureFormat::Rgb10a2Unorm,
        ] {
            assert_eq!(TextureFormat::from_wgpu(format), None);
            assert_eq!(snapshot.format_features(format), empty);
        }
    }

    #[test]
    fn texture_snapshot_matches_native_device_formats_before_and_after_recreation() {
        let wanted = Features::all();
        let config = GpuConfig::default();
        let Some(mut context) = available(GpuContext::new_headless_with_textures(&config, wanted))
        else {
            return;
        };
        let before = assert_device_caps(&context, wanted);
        let enabled = optional_texture_features(wanted, context.adapter().features());
        assert_eq!(
            context.device().features() - Features::CORE_FEATURES_AND_LIMITS,
            enabled
        );
        let info = context.adapter_info();
        eprintln!(
            "Texture capabilities on {} ({:?}): requested all, optional offered/enabled {enabled:?}, max 2D {}",
            info.name, info.backend, before.caps().max_texture_dimension_2d
        );
        assert_effective_formats(&context, &before);

        let old_device = context.device().clone();
        context.recreate_device(None).unwrap();
        assert_ne!(*context.device(), old_device);
        assert_eq!(
            context.device().features() - Features::CORE_FEATURES_AND_LIMITS,
            optional_texture_features(wanted, context.adapter().features())
        );
        let after = assert_device_caps(&context, wanted);
        assert_effective_formats(&context, &after);
        assert_eq!(before.caps().device_features, old_device.features());
    }

    #[test]
    fn ordinary_and_explicitly_disabled_contexts_do_not_enable_optional_texture_features() {
        let gpu = GpuConfig::default();
        let wanted = Features::empty();
        let Some(ordinary) = available(GpuContext::new_headless(&gpu)) else {
            return;
        };
        let disabled = GpuContext::new_headless_with_textures(&gpu, wanted).unwrap();
        for context in [&ordinary, &disabled] {
            let snapshot = assert_device_caps(context, wanted);
            assert_eq!(
                snapshot.caps().device_features - Features::CORE_FEATURES_AND_LIMITS,
                Features::empty()
            );
            assert_effective_formats(context, &snapshot);
        }
    }

    #[test]
    fn wrapping_parts_reports_device_limits_and_enabled_features_without_a_request() {
        let Some(context) = available(GpuContext::new_headless(&GpuConfig::default())) else {
            return;
        };
        let offered = context.adapter().features();
        let use_adapter_features = offered & Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
        let features = use_adapter_features | (offered & Features::TEXTURE_COMPRESSION_BC);
        let max_2d = 512;
        let (device, queue) =
            pollster::block_on(context.adapter().request_device(&wgpu::DeviceDescriptor {
                required_features: features,
                required_limits: wgpu::Limits {
                    max_texture_dimension_2d: max_2d,
                    ..wgpu::Limits::downlevel_defaults()
                },
                ..Default::default()
            }))
            .unwrap();
        let wrapped = GpuContext::from_parts(
            context.instance().clone(),
            context.adapter().clone(),
            device,
            queue,
        );
        let snapshot = assert_device_caps(&wrapped, Features::empty());
        assert_eq!(
            snapshot.caps().device_features - Features::CORE_FEATURES_AND_LIMITS,
            features
        );
        assert_eq!(snapshot.caps().max_texture_dimension_2d, max_2d);
        assert_effective_formats(&wrapped, &snapshot);
    }

    #[test]
    fn requesting_optional_textures_does_not_relax_required_feature_rejection() {
        let Some(context) = available(GpuContext::new_headless(&GpuConfig::default())) else {
            return;
        };
        let offered = context.adapter().features();
        let missing_optional =
            optional_texture_features(Features::all(), Features::all() - offered);
        let missing = missing_optional
            .iter()
            .next()
            .or_else(|| (Features::all() - offered).iter().next())
            .expect("adapter missing at least one wgpu feature for rejection test");
        let config = GpuConfig {
            required_features: missing,
            ..GpuConfig::default()
        };
        let result = GpuContext::new_headless_with_textures(&config, Features::all());
        assert!(
            matches!(result, Err(GpuError::RequestDevice(_))),
            "{result:?}"
        );
    }
}
