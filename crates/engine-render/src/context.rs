//! Instance, adapter, device and queue creation, plus device-level error
//! collection.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::error::GpuError;
use crate::shader::{device_immediate_size, MAX_IMMEDIATE_SIZE};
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
    lost_reason: Mutex<Option<String>>,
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
            state.lost.store(true, Ordering::SeqCst);
            *state.lost_reason.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(format!("{reason:?}: {message}"));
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
            .lost_reason
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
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
    let mut required_features = config.required_features;
    require_immediates(
        config.immediate_size,
        adapter.features(),
        &adapter_limits,
        &mut required_features,
        &mut required_limits,
    )?;
    require_passthrough_shaders(
        config.passthrough_shaders,
        adapter.features(),
        &mut required_features,
    )?;
    if config.timestamp_queries && adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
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
        let instance = instance_for(config);
        let (adapter, device, queue) = open_device(&instance, config, None).await?;
        Ok(Self::assemble(
            instance,
            adapter,
            device,
            queue,
            config.clone(),
        ))
    }

    /// Creates a context and a surface for `target` (any window type
    /// implementing the raw-window-handle traits), picking an adapter that
    /// can present to it. Blocks until the device is ready.
    pub fn with_surface_target(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        config: &GpuConfig,
    ) -> Result<(Self, wgpu::Surface<'static>), GpuError> {
        let instance = instance_for(config);
        let surface = instance
            .create_surface(target)
            .map_err(|e| GpuError::CreateSurface(e.to_string()))?;
        Self::finish_with_surface(instance, surface, config)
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
        Self::finish_with_surface(instance, surface, config)
    }

    fn finish_with_surface(
        instance: wgpu::Instance,
        surface: wgpu::Surface<'static>,
        config: &GpuConfig,
    ) -> Result<(Self, wgpu::Surface<'static>), GpuError> {
        let (adapter, device, queue) =
            pollster::block_on(open_device(&instance, config, Some(&surface)))?;
        if !adapter.is_surface_supported(&surface) {
            return Err(GpuError::SurfaceUnsupported);
        }
        Ok((
            Self::assemble(instance, adapter, device, queue, config.clone()),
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
        Self::assemble(instance, adapter, device, queue, GpuConfig::default())
    }

    fn assemble(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
        config: GpuConfig,
    ) -> Self {
        let errors = GpuErrors::install(&device);
        Self {
            instance,
            adapter,
            device,
            queue,
            errors,
            config,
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
        let (adapter, device, queue) =
            pollster::block_on(open_device(&self.instance, &self.config, surface))?;
        self.errors = GpuErrors::install(&device);
        self.adapter = adapter;
        self.device = device;
        self.queue = queue;
        Ok(())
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
