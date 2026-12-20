//! The only code that holds a wgpu queue, and the only code that can commit, stage or wait.
//!
//! Every call here that may commit GPU work takes the [`Section`] that admits it, as a witness:
//! without a section, there is no way to reach the queue. The device and its queue are kept in
//! `ManuallyDrop` for the rest of the process: dropping a wgpu queue waits for the GPU to become
//! idle, which commits a command buffer of its own, outside any section; and dropping a device
//! after a loss could free what the GPU still uses. A lost device is parked, never dropped.
//!
//! The source-scan tests know this module by its two marker lines, and allow the queue's
//! commit-capable calls between them only.
// queue module: begin
use std::cell::OnceCell;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use engine_render::streaming::cluster::ClusterCapabilities;
use engine_render::streaming::codec::{TextureCapabilities, optional_texture_features};

use crate::gate::Section;
use crate::render::Reported;
use crate::streaming::{FrameStreamUploads, StreamUpload};

/// Errors that wgpu reports outside a return value, of one device. Its callbacks run inside wgpu
/// calls; they only store flags, and the first error's description.
#[derive(Debug, Default)]
pub(crate) struct Errors {
    raised: AtomicBool,
    lost: AtomicBool,
    /// What the first error said. The host fails on it, so later ones add nothing the
    /// application can act on; keeping only the first bounds the memory.
    first: Mutex<Option<String>>,
}

impl Errors {
    fn install(self: &Arc<Self>, device: &wgpu::Device) {
        let errors = Arc::clone(self);
        device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
            errors.raise(&error);
        }));
        let errors = Arc::clone(self);
        device.set_device_lost_callback(move |_, _| {
            errors.lost.store(true, Ordering::Relaxed);
        });
    }

    /// Records an error: its description if it is the first, then the flag.
    fn raise(&self, error: &dyn std::fmt::Display) {
        let mut first = self.first.lock().unwrap_or_else(PoisonError::into_inner);
        first.get_or_insert_with(|| error.to_string());
        drop(first);
        self.raised.store(true, Ordering::Release);
    }

    /// What the first error said, if there was one.
    pub(crate) fn message(&self) -> Option<String> {
        if !self.raised.load(Ordering::Acquire) {
            return None;
        }
        self.first
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// What the device reported so far. A loss wins over an error.
    pub(crate) fn reported(&self) -> Option<Reported> {
        if self.lost.load(Ordering::Relaxed) {
            return Some(Reported::Lost);
        }
        self.raised
            .load(Ordering::Relaxed)
            .then_some(Reported::Error)
    }
}

/// Passthrough shaders, if this build needs them and the adapter offers them: only the
/// experimental MSL fragment stages (programmable blending) use them, so without the
/// `experimental-metal` feature the device never enables them. Metal offers them on every
/// device; a device without them only loses that feature.
fn passthrough(offered: wgpu::Features) -> wgpu::Features {
    let wanted = if cfg!(feature = "experimental-metal") {
        wgpu::Features::PASSTHROUGH_SHADERS
    } else {
        wgpu::Features::empty()
    };
    offered & wanted
}

/// A device and its queue, for good.
#[derive(Debug)]
pub(crate) struct Device {
    device: ManuallyDrop<wgpu::Device>,
    queue: ManuallyDrop<wgpu::Queue>,
    errors: Arc<Errors>,
    /// Its device generation ([`engine_render::ext::next_generation`]): unique in the process,
    /// stamped on everything painters make on it, so that a handle of an earlier device is
    /// refused instead of reaching wgpu.
    generation: u64,
    /// Queried from this adapter and device before any painter can use the generation.
    texture_capabilities: Option<TextureCapabilities>,
    cluster_capabilities: OnceCell<ClusterCapabilities>,
    /// Where [`UploadSink::write_buffer`] and [`UploadSink::write_texture`] stage each write
    /// before performing it: empty between writes, and kept so that its capacity is reused
    /// (the steady state allocates nothing per write). It never asks for a batch ticket, so it
    /// holds no batch of a renderer's.
    scratch: Mutex<engine_render::UploadQueue>,
}

/// Of no other types: nothing here may drop either.
const _: fn(&Device) -> (&ManuallyDrop<wgpu::Device>, &ManuallyDrop<wgpu::Queue>) =
    |this| (&this.device, &this.queue);

impl Device {
    /// Opens the device through the observer, inside the admitted Open or Rebuild section:
    /// creating a device makes the command buffer of its staged writes. `immediate_size` bytes
    /// of immediate data are enabled (0: none).
    pub(crate) fn open(
        adapter: &wgpu::Adapter,
        immediate_size: u32,
        wanted: wgpu::Features,
        _: &Section<'_>,
    ) -> Result<Self, String> {
        let offered = adapter.features();
        let adapter_limits = adapter.limits();
        let mut required_limits =
            wgpu::Limits::downlevel_defaults().using_resolution(adapter_limits.clone());
        let mut required_features = wgpu::Features::empty();
        engine_render::require_immediates(
            immediate_size,
            offered,
            &adapter_limits,
            &mut required_features,
            &mut required_limits,
        )
        .map_err(|error| error.to_string())?;
        required_features |= passthrough(offered) | optional_texture_features(wanted, offered);
        let desc = wgpu::DeviceDescriptor {
            label: Some("engine-ios device"),
            required_features,
            required_limits,
            ..Default::default()
        };
        let opened = crate::observer::open_observed(adapter, &desc)?;
        // First: from here on, nothing drops either.
        let mut this = Self {
            device: ManuallyDrop::new(opened.0),
            queue: ManuallyDrop::new(opened.1),
            errors: Arc::default(),
            generation: engine_render::ext::next_generation(),
            texture_capabilities: None,
            cluster_capabilities: OnceCell::new(),
            scratch: Mutex::default(),
        };
        this.errors.install(&this.device);
        this.texture_capabilities = Some(TextureCapabilities::query(adapter, &this.device, wanted));
        Ok(this)
    }

    /// The device, for creating resources and encoding. It cannot commit anything.
    pub(crate) fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// The device generation, for the `ext` handles painters are given.
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    pub(crate) fn texture_capabilities(&self) -> Option<&TextureCapabilities> {
        self.texture_capabilities
            .as_ref()
            .filter(|_| !self.errors.lost.load(Ordering::Relaxed))
    }

    pub(crate) fn cluster_capabilities(
        &self,
        adapter: &wgpu::Adapter,
    ) -> Option<&ClusterCapabilities> {
        if self.errors.lost.load(Ordering::Relaxed) {
            return None;
        }
        Some(
            self.cluster_capabilities
                .get_or_init(|| ClusterCapabilities::query(adapter, &self.device)),
        )
    }

    pub(crate) fn clear_cluster_capabilities(&mut self) {
        self.cluster_capabilities.take();
    }

    pub(crate) fn clear_capabilities(&mut self) {
        self.texture_capabilities = None;
        self.clear_cluster_capabilities();
    }

    pub(crate) fn reported(&self) -> Option<Reported> {
        self.errors.reported()
    }

    /// What the device's first error said, if it reported one.
    pub(crate) fn error_message(&self) -> Option<String> {
        self.errors.message()
    }

    /// Once, without waiting. Best effort, and proof of nothing.
    pub(crate) fn poll_once(&self) {
        let _ = self.device.poll(wgpu::PollType::Poll);
    }

    /// Marks the device lost, then destroys it: from the mark on, nothing is admitted on it.
    pub(crate) fn lose(&self) {
        self.errors.lost.store(true, Ordering::Relaxed);
        self.device.destroy();
    }

    /// The frame's command buffers, in order, by one submit in the frame's section.
    pub(crate) fn submit_frame(&self, _: &Section<'_>, commands: Vec<wgpu::CommandBuffer>) -> bool {
        self.queue.submit(commands).is_some()
    }

    /// The paired present of the frame's section.
    pub(crate) fn present_frame(&self, _: &Section<'_>, texture: wgpu::SurfaceTexture) {
        self.queue.present(texture);
    }

    /// Where a painter stages its writes, for the length of the section.
    pub(crate) fn sink<'a>(
        &'a self,
        section: &'a Section<'_>,
        stream_uploads: &'a FrameStreamUploads,
    ) -> UploadSink<'a> {
        UploadSink {
            queue: &self.queue,
            generation: self.generation,
            scratch: &self.scratch,
            _section: section,
            stream_uploads,
        }
    }
}

/// Where a painter stages the writes of a frame. It exists only inside the frame's admitted
/// section; the frame's submit commits what was staged, before the frame's own commands.
///
/// The sink offers writes only: [`write_buffer`](Self::write_buffer),
/// [`write_texture`](Self::write_texture) and [`flush`](Self::flush), of opaque
/// [`ext`](engine_render::ext) handles. It gives out no queue (the raw accessor of earlier
/// releases is gone), and code outside this crate can neither build one nor reach its fields, so
/// a sink, and what it borrows, ends with its section:
///
/// ```compile_fail,E0599
/// fn stage(sink: &engine_ios::UploadSink<'_>) {
///     let _ = sink.queue();
/// }
/// ```
///
/// ```compile_fail,E0451
/// fn forge<'a>(
///     queue: &'a wgpu::Queue,
///     section: &'a engine_ios::Section<'a>,
/// ) -> engine_ios::UploadSink<'a> {
///     engine_ios::UploadSink { queue, generation: 1, _section: section }
/// }
/// ```
///
/// A [`Section`] cannot be made outside this crate either; only the gate admits one:
///
/// ```compile_fail,E0451
/// fn forge(gate: &engine_ios::Gate) -> engine_ios::Section<'_> {
///     engine_ios::Section { gate, epoch: 1 }
/// }
/// ```
///
/// Its writes take `ext` handles, not wgpu objects, so a restricted painter writes the buffers
/// it made with [`ext::Gpu`](engine_render::ext::Gpu) without ever holding a `wgpu::Buffer`:
///
/// ```compile_fail,E0277
/// fn stage(sink: &engine_ios::UploadSink<'_>, buffer: &engine_render::wgpu::Buffer) {
///     let _ = sink.write_buffer(buffer, 0, &[0; 4]);
/// }
/// ```
///
/// ```
/// fn stage(sink: &engine_ios::UploadSink<'_>, buffer: &engine_render::ext::Buffer) {
///     let _ = sink.write_buffer(buffer, 0, &[0; 4]);
/// }
/// ```
pub struct UploadSink<'a> {
    queue: &'a wgpu::Queue,
    generation: u64,
    /// The device's reused staging queue ([`Device`]'s `scratch`).
    scratch: &'a Mutex<engine_render::UploadQueue>,
    _section: &'a Section<'a>,
    stream_uploads: &'a FrameStreamUploads,
}

impl std::fmt::Debug for UploadSink<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UploadSink")
            .field("generation", &self.generation)
            .finish_non_exhaustive()
    }
}

impl UploadSink<'_> {
    pub(crate) fn admit_stream(
        &self,
        stream: StreamUpload,
    ) -> Result<(), engine_render::streaming::session::SessionError> {
        self.stream_uploads.admit(stream)
    }

    pub(crate) fn refuse_frame(&self) {
        self.stream_uploads.refuse();
    }

    /// The generation of the device the sink writes to ([`engine_render::ext::Gpu::generation`]).
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Writes what `body` stages, at once, as [`engine_render::ext::Staging`] checks it. The
    /// writes go through the device's reused queue, which is empty again when this returns:
    /// `body` stages all or nothing (a refused write stages nothing), and what it staged is
    /// flushed here. `body` runs no application code (callers convert their arguments first),
    /// so the lock is never taken twice.
    fn stage(
        &self,
        body: impl FnOnce(
            &mut engine_render::ext::Staging<'_>,
        ) -> Result<(), engine_render::RenderError>,
    ) -> Result<(), engine_render::RenderError> {
        let mut uploads = self.scratch.lock().unwrap_or_else(PoisonError::into_inner);
        let staged = body(&mut uploads.staging(self.generation));
        // Also after a refusal: performs nothing then, and leaves the queue empty either way.
        uploads.flush(self.queue);
        staged
    }

    /// Writes `data` to `buffer` at `offset`, as [`engine_render::ext::Staging::stage_buffer`]
    /// checks it. A buffer of an earlier device, a buffer without
    /// [`wgpu::BufferUsages::COPY_DST`], a write past its end
    /// ([`RenderError::Extension`](engine_render::RenderError::Extension)) or an offset or length
    /// that is not a multiple of 4 ([`RenderError::Unaligned`](engine_render::RenderError::Unaligned))
    /// is refused, and nothing is written.
    pub fn write_buffer<'b>(
        &self,
        buffer: impl Into<engine_render::ext::BufferRef<'b>>,
        offset: wgpu::BufferAddress,
        data: &[u8],
    ) -> Result<(), engine_render::RenderError> {
        // Before the lock: a conversion the application implements must not run under it.
        let buffer: engine_render::ext::BufferRef<'_> = buffer.into();
        self.stage(|staging| staging.stage_buffer(buffer, offset, data))
    }

    /// Writes texel rows for `region` of `texture` (`bytes_per_row` is the row pitch of
    /// `data`), as [`engine_render::ext::Staging::stage_texture`] checks it. A texture of an
    /// earlier device, or a write it could not take, is refused
    /// ([`RenderError::Extension`](engine_render::RenderError::Extension)) and nothing is
    /// written.
    pub fn write_texture(
        &self,
        texture: &engine_render::ext::Texture,
        region: engine_render::TextureRegion,
        bytes_per_row: u32,
        data: &[u8],
    ) -> Result<(), engine_render::RenderError> {
        self.stage(|staging| staging.stage_texture(texture, region, bytes_per_row, data))
    }

    /// Performs every write staged in `uploads`, as [`UploadQueue::flush`], and returns what it
    /// wrote. Writes only: the frame's submit commits them.
    ///
    /// [`UploadQueue::flush`]: engine_render::UploadQueue::flush
    pub fn flush(&self, uploads: &mut engine_render::UploadQueue) -> engine_render::UploadStats {
        uploads.flush(self.queue)
    }
}
// queue module: end

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passthrough_shaders_follow_the_experimental_feature() {
        let offered = wgpu::Features::PASSTHROUGH_SHADERS | wgpu::Features::TIMESTAMP_QUERY;
        let expected = if cfg!(feature = "experimental-metal") {
            wgpu::Features::PASSTHROUGH_SHADERS
        } else {
            wgpu::Features::empty()
        };
        assert_eq!(passthrough(offered), expected);
        assert_eq!(
            passthrough(wgpu::Features::empty()),
            wgpu::Features::empty()
        );
    }

    #[test]
    fn the_first_error_is_kept_with_its_description() {
        let errors = Errors::default();
        assert_eq!((errors.reported(), errors.message()), (None, None));
        errors.raise(&"the buffer bound at @binding(0) is too small");
        errors.raise(&"a later error");
        assert_eq!(errors.reported(), Some(Reported::Error));
        assert_eq!(
            errors.message().as_deref(),
            Some("the buffer bound at @binding(0) is too small")
        );
    }

    /// On a real device: an uncaptured validation error reaches the description, not only the
    /// flag. Skipped without an adapter, unless `W3D_REQUIRE_GPU` is set.
    #[test]
    fn a_device_error_keeps_what_wgpu_said() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()));
        let Ok(adapter) = adapter else {
            assert!(
                std::env::var_os("W3D_REQUIRE_GPU").is_none(),
                "W3D_REQUIRE_GPU is set but there is no Metal adapter"
            );
            return;
        };
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("a device");
        let errors = Arc::new(Errors::default());
        errors.install(&device);
        // Mapping for both reading and writing is invalid without a native-only feature.
        let _buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("invalid on purpose"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::MAP_WRITE,
            mapped_at_creation: false,
        });
        assert_eq!(errors.reported(), Some(Reported::Error));
        let message = errors.message().expect("a description");
        assert!(!message.is_empty());
    }

    /// The sink's writes take `ext` handles and refuse, without a device error, a handle of
    /// another device generation and a write the queue would reject. Skipped without an
    /// adapter, unless `W3D_REQUIRE_GPU` is set.
    #[test]
    fn the_sink_refuses_what_the_queue_would_not_take() {
        use engine_render::{RenderError, TextureRegion, ext};
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()));
        let Ok(adapter) = adapter else {
            assert!(
                std::env::var_os("W3D_REQUIRE_GPU").is_none(),
                "W3D_REQUIRE_GPU is set but there is no Metal adapter"
            );
            return;
        };
        // A compressed format, if the adapter has one: its writes must be block-aligned.
        let compressed = [
            (
                wgpu::Features::TEXTURE_COMPRESSION_BC,
                wgpu::TextureFormat::Bc1RgbaUnorm,
            ),
            (
                wgpu::Features::TEXTURE_COMPRESSION_ETC2,
                wgpu::TextureFormat::Etc2Rgb8Unorm,
            ),
        ]
        .into_iter()
        .find(|(feature, _)| adapter.features().contains(*feature));
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: compressed.map_or(wgpu::Features::empty(), |(feature, _)| feature),
            ..wgpu::DeviceDescriptor::default()
        }))
        .expect("a device");
        let errors = Arc::new(Errors::default());
        errors.install(&device);
        let (earlier, current) = (
            engine_render::ext::next_generation(),
            engine_render::ext::next_generation(),
        );
        let gate = crate::Gate::new();
        let epoch = gate.open().expect("opened");
        let section = gate.admit(epoch).expect("admitted");
        let scratch = Mutex::default();
        let stream_uploads = FrameStreamUploads::default();
        let sink = UploadSink {
            queue: &queue,
            generation: current,
            scratch: &scratch,
            _section: &section,
            stream_uploads: &stream_uploads,
        };
        let buffer = |generation: u64, usage: wgpu::BufferUsages| {
            ext::Gpu::new(&device, generation).create_buffer(&wgpu::BufferDescriptor {
                label: Some("sink test"),
                size: 16,
                usage,
                mapped_at_creation: false,
            })
        };
        let writable = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let refused = |result: Result<(), RenderError>| {
            matches!(
                result,
                Err(RenderError::Extension(_) | RenderError::Unaligned { .. })
            )
        };
        assert_eq!(sink.generation(), current);
        assert!(
            sink.write_buffer(&buffer(current, writable), 0, &[7; 16])
                .is_ok()
        );
        assert!(refused(sink.write_buffer(
            &buffer(earlier, writable),
            0,
            &[7; 16]
        )));
        let read_only = buffer(current, wgpu::BufferUsages::UNIFORM);
        assert!(refused(sink.write_buffer(&read_only, 0, &[7; 16])));
        assert!(refused(sink.write_buffer(
            &buffer(current, writable),
            8,
            &[7; 16]
        )));
        assert!(refused(sink.write_buffer(
            &buffer(current, writable),
            2,
            &[7; 4]
        )));
        let texture = ext::Gpu::new(&device, current).create_texture(&wgpu::TextureDescriptor {
            label: Some("sink test"),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let region = |width: u32| TextureRegion {
            mip_level: 0,
            x: 0,
            y: 0,
            width,
            height: 4,
        };
        assert!(
            sink.write_texture(&texture, region(4), 16, &[1; 64])
                .is_ok()
        );
        assert!(refused(sink.write_texture(
            &texture,
            region(8),
            32,
            &[1; 128]
        )));
        assert!(refused(sink.write_texture(
            &texture,
            region(4),
            16,
            &[1; 8]
        )));
        if let Some((_, format)) = compressed {
            let texture =
                ext::Gpu::new(&device, current).create_texture(&wgpu::TextureDescriptor {
                    label: Some("sink test, compressed"),
                    size: wgpu::Extent3d {
                        width: 8,
                        height: 8,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                });
            // A block and a half wide: wgpu would reject it, a fatal device error on the host.
            let six = TextureRegion {
                width: 6,
                ..region(8)
            };
            assert!(refused(sink.write_texture(&texture, six, 16, &[0; 32])));
            assert!(
                sink.write_texture(&texture, region(8), 16, &[0; 32])
                    .is_ok()
            );
        }
        // One reused queue for every write, empty between them.
        let scratch = scratch.lock().expect("not poisoned");
        assert_eq!(scratch.pending_bytes(), 0);
        let calls = if compressed.is_some() { 10 } else { 8 };
        assert_eq!(scratch.flush_count(), calls);
        drop(scratch);
        drop(section);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        assert_eq!(errors.reported(), None, "{:?}", errors.message());
    }
}
