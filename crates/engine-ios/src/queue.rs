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
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::gate::Section;
use crate::render::Reported;

/// Errors that wgpu reports outside a return value, of one device. Its callbacks run inside wgpu
/// calls; they only store flags.
#[derive(Debug, Default)]
pub(crate) struct Errors {
    raised: AtomicBool,
    lost: AtomicBool,
}

impl Errors {
    fn install(self: &Arc<Self>, device: &wgpu::Device) {
        let errors = Arc::clone(self);
        device.on_uncaptured_error(Arc::new(move |_: wgpu::Error| {
            errors.raised.store(true, Ordering::Relaxed);
        }));
        let errors = Arc::clone(self);
        device.set_device_lost_callback(move |_, _| {
            errors.lost.store(true, Ordering::Relaxed);
        });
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

/// A device and its queue, for good.
#[derive(Debug)]
pub(crate) struct Device {
    device: ManuallyDrop<wgpu::Device>,
    queue: ManuallyDrop<wgpu::Queue>,
    errors: Arc<Errors>,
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
        _: &Section<'_>,
    ) -> Result<Self, String> {
        let adapter_limits = adapter.limits();
        let mut required_limits =
            wgpu::Limits::downlevel_defaults().using_resolution(adapter_limits.clone());
        let mut required_features = wgpu::Features::empty();
        engine_render::require_immediates(
            immediate_size,
            adapter.features(),
            &adapter_limits,
            &mut required_features,
            &mut required_limits,
        )
        .map_err(|error| error.to_string())?;
        // Experimental MSL fragment stages (programmable blending) need passthrough shaders,
        // which Metal offers on every device; a device without them only loses that feature.
        if adapter
            .features()
            .contains(wgpu::Features::PASSTHROUGH_SHADERS)
        {
            required_features |= wgpu::Features::PASSTHROUGH_SHADERS;
        }
        let desc = wgpu::DeviceDescriptor {
            label: Some("engine-ios device"),
            required_features,
            required_limits,
            ..Default::default()
        };
        let opened = crate::observer::open_observed(adapter, &desc)?;
        // First: from here on, nothing drops either.
        let this = Self {
            device: ManuallyDrop::new(opened.0),
            queue: ManuallyDrop::new(opened.1),
            errors: Arc::default(),
        };
        this.errors.install(&this.device);
        Ok(this)
    }

    /// The device, for creating resources and encoding. It cannot commit anything.
    pub(crate) fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub(crate) fn reported(&self) -> Option<Reported> {
        self.errors.reported()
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
    pub(crate) fn submit_frame(&self, _: &Section<'_>, commands: Vec<wgpu::CommandBuffer>) {
        self.queue.submit(commands);
    }

    /// The paired present of the frame's section.
    pub(crate) fn present_frame(&self, _: &Section<'_>, texture: wgpu::SurfaceTexture) {
        self.queue.present(texture);
    }

    /// Where a painter stages its writes, for the length of the section.
    pub(crate) fn sink<'a>(&'a self, section: &'a Section<'_>) -> UploadSink<'a> {
        UploadSink {
            queue: &self.queue,
            _section: section,
        }
    }
}

/// Where a painter stages the writes of a frame. It exists only inside the frame's admitted
/// section; the frame's submit commits what was staged, before the frame's own commands.
pub struct UploadSink<'a> {
    queue: &'a wgpu::Queue,
    _section: &'a Section<'a>,
}

impl std::fmt::Debug for UploadSink<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UploadSink").finish_non_exhaustive()
    }
}

impl UploadSink<'_> {
    /// Stages a write of `data` to `buffer` at `offset`, as [`wgpu::Queue::write_buffer`].
    pub fn write_buffer(&self, buffer: &wgpu::Buffer, offset: wgpu::BufferAddress, data: &[u8]) {
        self.queue.write_buffer(buffer, offset, data);
    }

    /// Stages a write to a texture, as [`wgpu::Queue::write_texture`].
    pub fn write_texture(
        &self,
        texture: wgpu::TexelCopyTextureInfo<'_>,
        data: &[u8],
        layout: wgpu::TexelCopyBufferLayout,
        size: wgpu::Extent3d,
    ) {
        self.queue.write_texture(texture, data, layout, size);
    }

    /// Performs every write staged in `uploads`, as [`UploadQueue::flush`], and returns what it
    /// wrote. Writes only: the frame's submit commits them.
    ///
    /// [`UploadQueue::flush`]: engine_render::UploadQueue::flush
    pub fn flush(&self, uploads: &mut engine_render::UploadQueue) -> engine_render::UploadStats {
        uploads.flush(self.queue)
    }

    /// The queue, for staging writes that the methods above do not cover (for example
    /// `write_buffer_with`). **Writes only**: a painter must not submit, present, poll, wait or
    /// register callbacks on it. The render thread submits once the painter returns.
    #[deprecated(note = "use write_buffer, write_texture or flush")]
    pub fn queue(&self) -> &wgpu::Queue {
        self.queue
    }
}
// queue module: end
