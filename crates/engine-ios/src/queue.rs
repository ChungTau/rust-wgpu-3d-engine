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
use std::sync::{Arc, Mutex, PoisonError};

use crate::gate::Section;
use crate::render::Reported;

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
        required_features |= passthrough(adapter.features());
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
///
/// The sink offers writes only: [`write_buffer`](Self::write_buffer),
/// [`write_texture`](Self::write_texture) and [`flush`](Self::flush). It gives out no queue (the
/// raw accessor of earlier releases is gone), and code outside this crate can neither build one
/// nor reach its fields, so a sink, and what it borrows, ends with its section:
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
///     engine_ios::UploadSink { queue, _section: section }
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
/// This bounds what the sink hands out, not what a painter can do: a [`Painter`](crate::Painter)
/// is trusted code, given the `wgpu::Device` (from which wgpu 31 recovers the queue with
/// `Device::queue`). See the crate's documentation, "Trusted extensions".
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
}
