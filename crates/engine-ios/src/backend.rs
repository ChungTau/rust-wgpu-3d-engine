//! The real backend of the render thread: wgpu on Metal.
//!
//! Neither the instance, the adapter, a device nor a queue is ever dropped. A surface is dropped
//! only when the render loop has the ledger's proof that its GPU work finished.
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::ptr::NonNull;

use objc2_quartz_core::CATransaction;

use crate::acquire::Acquired;
use crate::gate::Section;
use crate::painter::{PaintFrame, Painter};
use crate::queue::Device;
use crate::render::{Gpu, Reported};
use crate::sys;
use crate::time::Nanos;

/// Exhaustive, with no wildcard arm: a variant that a wgpu upgrade adds fails to compile here
/// instead of being handled by accident.
impl From<wgpu::CurrentSurfaceTexture> for Acquired<wgpu::SurfaceTexture> {
    fn from(acquired: wgpu::CurrentSurfaceTexture) -> Self {
        use wgpu::CurrentSurfaceTexture as Current;
        match acquired {
            Current::Success(texture) => Self::Success(texture),
            Current::Suboptimal(texture) => Self::Suboptimal(texture),
            Current::Timeout => Self::Timeout,
            Current::Occluded => Self::Occluded,
            Current::Outdated => Self::Outdated,
            Current::Lost => Self::Lost,
            Current::Validation => Self::Validation,
        }
    }
}

/// wgpu, as the render thread uses it.
#[derive(Default)]
pub(crate) struct Wgpu {
    instance: Option<ManuallyDrop<wgpu::Instance>>,
    adapter: Option<ManuallyDrop<wgpu::Adapter>>,
    surface: Option<(wgpu::Surface<'static>, wgpu::SurfaceConfiguration)>,
    device: Option<ManuallyDrop<Device>>,
    /// Lost devices, kept to the end of the process.
    parked: Vec<ManuallyDrop<Device>>,
    format: Option<wgpu::TextureFormat>,
    stamp: u64,
    texture: Option<wgpu::SurfaceTexture>,
    /// The frame's command buffers, in submission order.
    commands: Vec<wgpu::CommandBuffer>,
    /// Bytes of immediate data every device is opened with.
    immediate_size: u32,
}

/// The devices kept, current and parked.
// Used only by the assertion below, which Rust 1.87 does not count as a use: without this it
// reports the alias as dead code. (Spelling the type out instead is too complex for clippy.)
#[allow(dead_code)]
type Kept<'a> = (
    &'a Option<ManuallyDrop<Device>>,
    &'a Vec<ManuallyDrop<Device>>,
);

/// Of no other types: neither a device nor a parked one is ever dropped.
const _: fn(&Wgpu) -> Kept<'_> = |this| (&this.device, &this.parked);

/// Runs `body`, which changes the layer's properties, in an explicit Core Animation transaction,
/// committed before it returns.
///
/// Changing a layer's properties outside an explicit transaction opens an implicit one on the
/// calling thread, which Core Animation commits when the thread's run loop next turns. The render
/// thread has no run loop, so the implicit transaction would never be committed: the changes
/// would wait for some later commit, and the transaction would keep a retain of the layer for
/// the rest of the process (measured on macOS with a window-less layer: one retain per configured
/// layer, never given back). Implicit animations are disabled as well; the host application's
/// layer returns no actions either.
fn in_transaction<R>(body: impl FnOnce() -> R) -> R {
    CATransaction::begin();
    CATransaction::setDisableActions(true);
    let result = body();
    CATransaction::commit();
    result
}

impl Wgpu {
    /// A backend whose devices enable `immediate_size` bytes of immediate data.
    pub(crate) fn new(immediate_size: u32) -> Self {
        Self {
            immediate_size,
            ..Self::default()
        }
    }

    fn instance() -> wgpu::Instance {
        let defaults = wgpu::InstanceDescriptor::new_without_display_handle();
        // The observer recognizes wgpu's hidden present buffer by its label.
        let flags = defaults
            .flags
            .difference(wgpu::InstanceFlags::DISCARD_HAL_LABELS);
        wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL,
            flags,
            ..defaults
        })
    }
}

impl Gpu for Wgpu {
    type Painter = Box<dyn Painter>;

    fn now(&self) -> Nanos {
        sys::now()
    }

    fn pool<R>(body: impl FnOnce() -> R) -> R {
        objc2::rc::autoreleasepool(|_| body())
    }

    fn create_surface(&mut self, layer: NonNull<c_void>) -> Result<(), String> {
        let instance = self
            .instance
            .get_or_insert_with(|| ManuallyDrop::new(Self::instance()));
        let target = wgpu::SurfaceTargetUnsafe::CoreAnimationLayer(layer.as_ptr());
        // SAFETY: the pointer is a live CAMetalLayer: the host checked its class and keeps a
        // retain of it until this thread has published that the surface is dropped, so it
        // outlives the surface, which is what `'static` stands for here. wgpu takes its own
        // retain for the surface's life.
        let surface = in_transaction(|| unsafe { instance.create_surface_unsafe(target) })
            .map_err(|error| error.to_string())?;
        if self.adapter.is_none() {
            let request = instance.request_adapter(&wgpu::RequestAdapterOptions {
                compatible_surface: Some(&surface),
                ..Default::default()
            });
            let adapter = pollster::block_on(request).map_err(|error| error.to_string())?;
            self.adapter = Some(ManuallyDrop::new(adapter));
        }
        let adapter = self.adapter.as_ref().ok_or("no adapter")?;
        let mut config = surface
            .get_default_config(adapter, 1, 1)
            .ok_or("no compatible surface format")?;
        config.format = prefer_srgb(config.format, &surface.get_capabilities(adapter).formats);
        if self.format != Some(config.format) {
            self.format = Some(config.format);
            self.stamp += 1;
        }
        self.surface = Some((surface, config));
        Ok(())
    }

    fn has_device(&self) -> bool {
        self.device.is_some()
    }

    fn open_device(&mut self, section: &Section<'_>) -> Result<(), String> {
        let adapter = self.adapter.as_ref().ok_or("no adapter")?;
        let device = Device::open(adapter, self.immediate_size, section)?;
        self.device = Some(ManuallyDrop::new(device));
        self.stamp += 1;
        Ok(())
    }

    fn reported(&self) -> Option<Reported> {
        self.device.as_ref()?.reported()
    }

    fn stamp(&self) -> u64 {
        self.stamp
    }

    fn device_ready(&mut self, painter: &mut Self::Painter) {
        if let (Some(device), Some(format)) = (&self.device, self.format) {
            let gpu = engine_render::ext::Gpu::new(device.device(), device.generation());
            painter.device_ready(gpu, format);
        }
    }

    fn device_lost(&mut self, painter: &mut Self::Painter) {
        painter.device_lost();
    }

    fn configure(&mut self, size: (u32, u32)) {
        if let (Some(device), Some((surface, config))) = (&self.device, &mut self.surface) {
            (config.width, config.height) = size;
            in_transaction(|| surface.configure(device.device(), config));
        }
    }

    fn acquire(&mut self) -> Acquired<()> {
        let Some((surface, _)) = &self.surface else {
            return Acquired::Lost;
        };
        let texture = &mut self.texture;
        Acquired::from(surface.get_current_texture()).map(|frame| *texture = Some(frame))
    }

    fn wants_frame(&mut self, painter: &mut Self::Painter) -> bool {
        painter.wants_frame()
    }

    fn encode(&mut self, painter: &mut Self::Painter, scale: f32, time: Nanos) -> bool {
        let (Some(device), Some(texture), Some((_, config))) =
            (&self.device, &self.texture, &self.surface)
        else {
            return false;
        };
        let view = texture.texture.create_view(&Default::default());
        self.commands.clear();
        let mut frame = PaintFrame::new(
            device.device(),
            device.generation(),
            &view,
            config.format,
            (config.width, config.height),
            scale,
            time,
            &mut self.commands,
        );
        match painter.encode(&mut frame) {
            Ok(()) => !self.commands.is_empty(),
            Err(_) => {
                self.commands.clear();
                false
            }
        }
    }

    fn upload(&mut self, painter: &mut Self::Painter, section: &Section<'_>) {
        if let Some(device) = &self.device {
            painter.upload(&device.sink(section));
        }
    }

    fn submit_frame(&mut self, section: &Section<'_>) {
        let commands = std::mem::take(&mut self.commands);
        if let (Some(device), false) = (&self.device, commands.is_empty()) {
            device.submit_frame(section, commands);
        }
    }

    fn present_frame(&mut self, section: &Section<'_>) {
        if let (Some(device), Some(texture)) = (&self.device, self.texture.take()) {
            device.present_frame(section, texture);
        }
    }

    fn drop_commands(&mut self) {
        self.commands.clear();
    }

    fn drop_texture(&mut self) {
        self.texture = None;
    }

    fn frame_dropped(&mut self, painter: &mut Self::Painter) {
        painter.frame_dropped();
    }

    fn trim(&mut self, painter: &mut Self::Painter) {
        painter.trim();
    }

    fn drop_surface(&mut self) {
        in_transaction(|| self.surface = None);
    }

    fn poll_once(&mut self) {
        if let Some(device) = &self.device {
            device.poll_once();
        }
    }

    fn lose(&mut self) {
        if let Some(device) = &self.device {
            device.lose();
        }
    }

    fn park_device(&mut self) {
        if let Some(device) = self.device.take() {
            self.parked.push(device);
        }
    }

    fn service(&mut self, painter: &mut Self::Painter) -> bool {
        painter.service()
    }

    fn error_message(&self) -> Option<String> {
        self.device.as_ref()?.error_message()
    }

    fn device_error(&mut self, painter: &mut Self::Painter, message: &str) {
        painter.device_error(message);
    }
}

/// The sRGB variant of the surface's default format when the surface supports it (on Metal,
/// `Bgra8UnormSrgb` for `Bgra8Unorm`), so that blending happens on linear values as on the
/// desktop; otherwise the default.
fn prefer_srgb(
    default: wgpu::TextureFormat,
    supported: &[wgpu::TextureFormat],
) -> wgpu::TextureFormat {
    let srgb = default.add_srgb_suffix();
    if supported.contains(&srgb) {
        srgb
    } else {
        default
    }
}

#[cfg(test)]
mod srgb_tests {
    use super::prefer_srgb;
    use wgpu::TextureFormat as F;

    #[test]
    fn the_srgb_variant_is_chosen_when_supported() {
        let metal = [F::Bgra8Unorm, F::Bgra8UnormSrgb, F::Rgba16Float];
        assert_eq!(prefer_srgb(F::Bgra8Unorm, &metal), F::Bgra8UnormSrgb);
        assert_eq!(prefer_srgb(F::Bgra8UnormSrgb, &metal), F::Bgra8UnormSrgb);
        assert_eq!(prefer_srgb(F::Bgra8Unorm, &[F::Bgra8Unorm]), F::Bgra8Unorm);
        assert_eq!(prefer_srgb(F::Rgba16Float, &metal), F::Rgba16Float);
    }
}
