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
use crate::ledger::{Ledger, Present, SectionId, Swept};
use crate::painter::{PaintFrame, Painter};
use crate::queue::Device;
use crate::render::{Gpu, PaintService, Reported};
use crate::streaming::{self, FrameStreamUploads, StreamRetirements};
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
    surface_generation: u64,
    texture: Option<wgpu::SurfaceTexture>,
    /// The frame's command buffers, in submission order.
    commands: Vec<wgpu::CommandBuffer>,
    stream_uploads: FrameStreamUploads,
    stream_retirements: StreamRetirements,
    /// Bytes of immediate data every device is opened with.
    immediate_size: u32,
    wanted_texture_features: wgpu::Features,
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
    /// A backend whose devices negotiate optional textures and enable immediate data.
    pub(crate) fn new_with_textures(immediate_size: u32, wanted: wgpu::Features) -> Self {
        Self {
            immediate_size,
            wanted_texture_features: wanted,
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
        self.surface_generation = self
            .surface_generation
            .checked_add(1)
            .ok_or("surface generation exhausted")?;
        self.surface = Some((surface, config));
        Ok(())
    }

    fn has_device(&self) -> bool {
        self.device.is_some()
    }

    fn open_device(&mut self, section: &Section<'_>) -> Result<(), String> {
        let adapter = self.adapter.as_ref().ok_or("no adapter")?;
        let device = Device::open(
            adapter,
            self.immediate_size,
            self.wanted_texture_features,
            section,
        )?;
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
        if let Some(device) = &mut self.device {
            device.clear_capabilities();
        }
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
        let (Some(device), Some(texture), Some((_, config)), Some(adapter)) =
            (&self.device, &self.texture, &self.surface, &self.adapter)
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
        frame.set_capabilities(device, adapter);
        frame.surface_generation = self.surface_generation;
        match painter.encode(&mut frame) {
            Ok(()) => !self.commands.is_empty(),
            Err(_) => {
                self.commands.clear();
                false
            }
        }
    }

    fn upload(&mut self, painter: &mut Self::Painter, section: &Section<'_>) -> bool {
        let Some(device) = &self.device else {
            return false;
        };
        painter.upload(&device.sink(section, &self.stream_uploads));
        !self.stream_uploads.refused()
    }

    fn submit_frame(&mut self, section: &Section<'_>) -> bool {
        let commands = std::mem::take(&mut self.commands);
        let submitted = self
            .device
            .as_ref()
            .is_some_and(|device| !commands.is_empty() && device.submit_frame(section, commands));
        if submitted {
            self.stream_uploads.note_submission();
        }
        submitted
    }

    fn frame_section_ended(
        &mut self,
        swept: Swept,
        submitted: bool,
        present: Present,
        ledger: &impl Ledger,
    ) {
        self.stream_retirements.section_ended(
            &mut self.stream_uploads,
            swept,
            submitted,
            present,
            ledger,
        );
    }

    fn section_finished(&mut self, section: SectionId, completed: Nanos, ledger: &impl Ledger) {
        self.stream_retirements
            .section_finished(section, completed, ledger);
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
        if let Some(device) = &mut self.device {
            device.clear_cluster_capabilities();
        }
    }

    fn poll_once(&mut self) {
        if let Some(device) = &self.device {
            device.poll_once();
        }
    }

    fn lose(&mut self) {
        if let Some(device) = &mut self.device {
            device.lose();
            device.clear_capabilities();
        }
    }

    fn park_device(&mut self) {
        if let Some(mut device) = self.device.take() {
            // There may have been no ready painter to notify when the loss was observed.
            device.clear_capabilities();
            self.parked.push(device);
        }
    }

    fn service(&mut self, painter: &mut Self::Painter, drawable: bool) -> PaintService {
        streaming::service_painter(drawable, || painter.service())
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

#[cfg(test)]
mod texture_capability_tests {
    use engine_render::streaming::codec::TextureFormat;

    use super::*;
    use crate::observer::Observer;
    use crate::{CloseReason, Gate, SectionKind};
    use wgpu::{Features, TextureFormatFeatureFlags, TextureUsages};

    fn metal_backend(wanted: Features) -> Option<Wgpu> {
        let instance = Wgpu::instance();
        let request = instance.request_adapter(&wgpu::RequestAdapterOptions::default());
        let Ok(adapter) = pollster::block_on(request) else {
            assert!(
                std::env::var_os("W3D_REQUIRE_GPU").is_none(),
                "W3D_REQUIRE_GPU is set but there is no Metal adapter"
            );
            return None;
        };
        let has_immediates = adapter.features().contains(Features::IMMEDIATES)
            && adapter.limits().max_immediate_size >= 16;
        let mut backend = Wgpu::new_with_textures(if has_immediates { 16 } else { 0 }, wanted);
        backend.instance = Some(ManuallyDrop::new(instance));
        backend.adapter = Some(ManuallyDrop::new(adapter));
        Some(backend)
    }

    fn open(backend: &mut Wgpu, observer: &mut Observer, gate: &Gate, kind: SectionKind) {
        let epoch = gate.open().expect("opens");
        let section = gate.admit(epoch).expect("admitted");
        observer.section_begin(kind, epoch, epoch);
        let opened = backend.open_device(&section);
        let outcome = if opened.is_ok() {
            Present::NotApplicable
        } else {
            Present::Error
        };
        observer.section_end(outcome);
        drop(section);
        opened.expect("an observed Metal device opens");
        assert!(backend.reported().is_none());
    }

    fn verify_capabilities(backend: &Wgpu, wanted: Features, enabled: Features) {
        let current = backend.device.as_ref().expect("active device");
        let adapter = backend.adapter.as_ref().expect("Metal adapter");
        let device = current.device();
        let caps = current.texture_capabilities().expect("device snapshot");
        let immediate = if backend.immediate_size > 0 {
            Features::IMMEDIATES
        } else {
            Features::empty()
        };
        let passthrough = if cfg!(feature = "experimental-metal") {
            Features::PASSTHROUGH_SHADERS & adapter.features()
        } else {
            Features::empty()
        };
        assert_eq!(caps.wanted(), wanted);
        assert_eq!(caps.caps().adapter_features, adapter.features());
        assert_eq!(device.features(), enabled | immediate | passthrough);
        assert_eq!(caps.caps().device_features, device.features());
        assert_eq!(
            caps.caps().max_texture_dimension_2d,
            device.limits().max_texture_dimension_2d
        );
        assert_eq!(device.limits().max_immediate_size, backend.immediate_size);

        let expected_usages = TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING;
        for native in [
            TextureFormat::Rgba8Unorm,
            TextureFormat::Astc6x6UnormSrgb,
            TextureFormat::Astc6x6Hdr,
            TextureFormat::Bc7RgbaUnorm,
            TextureFormat::Etc2Rgba8Unorm,
        ] {
            let format = native.wgpu_format().expect("native format");
            let features = caps.format_features(format);
            if device.features().contains(format.required_features()) {
                assert!(
                    features.allowed_usages.contains(expected_usages),
                    "{native:?}"
                );
                assert!(
                    features
                        .flags
                        .contains(TextureFormatFeatureFlags::FILTERABLE),
                    "{native:?}"
                );
            } else {
                assert!(features.allowed_usages.is_empty(), "{native:?}");
                assert!(features.flags.is_empty(), "{native:?}");
            }
        }
        assert_eq!(
            caps.format_features(wgpu::TextureFormat::R32Float)
                .flags
                .contains(TextureFormatFeatureFlags::FILTERABLE),
            enabled.contains(Features::FLOAT32_FILTERABLE)
        );
        eprintln!(
            "Metal device {}: texture features {enabled:?}",
            current.generation()
        );
    }

    fn verify_frame_pairing(backend: &Wgpu) {
        let current = backend.device.as_ref().expect("active device");
        let previous = &backend.parked[0];
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let view = current
            .device()
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("texture capability pairing"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut commands = Vec::new();
        let caps = current.texture_capabilities().expect("current snapshot");
        let adapter = backend.adapter.as_ref().unwrap();
        let cluster = current.cluster_capabilities(adapter).unwrap();
        assert!(cluster.matches_device(current.device()));
        assert!(!cluster.matches_device(previous.device()));
        assert_eq!(cluster.features(), current.device().features());
        assert_eq!(cluster.limits(), &current.device().limits());
        assert_eq!(
            cluster.downlevel_flags(),
            adapter.get_downlevel_capabilities().flags
        );
        assert!(previous.cluster_capabilities(adapter).is_none());
        for (device, generation, matches) in [
            (current.device(), current.generation(), true),
            (current.device(), previous.generation(), false),
            (previous.device(), current.generation(), false),
        ] {
            let mut frame = PaintFrame::new(
                device,
                generation,
                &view,
                format,
                (1, 1),
                1.0,
                Nanos::from_millis(1),
                &mut commands,
            );
            assert!(frame.texture_capabilities().is_none());
            assert!(frame.cluster_capabilities().is_none());
            frame.set_capabilities(current, adapter);
            if matches {
                assert!(std::ptr::eq(frame.texture_capabilities().unwrap(), caps));
                assert!(std::ptr::eq(frame.cluster_capabilities().unwrap(), cluster));
            } else {
                assert!(frame.texture_capabilities().is_none());
                assert!(frame.cluster_capabilities().is_none());
            }
        }
    }

    fn verify_observer(mut observer: Observer, devices: u64) {
        let diagnostics = observer.diagnostics();
        assert_eq!(diagnostics.devices, devices);
        assert_eq!(diagnostics.commits_after_close, 0);
        assert_eq!(diagnostics.commits_outside_sections, 0);
        assert_eq!(diagnostics.created_after_close, 0);
        assert!(diagnostics.missing.is_none(), "{diagnostics:?}");
    }

    #[test]
    fn default_metal_device_reports_raw_capabilities_without_optional_features() {
        let empty = Features::empty();
        let Some(mut backend) = metal_backend(empty) else {
            return;
        };
        backend.immediate_size = 0;
        let mut observer = Observer::new();
        let gate = Gate::new();
        open(&mut backend, &mut observer, &gate, SectionKind::Open);
        verify_capabilities(&backend, empty, empty);
        verify_observer(observer, 1);
    }

    #[test]
    fn configured_metal_device_renegotiates_after_loss() {
        let optional = Features::TEXTURE_COMPRESSION_ASTC
            | Features::TEXTURE_COMPRESSION_ASTC_HDR
            | Features::TEXTURE_COMPRESSION_BC
            | Features::TEXTURE_COMPRESSION_ETC2
            | Features::FLOAT32_FILTERABLE;
        let wanted = optional | Features::TIMESTAMP_QUERY;
        let Some(mut backend) = metal_backend(wanted) else {
            return;
        };
        let offered = backend.adapter.as_ref().unwrap().features();
        let mut observer = Observer::new();
        let gate = Gate::new();
        open(&mut backend, &mut observer, &gate, SectionKind::Open);
        verify_capabilities(&backend, wanted, optional & offered);

        gate.close(CloseReason::Detach, || Nanos::from_millis(1));
        backend.lose();
        assert_eq!(backend.reported(), Some(Reported::Lost));
        assert!(
            backend
                .device
                .as_ref()
                .unwrap()
                .texture_capabilities()
                .is_none()
        );
        backend.park_device();
        assert!(!backend.has_device());

        open(&mut backend, &mut observer, &gate, SectionKind::Rebuild);
        verify_capabilities(&backend, wanted, optional & offered);
        let previous = &backend.parked[0];
        let current = backend.device.as_ref().unwrap();
        assert_ne!(previous.generation(), current.generation());
        assert_ne!(previous.device(), current.device());
        assert!(previous.texture_capabilities().is_none());
        verify_frame_pairing(&backend);
        verify_observer(observer, 2);
    }
}

#[cfg(test)]
#[path = "../tests/metal_stream_cluster/pixels.rs"]
mod cluster_pixel_tests;
