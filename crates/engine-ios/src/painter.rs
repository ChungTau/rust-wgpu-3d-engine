//! The painter seam: what the application draws, and when.
//!
//! A painter is registered once ([`register_painter`](crate::register_painter)) and named by its
//! [`PainterId`] when a view is attached. It lives on the render thread from then on: every call
//! is made there, and [`unregister_painter`](crate::unregister_painter) drops it there (or, if
//! the render thread has not started yet, on the thread that unregisters it). The same
//! painter continues across surface losses, re-attachments of a view and device rebuilds; it is
//! told when a device becomes ready and when one is lost, and creates its GPU resources again.
//!
//! A painter never sees the queue's commit-capable calls. It records the command buffers of a
//! frame (usually one) into encoders the host owns ([`PaintFrame::record`]), which the render
//! thread submits with one submit inside an admitted section, and stages writes through an
//! [`UploadSink`](crate::UploadSink) that only exists inside that section. Restricted by default,
//! it is given no wgpu object at all; raw wgpu is the `unsafe` opt-in [`PaintFrame::trusted`].
//!
//! The registry here is generic over the painter type, so that the render loop's tests use plain
//! values; the [`Painter`] trait itself names wgpu types and exists on Apple platforms only.
use std::sync::mpsc::{Receiver, TryRecvError};

/// Names a registered painter. Never reused within a process; 0 names none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PainterId(pub(crate) u64);

impl PainterId {
    /// No painter: a view attached with it acquires nothing.
    pub const NONE: Self = Self(0);

    /// The numeric value, stable within the process.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// When the render thread draws a frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum RenderMode {
    /// One frame per display-link tick, while an epoch is open. A change of a painter
    /// ([`wake`](crate::wake)) requests no frame of its own: the next tick's frame draws it, with
    /// every other change made since the last one. If no tick comes in time (50 ms after the
    /// last one, or one and a half tick periods for steady ticks slower than 30 Hz), the attached
    /// painter is asked as on demand, and draws the change if it wants a frame.
    #[default]
    Continuous = 1,
    /// A frame only when the painter wants one, an epoch begins, the view's size changes, or the
    /// application asks for one ([`request_frame`](crate::request_frame)). An idle, static scene
    /// acquires no drawable and commits nothing.
    OnDemand = 2,
}

impl RenderMode {
    /// The mode with this numeric value, if any.
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            1 => Some(Self::Continuous),
            2 => Some(Self::OnDemand),
            _ => None,
        }
    }

    /// The numeric value, stable across releases.
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Why a painter did not encode a frame. The frame is dropped: its drawable is released
/// unpresented and nothing is committed. The painter is asked again for the next frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PaintError(pub String);

impl std::fmt::Display for PaintError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PaintError {}

/// What reaches the render thread about painters, through a channel: sending never blocks.
pub(crate) enum PainterMail<P> {
    Register(PainterId, P),
    Unregister(PainterId),
}

/// Removes from `mail` every registration that an unregistration in the same mail cancels, and
/// that unregistration. Returns what is left, in its order, and the painters removed, for the
/// caller to drop.
///
/// A cancellation is matched in either order: ids are never reused and an unregistration is
/// always sent after its registration, but mail taken out and sent back while another thread
/// unregisters can arrive in the opposite order.
pub(crate) fn settle<P>(mail: Vec<PainterMail<P>>) -> (Vec<PainterMail<P>>, Vec<P>) {
    let unregistered: Vec<PainterId> = mail
        .iter()
        .filter_map(|mail| match mail {
            PainterMail::Unregister(id) => Some(*id),
            PainterMail::Register(..) => None,
        })
        .collect();
    let registered: Vec<PainterId> = mail
        .iter()
        .filter_map(|mail| match mail {
            PainterMail::Register(id, _) => Some(*id),
            PainterMail::Unregister(_) => None,
        })
        .collect();
    let mut kept = Vec::with_capacity(mail.len());
    let mut removed = Vec::new();
    for mail in mail {
        match mail {
            PainterMail::Register(id, painter) if unregistered.contains(&id) => {
                removed.push(painter);
            }
            PainterMail::Unregister(id) if registered.contains(&id) => {}
            other => kept.push(other),
        }
    }
    (kept, removed)
}

/// One registered painter on the render thread.
pub(crate) struct Slot<P> {
    pub(crate) id: PainterId,
    pub(crate) painter: P,
    /// The device stamp it was told about; 0 for none.
    pub(crate) ready: u64,
}

/// The render thread's painters.
pub(crate) struct Painters<P> {
    receiver: Receiver<PainterMail<P>>,
    slots: Vec<Slot<P>>,
}

impl<P> Painters<P> {
    pub(crate) fn new(receiver: Receiver<PainterMail<P>>) -> Self {
        Self {
            receiver,
            slots: Vec::new(),
        }
    }

    /// Takes in what was sent since. An unregistered painter is dropped here, on this thread.
    pub(crate) fn receive(&mut self) {
        loop {
            match self.receiver.try_recv() {
                Ok(PainterMail::Register(id, painter)) => self.slots.push(Slot {
                    id,
                    painter,
                    ready: 0,
                }),
                Ok(PainterMail::Unregister(id)) => {
                    let gone = self.slots.iter().position(|slot| slot.id == id);
                    if let Some(index) = gone {
                        drop(self.slots.remove(index));
                    }
                }
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
            }
        }
    }

    pub(crate) fn get_mut(&mut self, id: PainterId) -> Option<&mut Slot<P>> {
        self.slots.iter_mut().find(|slot| slot.id == id)
    }

    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = &mut Slot<P>> {
        self.slots.iter_mut()
    }
}

#[cfg(target_vendor = "apple")]
pub use apple::{PaintFrame, PaintTarget, Painter, TrustedPaint};

#[cfg(target_vendor = "apple")]
mod apple {
    use engine_render::streaming::cluster::ClusterCapabilities;
    use engine_render::streaming::codec::TextureCapabilities;
    use engine_render::{RenderError, ext};

    use super::PaintError;
    use crate::UploadSink;
    use crate::queue::Device;
    use crate::time::Nanos;

    /// The drawable of one frame, as a painter sees it.
    #[derive(Clone, Copy, Debug)]
    pub struct PaintTarget<'a> {
        /// A view of the drawable's texture: an opaque reference, for a colour attachment of a
        /// pass recorded with [`PaintFrame::record`].
        pub view: ext::TextureViewRef<'a>,
        /// The surface's texture format.
        pub format: wgpu::TextureFormat,
        /// Width in pixels.
        pub width: u32,
        /// Height in pixels.
        pub height: u32,
        /// Pixels per point of the view.
        pub scale: f32,
        /// When the frame began, on the crate's clock.
        pub time: Nanos,
    }

    /// One frame being encoded: what [`Painter::encode`] is given.
    ///
    /// It creates resources ([`gpu`](Self::gpu)) and records command buffers into encoders the
    /// host owns ([`record`](Self::record)), and hands out no wgpu object: neither the device
    /// nor anything that leads back to it and its queue (in wgpu 31 every wgpu object does).
    /// The command buffers it records are the frame's, in order; the host submits them with one
    /// submit inside the frame's admitted section, or drops them all with the frame.
    ///
    /// A painter cannot reach the device or the queue through it (each example is paired with the
    /// one-line change that compiles):
    ///
    /// ```compile_fail,E0616
    /// fn encode(frame: &mut engine_ios::PaintFrame<'_>) {
    ///     let _device = frame.device;
    /// }
    /// ```
    ///
    /// ```
    /// fn encode(frame: &mut engine_ios::PaintFrame<'_>) {
    ///     let _gpu = frame.gpu;
    /// }
    /// ```
    ///
    /// ```compile_fail,E0616
    /// fn encode(frame: &mut engine_ios::PaintFrame<'_>) {
    ///     let _device = frame.gpu.device;
    /// }
    /// ```
    ///
    /// ```
    /// fn encode(frame: &mut engine_ios::PaintFrame<'_>) {
    ///     let _features = frame.gpu.features();
    /// }
    /// ```
    ///
    /// ```compile_fail,E0599
    /// fn encode(frame: &mut engine_ios::PaintFrame<'_>) {
    ///     let _core = frame.target.view.as_core();
    /// }
    /// ```
    ///
    /// ```
    /// fn encode(frame: &mut engine_ios::PaintFrame<'_>) {
    ///     let _generation = frame.target.view.generation();
    /// }
    /// ```
    ///
    /// ```compile_fail,E0599
    /// fn encode(frame: &mut engine_ios::PaintFrame<'_>) {
    ///     frame.record("frame", |recorder| {
    ///         let _core = recorder.as_core();
    ///     });
    /// }
    /// ```
    ///
    /// ```
    /// fn encode(frame: &mut engine_ios::PaintFrame<'_>) {
    ///     let _ = frame.record("frame", |recorder| {
    ///         let _generation = recorder.generation();
    ///     });
    /// }
    /// ```
    ///
    /// The raw frame is `unsafe` ([`trusted`](Self::trusted)), so a crate that forbids
    /// `unsafe` code is restricted by construction:
    ///
    /// ```compile_fail,E0133
    /// fn encode(frame: &mut engine_ios::PaintFrame<'_>) {
    ///     let _device = frame.trusted().device;
    /// }
    /// ```
    ///
    /// ```compile_fail
    /// #![forbid(unsafe_code)]
    /// fn encode(frame: &mut engine_ios::PaintFrame<'_>) {
    ///     let _device = unsafe { frame.trusted() }.device;
    /// }
    /// ```
    ///
    /// ```
    /// fn encode(frame: &mut engine_ios::PaintFrame<'_>) {
    ///     // SAFETY: only shows that the trusted path compiles.
    ///     let _device = unsafe { frame.trusted() }.device;
    /// }
    /// ```
    pub struct PaintFrame<'a> {
        /// Creates resources on the frame's device (no queue, nothing that leads to one).
        pub gpu: ext::Gpu<'a>,
        /// The drawable.
        pub target: PaintTarget<'a>,
        device: &'a wgpu::Device,
        view: &'a wgpu::TextureView,
        commands: &'a mut Vec<wgpu::CommandBuffer>,
        capabilities: Option<(&'a Device, &'a wgpu::Adapter)>,
        pub(crate) surface_generation: u64,
    }

    impl std::fmt::Debug for PaintFrame<'_> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("PaintFrame")
                .field("gpu", &self.gpu)
                .field("target", &self.target)
                .field("commands", &self.commands.len())
                .finish_non_exhaustive()
        }
    }

    impl<'a> PaintFrame<'a> {
        /// The frame of `device` (of device generation `generation`) drawing into `view`;
        /// command buffers go to `commands`.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn new(
            device: &'a wgpu::Device,
            generation: u64,
            view: &'a wgpu::TextureView,
            format: wgpu::TextureFormat,
            (width, height): (u32, u32),
            scale: f32,
            time: Nanos,
            commands: &'a mut Vec<wgpu::CommandBuffer>,
        ) -> Self {
            Self {
                gpu: ext::Gpu::new(device, generation),
                target: PaintTarget {
                    view: ext::TextureViewRef::new(view, generation),
                    format,
                    width,
                    height,
                    scale,
                    time,
                },
                device,
                view,
                commands,
                capabilities: None,
                surface_generation: 0,
            }
        }

        pub(crate) fn set_capabilities(&mut self, device: &'a Device, adapter: &'a wgpu::Adapter) {
            self.capabilities = (self.device == device.device()
                && self.gpu.generation() == device.generation())
            .then_some((device, adapter));
        }

        /// Native texture support for this frame's exact host device and physical generation.
        pub(crate) fn texture_capabilities(&self) -> Option<&TextureCapabilities> {
            self.capabilities?.0.texture_capabilities()
        }

        /// Captured only when an indirect cluster strategy is requested on this device.
        pub(crate) fn cluster_capabilities(&self) -> Option<&ClusterCapabilities> {
            let (device, adapter) = self.capabilities?;
            device.cluster_capabilities(adapter)
        }

        /// Records one command buffer of the frame: the host opens an encoder, `record` records
        /// into it, and the host finishes it and adds it to the frame after those recorded
        /// before. Returns what `record` returned.
        ///
        /// An operation the [`ext::Recorder`] refused (a handle of an earlier device, a range
        /// out of bounds) recorded nothing; the command buffer is kept with what was recorded,
        /// and the first refusal is returned as the error. Returning it from
        /// [`Painter::encode`] (a [`PaintError`] converts from it with `?`) drops the frame.
        pub fn record<R>(
            &mut self,
            label: &str,
            record: impl FnOnce(&mut ext::Recorder<'_>) -> R,
        ) -> Result<R, RenderError> {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
            let (recorded, refused) = {
                let mut recorder = ext::Recorder::new(&mut encoder, self.gpu.generation());
                let recorded = record(&mut recorder);
                (recorded, recorder.take_error())
            };
            self.commands.push(encoder.finish());
            match refused {
                None => Ok(recorded),
                Some(error) => Err(error),
            }
        }

        /// How many command buffers the frame has so far.
        pub fn recorded(&self) -> usize {
            self.commands.len()
        }

        // trusted: begin
        /// The raw frame: the device, the drawable's view and the frame's command buffers.
        ///
        /// # Safety
        ///
        /// The device leads to its queue, and every wgpu object to its device. The caller
        /// promises what the host's own `unsafe` code (the admission gate, the ledger, the
        /// device and queue kept in `ManuallyDrop`) relies on and cannot check:
        ///
        /// - with these objects, and with anything reached from them (`as_core`, `get_queue`,
        ///   `as_hal`), it only creates and drops resources, encodes and pushes command buffers
        ///   to the frame's list; it never submits, presents, writes the queue, polls, waits or
        ///   maps, during the call or later;
        /// - it keeps no queue. It may keep the device (a `wgpu::Device` clone, as the
        ///   [`ScenePainter`](crate::ScenePainter)'s renderer does) and resources made on it
        ///   past the call, to use under this same contract from later calls of the painter on
        ///   the render thread only, and never after [`Painter::device_lost`] (it lets go of
        ///   the device there). A kept clone cannot drop the host's device, which the host
        ///   holds in `ManuallyDrop`.
        ///
        /// Work that breaks this escapes the gate: see the crate's documentation, "Extension
        /// tiers".
        pub unsafe fn trusted(&mut self) -> TrustedPaint<'_> {
            TrustedPaint {
                device: self.device,
                view: self.view,
                commands: self.commands,
            }
        }
        // trusted: end
    }

    // trusted: begin
    /// The raw wgpu objects of a frame ([`PaintFrame::trusted`]).
    pub struct TrustedPaint<'a> {
        /// The device (and through it, its queue: see the contract of
        /// [`PaintFrame::trusted`]).
        pub device: &'a wgpu::Device,
        /// A view of the drawable's texture.
        pub view: &'a wgpu::TextureView,
        /// The frame's command buffers, in submission order: push the ones to commit.
        pub commands: &'a mut Vec<wgpu::CommandBuffer>,
    }
    // trusted: end

    impl std::fmt::Debug for TrustedPaint<'_> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("TrustedPaint")
                .field("commands", &self.commands.len())
                .finish_non_exhaustive()
        }
    }

    impl From<RenderError> for PaintError {
        fn from(error: RenderError) -> Self {
            Self(error.to_string())
        }
    }

    /// What an application draws. Every call is made on the render thread.
    ///
    /// **A painter is restricted by default.** It is given [`ext::Gpu`] to create resources,
    /// records through [`PaintFrame::record`] into encoders the host owns, and stages writes
    /// through the [`UploadSink`]: none of them is, or leads to, a wgpu device or queue. So a
    /// painter written in safe Rust cannot reach the host's device or queue, and cannot submit,
    /// present, write the queue, poll or wait on them outside the host's admitted sections.
    /// Restricted is not a sandbox: a painter can still create invalid resources (a device
    /// error, which halts the host), panic, take a lot of time, or make a Metal queue or wgpu
    /// device of its own and wrap that device's objects with the safe `ext::Gpu::adopt_*` (a
    /// device mismatch, a device error), which the host does not police.
    ///
    /// A painter that needs raw wgpu calls `unsafe` [`PaintFrame::trusted`] and keeps its
    /// contract (the built-in [`ScenePainter`](crate::ScenePainter) does). The host cannot
    /// enforce that contract: see the crate's documentation, "Extension tiers".
    ///
    /// A painter must not block: waiting would stall the lifecycle barrier. A panic in a painter
    /// halts the render thread for good (the lifecycle state is then poisoned), so painters
    /// should not panic.
    pub trait Painter: Send + 'static {
        /// A device is ready to draw to surfaces of `format`: create (or create again) the GPU
        /// resources with `gpu`. Called before the first frame, and again after a device rebuild
        /// or a format change ([`ext::Gpu::generation`] tells a new device apart).
        fn device_ready(&mut self, gpu: ext::Gpu<'_>, format: wgpu::TextureFormat);

        /// The device was lost: forget what was created on it. A new device follows only once
        /// per process.
        fn device_lost(&mut self);

        /// Whether the scene changed and a frame should be drawn. Asked at every pass of the
        /// render thread in [`RenderMode::OnDemand`](crate::RenderMode::OnDemand); in continuous
        /// mode only for a change that no tick drew in time (see
        /// [`RenderMode::Continuous`](crate::RenderMode::Continuous)).
        fn wants_frame(&mut self) -> bool;

        /// Encodes one frame: its command buffers (usually one), recorded with
        /// [`PaintFrame::record`]. One submit commits them, in order, inside the frame's
        /// admitted section, or they are all dropped unsubmitted if the app resigned meanwhile.
        /// A frame of no command buffer is not drawn. On an error, whatever was recorded is
        /// dropped with the frame.
        fn encode(&mut self, frame: &mut PaintFrame<'_>) -> Result<(), PaintError>;

        /// Stages this frame's writes. Called inside the frame's admitted section, after
        /// [`Painter::encode`] and before the submit, which commits them first.
        fn upload(&mut self, sink: &UploadSink<'_>);

        /// The frame last encoded was dropped instead of submitted.
        fn frame_dropped(&mut self) {}

        /// The system is low on memory: release what can be created again.
        fn trim(&mut self) {}

        /// Called on every pass of the render thread, for every registered painter, attached
        /// or not, in any phase and whatever the gate says: apply what the application sent
        /// (for example scene commands) so that it does not pile up while the painter cannot
        /// draw. CPU work only: no wgpu call at all (the painter is given no device here).
        /// Returns true if more is waiting than one call applies; the render thread then
        /// looks again soon. By default nothing is done.
        fn service(&mut self) -> bool {
            false
        }

        /// The device reported an error outside any error scope (a validation or out-of-memory
        /// error), described by `message` (the first such error's description). The host fails
        /// right after this call and draws nothing more. Made once to every registered painter
        /// (the attached view's first), so that each application can learn why; by default
        /// nothing is done.
        fn device_error(&mut self, message: &str) {
            let _ = message;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(mail: &[PainterMail<&'static str>]) -> Vec<(bool, u64)> {
        mail.iter()
            .map(|mail| match mail {
                PainterMail::Register(id, _) => (true, id.0),
                PainterMail::Unregister(id) => (false, id.0),
            })
            .collect()
    }

    #[test]
    fn settle_drops_a_cancelled_registration_and_keeps_the_rest_in_order() {
        let mail = vec![
            PainterMail::Register(PainterId(1), "one"),
            PainterMail::Register(PainterId(2), "two"),
            PainterMail::Unregister(PainterId(9)),
            PainterMail::Register(PainterId(3), "three"),
            PainterMail::Unregister(PainterId(2)),
            // Sent back after the unregistration by another thread's settle.
            PainterMail::Unregister(PainterId(4)),
            PainterMail::Register(PainterId(4), "four"),
        ];
        let (kept, removed) = settle(mail);
        assert_eq!(removed, vec!["two", "four"]);
        assert_eq!(ids(&kept), vec![(true, 1), (false, 9), (true, 3)]);
        let (kept, removed) = settle::<&str>(Vec::new());
        assert!(kept.is_empty() && removed.is_empty());
    }

    /// Restricted painters on this machine's GPU. Skipped without an adapter, unless
    /// `W3D_REQUIRE_GPU` is set.
    #[cfg(target_vendor = "apple")]
    mod gpu {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        use engine_render::{RenderError, ext};

        use super::super::{PaintFrame, Painter};
        use crate::painters::{ClearPainter, TrianglePainter};
        use crate::time::Nanos;

        const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8UnormSrgb;

        /// A device, its queue, and a flag its uncaptured errors set.
        fn device() -> Option<(wgpu::Device, wgpu::Queue, Arc<AtomicBool>)> {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::METAL,
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            });
            let adapter = pollster::block_on(
                instance.request_adapter(&wgpu::RequestAdapterOptions::default()),
            );
            let Ok(adapter) = adapter else {
                assert!(
                    std::env::var_os("W3D_REQUIRE_GPU").is_none(),
                    "W3D_REQUIRE_GPU is set but there is no Metal adapter"
                );
                return None;
            };
            let (device, queue) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                    .expect("a device");
            let raised = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&raised);
            device.on_uncaptured_error(Arc::new(move |_: wgpu::Error| {
                flag.store(true, Ordering::Relaxed);
            }));
            Some((device, queue, raised))
        }

        fn target(device: &wgpu::Device) -> wgpu::TextureView {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("painter test target"),
                    size: wgpu::Extent3d {
                        width: 8,
                        height: 8,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default())
        }

        fn frame<'a>(
            device: &'a wgpu::Device,
            generation: u64,
            view: &'a wgpu::TextureView,
            commands: &'a mut Vec<wgpu::CommandBuffer>,
        ) -> PaintFrame<'a> {
            let time = Nanos::from_millis(1);
            PaintFrame::new(
                device,
                generation,
                view,
                FORMAT,
                (8, 8),
                2.0,
                time,
                commands,
            )
        }

        /// The built-in painters create, record and stage through `ext` only; their command
        /// buffers run without a device error.
        #[test]
        fn the_built_in_painters_are_restricted_and_draw() {
            let Some((device, queue, raised)) = device() else {
                return;
            };
            let (view, generation) = (target(&device), ext::next_generation());
            let mut commands = Vec::new();
            let mut triangle = TrianglePainter::new(true);
            triangle.device_ready(ext::Gpu::new(&device, generation), FORMAT);
            let mut clear = ClearPainter::default();
            clear.device_ready(ext::Gpu::new(&device, generation), FORMAT);
            let mut frame = frame(&device, generation, &view, &mut commands);
            assert_eq!(frame.target.view.generation(), generation);
            triangle.encode(&mut frame).expect("the triangle encodes");
            clear.encode(&mut frame).expect("the clear encodes");
            assert_eq!(frame.recorded(), 2);
            queue.submit(commands);
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            assert!(!raised.load(Ordering::Relaxed), "a device error");
        }

        /// A handle of an earlier device is refused by the recorder: the pass records nothing,
        /// the command buffer is still the frame's, `record` returns the refusal, and wgpu never
        /// sees the handle (no device error).
        #[test]
        fn a_stale_handle_is_refused_not_fatal() {
            let Some((device, queue, raised)) = device() else {
                return;
            };
            let view = target(&device);
            let (earlier, current) = (ext::next_generation(), ext::next_generation());
            let mut commands = Vec::new();
            let mut frame = frame(&device, current, &view, &mut commands);
            let stale = ext::TextureViewRef::new(&view, earlier);
            let recorded = frame.record("stale", |recorder| {
                let pass = recorder.render_pass(&ext::RenderPassDesc {
                    label: None,
                    color: &[Some(ext::ColorAttachment {
                        view: stale,
                        resolve_target: None,
                        ops: wgpu::Operations::default(),
                    })],
                    depth_stencil: None,
                });
                pass.is_recording()
            });
            assert!(
                matches!(&recorded, Err(RenderError::Extension(m)) if m.contains("generation")),
                "{recorded:?}"
            );
            assert_eq!(frame.recorded(), 1);
            // A painter's `?` drops the frame.
            let error: super::super::PaintError = recorded.unwrap_err().into();
            assert!(error.0.contains("refused"), "{error}");
            queue.submit(commands);
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            assert!(!raised.load(Ordering::Relaxed), "a device error");
        }

        /// A painter whose pipeline is of another format draws nothing and says why.
        #[test]
        fn the_triangle_refuses_another_format() {
            let Some((device, _queue, _)) = device() else {
                return;
            };
            let (view, generation) = (target(&device), ext::next_generation());
            let mut triangle = TrianglePainter::new(false);
            triangle.device_ready(
                ext::Gpu::new(&device, generation),
                wgpu::TextureFormat::Rgba8Unorm,
            );
            let mut commands = Vec::new();
            let mut frame = frame(&device, generation, &view, &mut commands);
            assert!(triangle.encode(&mut frame).is_err());
            assert_eq!(frame.recorded(), 0);
        }
    }
}
