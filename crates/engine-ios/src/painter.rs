//! The painter seam: what the application draws, and when.
//!
//! A painter is registered once ([`register_painter`](crate::register_painter)) and named by its
//! [`PainterId`] when a view is attached. It lives on the render thread from then on: every call
//! is made there, and [`unregister_painter`](crate::unregister_painter) drops it there (or, if
//! the render thread has not started yet, on the thread that unregisters it). The same
//! painter continues across surface losses, re-attachments of a view and device rebuilds; it is
//! told when a device becomes ready and when one is lost, and creates its GPU resources again.
//!
//! A painter never sees the queue's commit-capable calls. It encodes the command buffers of a frame
//! (usually one), which the render thread submits with one submit inside an admitted section, and stages writes through an
//! [`UploadSink`](crate::UploadSink) that only exists inside that section.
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
    /// One frame per display-link tick, while an epoch is open.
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
pub use apple::{PaintTarget, Painter};

#[cfg(target_vendor = "apple")]
mod apple {
    use super::PaintError;
    use crate::time::Nanos;
    use crate::UploadSink;

    /// The drawable of one frame, as a painter sees it.
    #[derive(Debug)]
    pub struct PaintTarget<'a> {
        /// A view of the drawable's texture.
        pub view: &'a wgpu::TextureView,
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

    /// What an application draws. Every call is made on the render thread.
    ///
    /// A painter must not keep the device beyond a call, call anything on a queue, wait for the
    /// GPU, or map buffers: the render thread owns submission, and waiting would stall the
    /// lifecycle barrier. A panic in a painter halts the render thread for good (the lifecycle
    /// state is then poisoned), so painters should not panic.
    ///
    /// **A painter is trusted code.** It is given the `wgpu::Device`, from which wgpu returns
    /// the queue (`Device::queue`). The host cannot stop a painter that breaks the contract above
    /// from submitting outside an admitted section, and its counters cannot prove when such a
    /// submission happened: the lifecycle guarantees do not cover it. See the crate's
    /// documentation, "Trusted extensions".
    pub trait Painter: Send + 'static {
        /// A device is ready to draw to surfaces of `format`: create (or create again) the GPU
        /// resources. Called before the first frame, and again after a device rebuild or a format
        /// change.
        fn device_ready(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat);

        /// The device was lost: forget what was created on it. A new device follows only once
        /// per process.
        fn device_lost(&mut self);

        /// In [`RenderMode::OnDemand`](crate::RenderMode::OnDemand): whether the scene changed and
        /// a frame should be drawn. Not asked in continuous mode.
        fn wants_frame(&mut self) -> bool;

        /// Encodes one frame into one command buffer. It is submitted inside an admitted section,
        /// or dropped unsubmitted if the app resigned meanwhile.
        fn encode(
            &mut self,
            device: &wgpu::Device,
            target: &PaintTarget<'_>,
        ) -> Result<wgpu::CommandBuffer, PaintError>;

        /// Encodes one frame into `commands`, an empty list: the command buffers that one submit
        /// commits, in order, inside the frame's admitted section, or all dropped unsubmitted.
        /// The render thread calls this one; by default it pushes what [`Painter::encode`]
        /// returns. On an error, whatever the list holds is dropped with the frame.
        fn encode_all(
            &mut self,
            device: &wgpu::Device,
            target: &PaintTarget<'_>,
            commands: &mut Vec<wgpu::CommandBuffer>,
        ) -> Result<(), PaintError> {
            commands.push(self.encode(device, target)?);
            Ok(())
        }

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
}
