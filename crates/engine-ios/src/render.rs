//! The render thread: one thread, for the life of the process, that owns every wgpu object and
//! makes every wgpu call. It draws while the UI thread has an epoch open, acknowledges and closes
//! out each one that is closed, and drops a surface only on the ledger's proof.
//!
//! The UI thread reaches it only through the [`Mailbox`], so it never waits for this thread,
//! however long a drawable or a configure takes. The loop is generic over [`Gpu`], what it does
//! with wgpu, and [`Ledger`], what it asks the command-buffer observer, so that tests drive it
//! with simulated ones and injected time.
//!
//! # One pass
//!
//! 1. Take in painters, finish what the GPU finished, then let every painter apply what waits
//!    for it (CPU work only).
//! 2. Unless the app is in the background: meet a new epoch (and begin its generation), then work
//!    while the epoch is open: create the surface, open the device in an Open or Rebuild
//!    section, configure (only once the generation's GPU work finished, so that a configure never
//!    waits), acquire a drawable, encode, read the word again, admit the Frame section, stage the
//!    painter's writes, submit, and present; or drop the frame, its commands first and then its
//!    texture.
//! 3. Acknowledge a closed epoch, close it out once its GPU work finished.
//! 4. Unless the app is in the background: release a detached generation on the ledger's word.
//! 5. Publish the state and the frame-time statistics; the closed-out epoch last, with release.
//! 6. Pick the pause.
//!
//! In the background nothing but steps 1, 3 and 5 runs (and a memory warning's trim): no wgpu
//! call that could reach the GPU. Every pass, and every frame within it, runs inside an
//! autorelease pool. A panic poisons the thread: everything it held is kept as it was, and it
//! never passes again.
//!
//! # Which pass draws
//!
//! A frame is due at a new epoch, a resize, the host's request and a memory warning. On demand
//! the attached painter is also asked at every pass. In continuous mode every tick of the owner
//! requests a frame, and a change of a painter only wakes this thread: its commands are applied
//! at once and drawn by the next tick's frame, so that any number of changes between two ticks
//! cost one frame. Only if the next tick does not come in time (the UI thread says when it
//! expects it) is the attached painter asked, and a frame drawn if it wants one: without ticks,
//! changes are drawn as on demand.
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::NonNull;
use std::time::Duration;

use crate::acquire::{Acquired, NoDrawable, NoDrawablePolicy, SurfaceState};
use crate::barrier::{Barrier, BarrierConfig, Halt, LOOK_AGAIN_NS, Release};
use crate::cadence::{Count, Cue};
use crate::frame_times::FrameSamples;
use crate::gate::{Phase, Section, Word};
use crate::host::{Mailbox, State};
use crate::ledger::{Finished, Ledger, Present, SectionId, SectionKind, Swept};
use crate::painter::{PainterId, Painters, RenderMode};
use crate::time::Nanos;

/// How often the render thread looks again while something is awaited.
pub(crate) const LOOK_AGAIN: Duration = Duration::from_nanos(LOOK_AGAIN_NS);

/// What a device reported outside a return value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reported {
    /// A validation or out-of-memory error: a failure.
    Error,
    /// The device is lost: rebuilt once per process.
    Lost,
}

/// Results of a CPU-only painter service pass.
#[derive(Clone, Copy, Default)]
pub(crate) struct PaintService {
    pub(crate) more: bool,
    pub(crate) changed: bool,
}

/// What the render thread does with wgpu, so that tests can do it instead. A call that may commit
/// takes the section that admits it. What is held stays held when a call panics, except what
/// submit and present take by value: wgpu drops that, and no commit follows.
pub(crate) trait Gpu {
    /// A registered painter, as this backend calls it.
    type Painter;

    fn now(&self) -> Nanos;
    /// Runs `body` inside an autorelease pool.
    fn pool<R>(body: impl FnOnce() -> R) -> R;

    /// The surface of `layer`, and before the first device what that needs.
    fn create_surface(&mut self, layer: NonNull<c_void>) -> Result<(), String>;
    fn has_device(&self) -> bool;
    fn open_device(&mut self, section: &Section<'_>) -> Result<(), String>;
    /// What the device reported so far. A loss wins over an error.
    fn reported(&self) -> Option<Reported>;
    /// Changes whenever a device is opened or the surface format changes; painters are told.
    fn stamp(&self) -> u64;
    fn device_ready(&mut self, painter: &mut Self::Painter);
    fn device_lost(&mut self, painter: &mut Self::Painter);
    fn configure(&mut self, size: (u32, u32));

    fn acquire(&mut self) -> Acquired<()>;
    fn wants_frame(&mut self, painter: &mut Self::Painter) -> bool;
    /// The frame's command buffers; false if the painter made none.
    fn encode(&mut self, painter: &mut Self::Painter, scale: f32, time: Nanos) -> bool;
    /// Staged writes, inside the frame's section.
    fn upload(&mut self, painter: &mut Self::Painter, section: &Section<'_>) -> bool;
    fn submit_frame(&mut self, section: &Section<'_>) -> bool;
    fn present_frame(&mut self, section: &Section<'_>);
    /// Associate exact stream receipts with a swept admitted frame section.
    fn frame_section_ended(
        &mut self,
        _swept: Swept,
        _submitted: bool,
        _present: Present,
        _ledger: &impl Ledger,
    ) {
    }
    /// A section whose real completion the barrier just consumed.
    fn section_finished(&mut self, _section: SectionId, _completed: Nanos, _ledger: &impl Ledger) {}
    /// Nothing if there are none, like the next; neither commits anything.
    fn drop_commands(&mut self);
    /// Unpresented.
    fn drop_texture(&mut self);
    fn frame_dropped(&mut self, painter: &mut Self::Painter);
    fn trim(&mut self, painter: &mut Self::Painter);

    fn drop_surface(&mut self);
    /// Once, without waiting.
    fn poll_once(&mut self);
    /// Marks the device lost, then destroys it.
    fn lose(&mut self);
    /// Keeps a lost device, and its queue, to the end of the process.
    fn park_device(&mut self);

    /// Lets `painter` apply what waits for it, on the CPU only: no wgpu call that could reach
    /// the GPU.
    fn service(&mut self, _painter: &mut Self::Painter, _drawable: bool) -> PaintService {
        PaintService::default()
    }
    /// What the device's first error said, if it reported one and kept it.
    fn error_message(&self) -> Option<String> {
        None
    }
    /// Tells `painter` of the device's error, before the host fails.
    fn device_error(&mut self, _painter: &mut Self::Painter, _message: &str) {}
}

/// How long the thread rests after a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pause {
    UntilWoken,
    For(Duration),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FrameOutcome {
    Unadmitted,
    RefusedUpload,
    Admitted,
}

/// The running generation.
#[derive(Debug, Default)]
struct Generation {
    painter: PainterId,
    surface: Option<SurfaceState>,
    size: (u32, u32),
    /// Its surface was configured before.
    configured: bool,
    /// The device and the painter were made ready, and the state is Running.
    prepared: bool,
    /// The surface or the device is lost, and the UI thread detaches it.
    over: bool,
    resize_pending: bool,
}

/// The render thread's state.
pub(crate) struct Owner<G: Gpu, L> {
    mail: &'static Mailbox,
    gpu: G,
    ledger: L,
    pub(crate) barrier: Barrier,
    painters: Painters<G::Painter>,
    generation: Option<Generation>,
    /// The last generation seen; 0 for none.
    id: u64,
    /// The last epoch seen.
    epoch: u64,
    /// A frame is due whatever the mode: a new epoch, a resize, a request or a memory warning.
    due: bool,
    /// In continuous mode: a painter was changed after the last frame drawn began (or has more
    /// waiting). The next tick's frame draws it; past the expected tick, the attached painter is
    /// asked.
    change: bool,
    /// The loss of the current device was counted.
    lost: bool,
    no_drawable: NoDrawablePolicy,
    /// No frame starts before this; `u64::MAX` waits for the next epoch.
    blocked_until: Nanos,
    frame: u64,
    /// Latest timed request observed waiting for the lead barrier.
    blocked_cadence: u64,
    /// Only positively submitted frame sections, for completion counts.
    submitted_frames: [Option<SectionId>; crate::barrier::MAX_FRAMES_IN_FLIGHT],
    /// CPU and GPU times of the presented frames.
    times: FrameSamples,
    /// A frame was presented in this pass.
    presented: bool,
}

impl<G: Gpu, L: Ledger> Owner<G, L> {
    pub(crate) fn new(
        mail: &'static Mailbox,
        config: BarrierConfig,
        gpu: G,
        ledger: L,
        painters: Painters<G::Painter>,
    ) -> Self {
        Self {
            mail,
            gpu,
            ledger,
            barrier: Barrier::new(config),
            painters,
            generation: None,
            id: 0,
            epoch: 0,
            due: false,
            change: false,
            lost: false,
            no_drawable: NoDrawablePolicy::default(),
            blocked_until: Nanos::UNSET,
            frame: 0,
            blocked_cadence: 0,
            submitted_frames: [None; crate::barrier::MAX_FRAMES_IN_FLIGHT],
            times: FrameSamples::default(),
            presented: false,
        }
    }

    /// One pass. After a panic there is no other: everything stays as it was, on purpose.
    pub(crate) fn turn(&mut self) -> Pause {
        if self.barrier.halt() == Halt::Poisoned {
            return Pause::UntilWoken;
        }
        let passed = catch_unwind(AssertUnwindSafe(|| G::pool(|| self.pass())));
        passed.unwrap_or_else(|_| {
            self.barrier.stop(Halt::Poisoned);
            self.mail.set_halt(Halt::Poisoned);
            Pause::UntilWoken
        })
    }

    fn pass(&mut self) -> Pause {
        // The word before anything else: a pass begins nothing in an epoch opened after it.
        let word = self.mail.gate.word();
        let phase = self.mail.app.read().phase;
        // Before the painters apply what was sent: a change noted after this is looked at by
        // the next pass, so no frame that misses it can clear it.
        self.change |= self.mail.take_change();
        self.painters.receive();
        // A completed stream receipt can free the last session slot. Service sees that capacity
        // before this pass decides whether an idle Continuous painter needs another frame.
        let gpu = &mut self.gpu;
        let submitted = &mut self.submitted_frames;
        let cadence = &self.mail.cadence;
        self.barrier.finish_with(
            gpu.now(),
            phase,
            &mut self.ledger,
            |id, completed, ledger| {
                if let Some(slot) = submitted.iter_mut().find(|slot| **slot == Some(id)) {
                    *slot = None;
                    cadence.count(Count::Completed);
                }
                gpu.section_finished(id, completed, ledger);
            },
        );
        let size = self.mail.geometry();
        let drawable = if word.is_open()
            && phase != Phase::Background
            && self.id == self.mail.generation()
            && self.gpu.reported().is_none()
            && self.barrier.halt() == Halt::None
            && size.0 != 0
            && size.1 != 0
        {
            self.generation
                .as_ref()
                .filter(|generation| !generation.over)
                .map(|generation| generation.painter)
        } else {
            None
        };
        let backlog = self.service(drawable);
        // What is left waits like a change.
        self.change |= backlog;
        if self.mail.take_trim() {
            self.trim();
        }
        let mut pause = Pause::UntilWoken;
        if phase != Phase::Background {
            if self.mail.take_loss() {
                self.gpu.lose();
            }
            self.meet(word);
            if word.is_open() {
                pause = self.work();
            }
        }
        let now = self.gpu.now();
        let mail = self.mail;
        if self.barrier.acknowledge(&mail.gate, &mut self.ledger, now) {
            mail.acknowledge(self.barrier.acknowledged());
        }
        self.barrier.close_out(&mail.gate, &mut self.ledger, now);
        if phase != Phase::Background {
            self.release();
        }
        self.report();
        self.rest(soon_if(backlog, pause), phase)
    }

    /// Every painter, attached or not, applies what waits for it: CPU work only, so it runs in
    /// any phase and whatever the gate says. A painter that cannot draw (no view, a hidden one,
    /// another view attached) would otherwise keep every change sent to it. True if one has
    /// more waiting.
    fn service(&mut self, drawable: Option<PainterId>) -> bool {
        let mut backlog = false;
        for slot in self.painters.iter_mut() {
            let result = self
                .gpu
                .service(&mut slot.painter, drawable == Some(slot.id));
            backlog |= result.more;
            self.change |= result.changed;
        }
        backlog
    }

    /// Before the host fails on a device error: every painter hears what the device said, so
    /// that each application learns why and not only that the host halted. All of them, the
    /// attached one first: the device is shared and the host stops drawing for good, and the
    /// error must reach someone even when no generation is running.
    fn tell_device_error(&mut self) {
        let message = self
            .gpu
            .error_message()
            .unwrap_or_else(|| "the GPU device reported an error".to_owned());
        let attached = self.generation.as_ref().map(|g| g.painter);
        let Self { painters, gpu, .. } = self;
        if let Some(slot) = attached.and_then(|painter| painters.get_mut(painter)) {
            gpu.device_error(&mut slot.painter, &message);
        }
        for slot in painters.iter_mut().filter(|slot| Some(slot.id) != attached) {
            gpu.device_error(&mut slot.painter, &message);
        }
    }

    /// A memory warning: every painter trims, and a frame follows.
    fn trim(&mut self) {
        let Self { painters, gpu, .. } = self;
        for slot in painters.iter_mut() {
            gpu.trim(&mut slot.painter);
        }
        self.due = true;
    }

    /// A new epoch, and the generation that a creating open made.
    fn meet(&mut self, word: Word) {
        if word.epoch() == self.epoch {
            return;
        }
        self.epoch = word.epoch();
        self.due = true;
        self.blocked_until = Nanos::UNSET;
        // A new epoch (the app is active again) starts the drawable count afresh.
        self.no_drawable = NoDrawablePolicy::default();
        self.mail.set_drawable_unavailable(false);
        let id = self.mail.generation();
        if self.id != id {
            self.id = id;
            self.barrier.begin(id);
            self.generation = Some(Generation {
                painter: self.mail.painter(),
                ..Generation::default()
            });
        }
    }

    /// Whether this epoch still admits work. Only `admit` decides.
    fn is_open(&self) -> bool {
        self.mail.gate.word().admits(self.epoch)
    }

    /// Last before a call that may commit. Refused while halted, on a device that reported
    /// anything, when the observer has little room, and by the gate itself.
    fn admit(&mut self) -> Option<Section<'static>> {
        let mail = self.mail;
        let reported = self.gpu.reported().is_some();
        self.barrier
            .admit(&mail.gate, self.epoch, reported, &self.ledger)
    }

    /// How a section ends that has `sound` to say if the device reported nothing.
    fn outcome(&self, sound: Present) -> Present {
        match self.gpu.reported() {
            None => sound,
            Some(Reported::Error) => Present::Error,
            Some(Reported::Lost) => Present::Lost,
        }
    }

    /// The sweep, then the end of the section, then its record. After an error or a loss the
    /// observer lets go of what the section left uncommitted: no call can commit it any more.
    fn end(&mut self, section: Section<'_>, kind: SectionKind, present: Present) -> Swept {
        let end = self.gpu.now();
        let swept = self.ledger.section_end(present);
        if kind == SectionKind::Frame && swept.committed != 0 {
            self.mail
                .cadence
                .add(Count::ObservedFrameCommit, swept.committed);
        }
        drop(section);
        self.barrier.section_ended(kind, end, swept);
        swept
    }

    fn fail(&mut self) {
        self.barrier.stop(Halt::Failed);
    }

    /// Whether the device has reported nothing. A loss ends the generation, an error everything.
    fn is_sound(&mut self) -> bool {
        match self.gpu.reported() {
            None => return true,
            Some(Reported::Lost) if !self.lost => {
                self.lost = true;
                self.barrier.device_lost();
                let Self { painters, gpu, .. } = self;
                for slot in painters.iter_mut().filter(|slot| slot.ready != 0) {
                    gpu.device_lost(&mut slot.painter);
                    slot.ready = 0;
                }
                self.end_generation(State::DeviceLost);
            }
            Some(Reported::Error) if self.barrier.halt() < Halt::Failed => {
                self.tell_device_error();
                self.fail();
            }
            Some(_) => {}
        }
        false
    }

    /// The UI thread detaches it.
    fn end_generation(&mut self, state: State) {
        if let Some(generation) = &mut self.generation {
            generation.over = true;
            // Once a detach was requested, its own states follow, and the last is for good.
            if !self.barrier.was_asked_to_detach() {
                self.mail.set_state(state);
            }
        }
    }

    fn work(&mut self) -> Pause {
        let size = self.mail.geometry();
        let Some(painter) = self.generation.as_ref().filter(|g| !g.over) else {
            return Pause::UntilWoken;
        };
        let painter = painter.painter;
        if size.0 == 0
            || size.1 == 0
            || self.barrier.halt() != Halt::None
            || !self.is_sound()
            || !self.is_ready()
        {
            return Pause::UntilWoken;
        }
        let now = self.gpu.now();
        // A new size is configured and tried at once, whatever the drawables before it did.
        let resized = self.generation.as_ref().map(|g| g.size) != Some(size);
        if now < self.blocked_until && !resized {
            return match self.blocked_until {
                Nanos(u64::MAX) => Pause::UntilWoken,
                until => Pause::For(Duration::from_nanos(until.since(now))),
            };
        }
        if self.generation.as_ref().map(|g| g.size) != Some(size) {
            self.due = true;
        }
        if !self.is_configured(size) {
            return Pause::For(LOOK_AGAIN);
        }
        if resized {
            self.no_drawable = NoDrawablePolicy::default();
            self.blocked_until = Nanos::UNSET;
        }
        let now = if self.mail.cadence.mode().is_some() {
            self.gpu.now()
        } else {
            now
        };
        let pending = self.pending_cadence(now);
        // Mandatory requests stay while frames are in flight.
        if !self.barrier.has_room_for_frame() {
            return self.cadence_blocked(pending, now);
        }
        if !self.ready(painter) {
            return Pause::UntilWoken;
        }
        self.due |= self.mail.take_request();
        let mut pause = Pause::UntilWoken;
        let mut scheduled = None;
        let wanted = if self.due {
            if let Some(cue) = pending {
                self.mail.cadence.claim(cue);
            }
            true
        } else if let Some(cue) = pending.filter(|cue| self.barrier.frames_in_flight() < cue.lead)
            && self.mail.cadence.claim(cue)
        {
            scheduled = Some(cue);
            true
        } else {
            if pending.is_some_and(|cue| self.barrier.frames_in_flight() >= cue.lead) {
                pause = self.cadence_blocked(pending, now);
            }
            match self.mail.frame_mode() {
                RenderMode::OnDemand => {
                    self.change = false;
                    self.wants_frame(painter)
                }
                RenderMode::Continuous if self.change => {
                    // Drawn by the next tick, if it comes in time; else by this thread, if the
                    // attached painter wants it (one that is not attached changed nothing here):
                    // past it, as on demand.
                    let deadline = self.mail.next_tick();
                    if now < deadline {
                        let wait = Duration::from_nanos(deadline.since(now));
                        pause = match pause {
                            Pause::UntilWoken => Pause::For(wait),
                            Pause::For(other) => Pause::For(wait.min(other)),
                        };
                        false
                    } else {
                        let wanted = self.wants_frame(painter);
                        self.change = wanted;
                        wanted
                    }
                }
                RenderMode::Continuous => false,
            }
        };
        if wanted && self.draw(painter, scheduled) {
            // Whatever was applied before it, it drew.
            (self.due, self.change) = (false, false);
        }
        pause
    }

    fn pending_cadence(&self, now: Nanos) -> Option<Cue> {
        let cue = self.mail.cadence.pending(self.epoch, self.id)?;
        if now >= cue.target {
            if self.mail.cadence.claim(cue) {
                self.mail.cadence.count(Count::Late);
            }
            None
        } else {
            Some(cue)
        }
    }

    fn cadence_blocked(&mut self, pending: Option<Cue>, now: Nanos) -> Pause {
        let Some(cue) = pending else {
            return Pause::UntilWoken;
        };
        if self.blocked_cadence != cue.sequence {
            self.blocked_cadence = cue.sequence;
            self.mail.cadence.count(Count::LeadBlocked);
        }
        Pause::For(Duration::from_nanos(cue.target.since(now)).min(LOOK_AGAIN))
    }

    /// Check immediately before an ordinary frame can begin work. The
    /// epoch admission independently protects mandatory and cadence frames.
    fn cadence_is_fresh(&self, cadence: Option<Cue>, now: Nanos) -> bool {
        let Some(cue) = cadence else {
            return true;
        };
        if !self.mail.cadence.is_current(cue) {
            self.mail.cadence.count(Count::Superseded);
            return false;
        }
        if now >= cue.target {
            self.mail.cadence.count(Count::Late);
            return false;
        }
        true
    }

    /// Whether the painter wants a frame (asked on demand, and in continuous mode for a change
    /// that no tick drew).
    fn wants_frame(&mut self, painter: PainterId) -> bool {
        let Self { painters, gpu, .. } = self;
        let slot = painters.get_mut(painter);
        slot.is_some_and(|slot| gpu.wants_frame(&mut slot.painter))
    }

    /// Tells the painter about the device, if it was not told about this one. False if there is
    /// no such painter.
    fn ready(&mut self, painter: PainterId) -> bool {
        let stamp = self.gpu.stamp();
        let Self { painters, gpu, .. } = self;
        let Some(slot) = painters.get_mut(painter) else {
            return false;
        };
        if slot.ready != stamp {
            gpu.device_ready(&mut slot.painter);
            slot.ready = stamp;
        }
        true
    }

    /// Creates what is missing. What a close interrupts continues in the next epoch.
    fn is_ready(&mut self) -> bool {
        let Some(generation) = &self.generation else {
            return false;
        };
        let (surface, prepared, painter) =
            (generation.surface, generation.prepared, generation.painter);
        if surface.is_none() {
            let Some(layer) = self.mail.layer().filter(|_| self.is_open()) else {
                return false;
            };
            if self.gpu.create_surface(layer).is_err() {
                self.fail();
                return false;
            }
            self.set_surface(SurfaceState::Unconfigured);
        }
        if !self.gpu.has_device() && !self.open_device() {
            return false;
        }
        if !prepared {
            if !self.is_open() {
                return false;
            }
            self.ready(painter);
            if !self.is_sound() {
                return false;
            }
            if let Some(generation) = &mut self.generation {
                generation.prepared = true;
            }
            self.mail.set_state(State::Running);
        }
        true
    }

    fn set_surface(&mut self, state: SurfaceState) {
        if let Some(generation) = &mut self.generation {
            generation.surface = Some(state);
        }
    }

    /// In a section of its own: creating a device makes the buffer of its staged writes.
    fn open_device(&mut self) -> bool {
        let kind = if self.barrier.lost_a_device() {
            SectionKind::Rebuild
        } else {
            SectionKind::Open
        };
        let Some(section) = self.admit() else {
            return false;
        };
        self.ledger.section_begin(kind, self.epoch, self.id);
        let opened = self.gpu.open_device(&section);
        // What the new device reported, if anything.
        let present = match opened {
            Ok(()) => {
                self.mail.note_device_opened(self.gpu.now());
                self.outcome(Present::NotApplicable)
            }
            Err(_) => Present::Error,
        };
        self.end(section, kind, present);
        if opened.is_err() {
            self.fail();
        }
        opened.is_ok()
    }

    /// Configures if the size changed or the surface asked for it. No texture is held here, and
    /// a configure that would wait for the GPU waits here instead, without blocking.
    fn is_configured(&mut self, size: (u32, u32)) -> bool {
        let Some(generation) = &self.generation else {
            return false;
        };
        if generation.surface == Some(SurfaceState::Configured) && generation.size == size {
            self.resized();
            return true;
        }
        let finished = match self.ledger.finished(self.id) {
            Finished::Waiting => false,
            Finished::Completed | Finished::Errored => true,
            // The first configure replaces nothing of its own, so the known buffers are enough.
            // One whose completed handler failed is missing, and never finishes. A missing record
            // halts the host (`Halt::Retained`) at the barrier's next look at the ledger, which
            // every pass begins with, so this only meets one that went missing during this pass.
            Finished::Missing(_) => {
                !generation.configured && self.barrier.unfinished_since().is_none()
            }
        };
        if !finished {
            if let Some(generation) = &mut self.generation {
                generation.resize_pending = true;
            }
            self.mail.set_state(State::ResizePending);
            return false;
        }
        if !self.is_open() {
            return false;
        }
        if let Some(generation) = &mut self.generation {
            // Before the call: a panic or an error leaves it unconfigured.
            generation.surface = Some(SurfaceState::Unconfigured);
            generation.configured = true;
            generation.size = size;
        }
        self.gpu.configure(size);
        // After a failed configure, acquiring is fatal inside wgpu.
        if !self.is_sound() {
            return false;
        }
        self.set_surface(SurfaceState::Configured);
        self.resized();
        true
    }

    fn resized(&mut self) {
        if let Some(generation) = &mut self.generation
            && std::mem::take(&mut generation.resize_pending)
        {
            self.mail.set_state(State::Running);
        }
    }

    /// One frame, or none of it. True if it was presented.
    fn draw(&mut self, painter: PainterId, cadence: Option<Cue>) -> bool {
        self.frame += 1;
        self.ledger.frame_begin(self.frame, self.epoch, self.id);
        let mut encoded = false;
        let result = G::pool(|| {
            let result = self.run_frame(painter, cadence, &mut encoded);
            if result == FrameOutcome::Unadmitted {
                self.gpu.drop_commands();
                self.gpu.drop_texture();
            }
            result
        });
        // With the pool drained, wgpu's last command-buffer references are gone too.
        match result {
            FrameOutcome::Unadmitted => self.ledger.drop_frame(self.frame),
            FrameOutcome::RefusedUpload => self.ledger.drop_refused_frame(self.frame),
            FrameOutcome::Admitted => {}
        }
        if encoded
            && result != FrameOutcome::Admitted
            && let Some(slot) = self.painters.get_mut(painter)
        {
            self.gpu.frame_dropped(&mut slot.painter);
        }
        self.presented
    }

    /// The word is read before and after acquiring and after encoding; `admit` decides.
    fn run_frame(
        &mut self,
        painter: PainterId,
        cadence: Option<Cue>,
        encoded: &mut bool,
    ) -> FrameOutcome {
        if !self.is_open() || !self.is_sound() {
            return FrameOutcome::Unadmitted;
        }
        if cadence.is_some() && !self.cadence_is_fresh(cadence, self.gpu.now()) {
            return FrameOutcome::Unadmitted;
        }
        if !self.acquire() || !self.is_open() || !self.is_sound() {
            return FrameOutcome::Unadmitted;
        }
        let (scale, time) = (self.mail.scale(), self.gpu.now());
        if !self.cadence_is_fresh(cadence, time) {
            return FrameOutcome::Unadmitted;
        }
        let Self { painters, gpu, .. } = self;
        let Some(slot) = painters.get_mut(painter) else {
            return FrameOutcome::Unadmitted;
        };
        // From here on the painter hears of a dropped frame, also if its encode failed.
        *encoded = true;
        let made = gpu.encode(&mut slot.painter, scale, time);
        // The frame's CPU time begins with the encode: acquiring the drawable is not counted.
        let encode_ns = self.gpu.now().since(time);
        if !made || !self.is_sound() || !self.is_open() {
            return FrameOutcome::Unadmitted;
        }
        if cadence.is_some() && !self.cadence_is_fresh(cadence, self.gpu.now()) {
            return FrameOutcome::Unadmitted;
        }
        self.submit_and_present(painter, encode_ns)
    }

    fn acquire(&mut self) -> bool {
        let acquired = self.gpu.acquire();
        let open = self.is_open();
        let missing = acquired.is_missing_drawable();
        let (texture, state) = acquired.resolve();
        self.set_surface(state);
        match state {
            SurfaceState::Configured | SurfaceState::Unconfigured => {}
            SurfaceState::Lost => self.end_generation(State::SurfaceLost),
            SurfaceState::Invalid => {
                // A failure, unless the device is marked lost.
                if self.is_sound() {
                    self.fail();
                }
            }
        }
        if texture.is_some() {
            self.no_drawable.acquired();
        } else if missing {
            self.blocked_until = match self.no_drawable.failed(open) {
                NoDrawable::RetryAfter(pause) => self.gpu.now().saturating_add(pause),
                NoDrawable::Report => self
                    .gpu
                    .now()
                    .saturating_add(NoDrawablePolicy::SLOW_BACKOFF_NS),
                NoDrawable::NextEpoch => Nanos(u64::MAX),
            };
        }
        self.mail
            .set_drawable_unavailable(self.no_drawable.is_reported());
        texture.is_some()
    }

    /// The Frame section: the painter's writes, one submit and, unless the device reported
    /// anything, its present, whatever the UI thread does meanwhile. A presented frame's CPU time
    /// is `encode_ns` and the section's.
    fn submit_and_present(&mut self, painter: PainterId, encode_ns: u64) -> FrameOutcome {
        let Some(section) = self.admit() else {
            return FrameOutcome::Unadmitted;
        };
        self.mail.cadence.count(Count::Admitted);
        let begun = self.gpu.now();
        self.ledger
            .section_begin(SectionKind::Frame, self.epoch, self.id);
        let can_submit = self
            .painters
            .get_mut(painter)
            .is_some_and(|slot| self.gpu.upload(&mut slot.painter, &section));
        if !can_submit {
            self.gpu.drop_commands();
            self.gpu.drop_texture();
            let present = Present::NotApplicable;
            let swept = self.end(section, SectionKind::Frame, present);
            self.gpu
                .frame_section_ended(swept, false, present, &self.ledger);
            self.is_sound();
            return FrameOutcome::RefusedUpload;
        }
        let submitted = if self.gpu.reported().is_none() {
            self.gpu.submit_frame(&section)
        } else {
            self.gpu.drop_commands();
            false
        };
        if submitted {
            self.mail.cadence.count(Count::Submitted);
        }
        let sound = if submitted && self.gpu.reported().is_none() {
            self.mail.cadence.count(Count::PresentCall);
            self.gpu.present_frame(&section);
            Present::Ok
        } else {
            self.gpu.drop_texture();
            Present::Error
        };
        let present = self.outcome(sound);
        let swept = self.end(section, SectionKind::Frame, present);
        if submitted
            && swept.committed != 0
            && let Some(slot) = self.submitted_frames.iter_mut().find(|slot| slot.is_none())
        {
            *slot = Some(swept.section);
        }
        self.gpu
            .frame_section_ended(swept, submitted, present, &self.ledger);
        if self.is_sound() && submitted {
            let now = self.gpu.now();
            self.mail.note_present(now);
            self.times
                .push_cpu(encode_ns.saturating_add(now.since(begun)));
            self.presented = true;
        } else if !submitted && self.gpu.reported().is_none() {
            // Missing native submit evidence cannot authorize a paired present or another try
            // on the same apparently healthy device. Loss recovery follows its existing path.
            self.fail();
        }
        FrameOutcome::Admitted
    }

    /// Drops or retains a detached generation, if the barrier says so.
    fn release(&mut self) {
        if self.generation.is_none() {
            return;
        }
        let Some(request) = self.mail.detach_request(self.id) else {
            return;
        };
        if self.barrier.detach(request) {
            self.mail.set_state(State::Detaching);
        }
        let mail = self.mail;
        match self.barrier.release(&mail.gate, &mut self.ledger) {
            Release::Wait => {}
            Release::Drop { errored } => self.drop_generation(errored),
            Release::Retain(reason) => {
                self.barrier.retained(reason, self.gpu.now());
                self.mail.set_state(State::Retained);
            }
        }
    }

    /// The proof was given: no record is missing, and every buffer finished.
    fn drop_generation(&mut self, errored: bool) {
        // Nothing autoreleased here may hold the last reference to the layer.
        G::pool(|| {
            self.gpu.drop_surface();
            // Best effort, and proof of nothing.
            if self.gpu.reported().is_none() {
                self.gpu.poll_once();
            }
        });
        self.is_sound();
        if self.gpu.reported() == Some(Reported::Lost) {
            self.gpu.park_device();
            self.lost = false;
        }
        self.barrier.dropped(errored, self.gpu.now());
        self.generation = None;
        // Last: from here on, the UI thread may release the layer.
        self.mail.set_state(if errored {
            State::DroppedWithError
        } else {
            State::Dropped
        });
    }

    /// The end of the pass: diagnostics and frame times, then the halt level and the closed-out
    /// epoch.
    fn report(&mut self) {
        let diagnostics = self.barrier.diagnostics(&mut self.ledger);
        self.mail.publish(diagnostics);
        // The diagnostics settled the records: every presented frame whose buffers finished is
        // timed.
        while let Some(ns) = self.ledger.frame_gpu_ns() {
            self.times.push_gpu(ns);
        }
        let idle = !std::mem::take(&mut self.presented);
        if let Some(times) = self.times.take_due(idle) {
            self.mail.publish_frame_times(times);
        }
        self.mail
            .report(self.barrier.halt(), self.barrier.closed_out());
    }

    /// Looks again soon while anything is waited for, also when a change waits for a tick; the
    /// UI thread's wake needs no look.
    fn rest(&self, pause: Pause, phase: Phase) -> Pause {
        if !self.barrier.is_waiting(phase) {
            return pause;
        }
        match pause {
            Pause::UntilWoken => Pause::For(LOOK_AGAIN),
            Pause::For(duration) => Pause::For(duration.min(LOOK_AGAIN)),
        }
    }
}

/// `pause`, but no longer than [`LOOK_AGAIN`] if a painter has more waiting.
fn soon_if(backlog: bool, pause: Pause) -> Pause {
    match pause {
        Pause::For(duration) if backlog => Pause::For(duration.min(LOOK_AGAIN)),
        Pause::UntilWoken if backlog => Pause::For(LOOK_AGAIN),
        pause => pause,
    }
}

#[cfg(test)]
#[path = "render_tests.rs"]
mod tests;

#[cfg(test)]
mod pause_tests {
    use super::*;

    #[test]
    fn a_backlog_looks_again_soon_and_nothing_else_changes_the_pause() {
        let long = Pause::For(LOOK_AGAIN * 10);
        let short = Pause::For(LOOK_AGAIN / 2);
        assert_eq!(soon_if(false, Pause::UntilWoken), Pause::UntilWoken);
        assert_eq!(soon_if(false, long), long);
        assert_eq!(soon_if(true, Pause::UntilWoken), Pause::For(LOOK_AGAIN));
        assert_eq!(soon_if(true, long), Pause::For(LOOK_AGAIN));
        assert_eq!(soon_if(true, short), short);
    }
}
