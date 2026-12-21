//! The render loop against a simulated wgpu and a simulated observer, with the UI thread's host
//! on the same thread and the time given to every step.
use super::*;
use crate::barrier::{Refusal, SURFACE_BACKOFF_NS, View};
use crate::gate::CloseReason;
use crate::host::tests::{FakeLayer, VIEW, mailbox};
use crate::host::{self, Destroyed, HostConfig, StartupMarks, Ticked, Ui};
use crate::ledger::MissingReason;
use crate::ledger::fake::Fake;
use crate::painter::PainterMail;
use std::cell::{Cell, RefCell, RefMut};
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::mpsc::{Sender, channel};
use std::thread;

const MS: u64 = 1_000_000;

fn at(ms: f64) -> Nanos {
    Nanos(((1_000.0 + ms) * MS as f64).round() as u64)
}

thread_local! {
    /// How many autorelease pools the fake has open on this thread.
    static POOLS: Cell<u32> = const { Cell::new(0) };
}

/// What the test makes of a painter. Shared, so that the test sees it after the move.
#[derive(Debug, Default)]
struct Brush {
    events: Vec<&'static str>,
    /// On demand: wants a frame.
    wants: bool,
    /// Its encode fails.
    fails: bool,
    /// Its upload writes, which needs a buffer of staged writes.
    writes: bool,
    /// What it was told of device errors.
    device_errors: Vec<String>,
    service_drawable: Option<bool>,
}

struct FakePainter(Rc<RefCell<Brush>>);

impl Drop for FakePainter {
    fn drop(&mut self) {
        self.0.borrow_mut().events.push("dropped");
    }
}

/// Something happens just before a call.
type Hook = (&'static str, Box<dyn FnOnce()>);

/// Models a streaming session with max_frames = 1 and one waiting upgrade.
#[derive(Debug, Default)]
struct OneFrameStream {
    in_flight: Option<SectionId>,
    upgrade_ready: bool,
    observed_room: Vec<bool>,
    upgrades_drawn: usize,
}

/// What the test makes of wgpu.
#[derive(Default)]
struct World {
    before: Vec<Hook>,
    statuses: VecDeque<Acquired<()>>,
    reports: Option<(&'static str, Reported)>,
    panics: Option<&'static str>,
    reported: Option<Reported>,
    device: bool,
    surface: bool,
    texture: bool,
    commands: bool,
    /// Staged writes wait for the next submit.
    pending: bool,
    stamp: u64,
    size: (u32, u32),
    /// The pools open at each encode.
    pools_at_encode: Vec<u32>,
    refused_upload: bool,
    absent_submit: bool,
    stream_sweeps: Vec<(Swept, bool, Present)>,
    stream_completions: Vec<SectionId>,
    one_frame_stream: Option<OneFrameStream>,
}

struct FakeGpu {
    ledger: Rc<RefCell<Fake>>,
    world: Rc<RefCell<World>>,
}

impl FakeGpu {
    fn hook(&self, name: &'static str) {
        let hook = {
            let mut world = self.world.borrow_mut();
            let next = world.before.iter().position(|(call, _)| *call == name);
            next.map(|index| world.before.remove(index).1)
        };
        if let Some(hook) = hook {
            hook();
        }
    }

    fn call(&self, name: &'static str) {
        self.hook(name);
        self.ledger.borrow_mut().calls.push(name);
        let mut world = self.world.borrow_mut();
        assert_ne!(world.panics, Some(name), "injected");
        if let Some((_, reported)) = world.reports.filter(|(call, _)| *call == name) {
            world.reported = Some(reported);
        }
    }

    /// wgpu makes `count` buffers and commits every one it has, unless the device reported.
    fn commit(&self, count: usize) {
        if self.world.borrow().reported.is_none() {
            let mut ledger = self.ledger.borrow_mut();
            for _ in 0..count {
                ledger.create();
            }
            ledger.commit_all();
        }
    }

    fn brush(painter: &mut FakePainter) -> RefMut<'_, Brush> {
        painter.0.borrow_mut()
    }
}

impl Gpu for FakeGpu {
    type Painter = FakePainter;

    fn now(&self) -> Nanos {
        self.hook("now");
        self.ledger.borrow().now
    }

    fn pool<R>(body: impl FnOnce() -> R) -> R {
        POOLS.with(|pools| pools.set(pools.get() + 1));
        let result = body();
        POOLS.with(|pools| pools.set(pools.get() - 1));
        result
    }

    fn create_surface(&mut self, _: NonNull<c_void>) -> Result<(), String> {
        self.call("create_surface");
        let mut world = self.world.borrow_mut();
        assert!(!std::mem::replace(&mut world.surface, true));
        Ok(())
    }

    fn has_device(&self) -> bool {
        self.world.borrow().device
    }

    fn open_device(&mut self, _: &Section<'_>) -> Result<(), String> {
        self.call("open_device");
        // Its own staged writes: committed by the first submit.
        self.ledger.borrow_mut().create();
        let mut world = self.world.borrow_mut();
        if world.reported == Some(Reported::Error) {
            return Err("injected".to_owned());
        }
        world.device = true;
        world.pending = true;
        world.stamp += 1;
        Ok(())
    }

    fn reported(&self) -> Option<Reported> {
        self.world.borrow().reported
    }

    fn stamp(&self) -> u64 {
        self.world.borrow().stamp
    }

    fn device_ready(&mut self, painter: &mut FakePainter) {
        self.call("device_ready");
        Self::brush(painter).events.push("device_ready");
    }

    fn device_lost(&mut self, painter: &mut FakePainter) {
        Self::brush(painter).events.push("device_lost");
    }

    fn configure(&mut self, size: (u32, u32)) {
        self.call("configure");
        let mut world = self.world.borrow_mut();
        assert!(!world.texture, "a texture is held");
        world.size = size;
    }

    fn acquire(&mut self) -> Acquired<()> {
        self.call("acquire");
        let mut world = self.world.borrow_mut();
        let status = world.statuses.pop_front();
        let status = status.unwrap_or(Acquired::Success(()));
        status.map(|()| world.texture = true)
    }

    fn wants_frame(&mut self, painter: &mut FakePainter) -> bool {
        Self::brush(painter).wants
    }

    fn encode(&mut self, painter: &mut FakePainter, _: f32, _: Nanos) -> bool {
        self.call("encode");
        let mut brush = Self::brush(painter);
        brush.events.push("encode");
        brush.wants = false;
        if brush.fails {
            return false;
        }
        self.ledger.borrow_mut().create();
        let mut world = self.world.borrow_mut();
        world.commands = true;
        world.pools_at_encode.push(POOLS.with(Cell::get));
        if let Some(stream) = &mut world.one_frame_stream
            && stream.upgrade_ready
            && stream.in_flight.is_none()
        {
            stream.upgrade_ready = false;
            stream.upgrades_drawn += 1;
        }
        true
    }

    fn upload(&mut self, painter: &mut FakePainter, _: &Section<'_>) -> bool {
        self.call("upload");
        let writes = Self::brush(painter).writes;
        let mut world = self.world.borrow_mut();
        if world.refused_upload {
            return false;
        }
        if writes && !std::mem::replace(&mut world.pending, true) {
            self.ledger.borrow_mut().create();
        }
        true
    }

    fn submit_frame(&mut self, _: &Section<'_>) -> bool {
        self.call("submit");
        let mut world = self.world.borrow_mut();
        assert!(std::mem::take(&mut world.commands), "one");
        if world.absent_submit {
            return false;
        }
        world.pending = false;
        drop(world);
        self.commit(0);
        self.reported().is_none()
    }

    fn frame_section_ended(
        &mut self,
        swept: Swept,
        submitted: bool,
        present: Present,
        _: &impl Ledger,
    ) {
        let mut world = self.world.borrow_mut();
        world.stream_sweeps.push((swept, submitted, present));
        if submitted && let Some(stream) = &mut world.one_frame_stream {
            assert!(stream.in_flight.replace(swept.section).is_none());
        }
    }

    fn section_finished(&mut self, id: SectionId, _: Nanos, ledger: &impl Ledger) {
        let mut world = self.world.borrow_mut();
        world.stream_completions.push(id);
        if let Some(stream) = &mut world.one_frame_stream
            && stream.in_flight == Some(id)
            && ledger.missing().is_none()
        {
            stream.in_flight = None;
        }
    }

    fn service(&mut self, painter: &mut FakePainter, drawable: bool) -> PaintService {
        Self::brush(painter).service_drawable = Some(drawable);
        let mut world = self.world.borrow_mut();
        let Some(stream) = &mut world.one_frame_stream else {
            return PaintService::default();
        };
        let has_room = stream.in_flight.is_none();
        stream.observed_room.push(has_room);
        let changed = stream.upgrade_ready && has_room;
        Self::brush(painter).wants |= changed;
        PaintService {
            more: false,
            changed,
        }
    }

    fn present_frame(&mut self, _: &Section<'_>) {
        self.call("present");
        assert!(std::mem::take(&mut self.world.borrow_mut().texture));
        if self.world.borrow().reported.is_none() {
            self.commit(1);
            let mut ledger = self.ledger.borrow_mut();
            if let Some(last) = ledger.buffers.last_mut() {
                last.present = true;
            }
        }
    }

    fn drop_commands(&mut self) {
        if std::mem::take(&mut self.world.borrow_mut().commands) {
            self.call("drop_commands");
        }
    }

    fn drop_texture(&mut self) {
        if std::mem::take(&mut self.world.borrow_mut().texture) {
            self.call("drop_texture");
        }
    }

    fn frame_dropped(&mut self, painter: &mut FakePainter) {
        Self::brush(painter).events.push("frame_dropped");
    }

    fn trim(&mut self, painter: &mut FakePainter) {
        Self::brush(painter).events.push("trim");
    }

    fn drop_surface(&mut self) {
        self.call("drop_surface");
        let mut world = self.world.borrow_mut();
        assert!(!world.texture);
        world.surface = false;
    }

    fn poll_once(&mut self) {
        self.call("poll");
    }

    fn lose(&mut self) {
        self.call("lose");
        self.world.borrow_mut().reported = Some(Reported::Lost);
    }

    fn error_message(&self) -> Option<String> {
        (self.world.borrow().reported == Some(Reported::Error)).then(|| "injected".to_owned())
    }

    fn device_error(&mut self, painter: &mut FakePainter, message: &str) {
        Self::brush(painter).device_errors.push(message.to_owned());
    }

    fn park_device(&mut self) {
        self.call("park_device");
        let mut world = self.world.borrow_mut();
        assert!(!world.surface, "its surface is dropped first");
        (world.device, world.reported) = (false, None);
    }
}

/// The UI thread and the render thread on one thread, with the time given to every step.
struct Rig {
    ui: Ui<FakeLayer>,
    mail: &'static Mailbox,
    owner: Owner<FakeGpu, Rc<RefCell<Fake>>>,
    ledger: Rc<RefCell<Fake>>,
    world: Rc<RefCell<World>>,
    painters: Sender<PainterMail<FakePainter>>,
    brush: Rc<RefCell<Brush>>,
    painter: PainterId,
    layer: FakeLayer,
    size: (u32, u32),
}

impl Rig {
    fn new() -> Self {
        Self::with(HostConfig::default())
    }

    fn with(config: HostConfig) -> Self {
        let mail = mailbox();
        let mut ui = Ui::new(mail);
        assert!(ui.configure(config, at(-200.0)));
        ui.phase(Phase::Active, at(-100.0));
        let ledger = Rc::new(RefCell::new(Fake::default()));
        ledger.borrow_mut().gate = Some(Arc::clone(&mail.gate));
        let world = Rc::new(RefCell::new(World::default()));
        let gpu = FakeGpu {
            ledger: Rc::clone(&ledger),
            world: Rc::clone(&world),
        };
        let (painters, receiver) = channel();
        let brush = Rc::new(RefCell::new(Brush::default()));
        let painter = PainterId(1);
        let fake = FakePainter(Rc::clone(&brush));
        painters.send(PainterMail::Register(painter, fake)).unwrap();
        let barrier = BarrierConfig::default();
        Self {
            ui,
            mail,
            owner: Owner::new(
                mail,
                barrier,
                gpu,
                Rc::clone(&ledger),
                Painters::new(receiver),
            ),
            ledger,
            world,
            painters,
            brush,
            painter,
            layer: FakeLayer::new(),
            size: VIEW.size,
        }
    }

    /// After its first frame, which is finished.
    fn running() -> Self {
        let mut rig = Self::new();
        rig.frame(0.0);
        rig.finish(1.0);
        rig.turn(2.0);
        rig.calls();
        rig.events();
        rig
    }

    fn set(&self, ms: f64) {
        self.ledger.borrow_mut().now = at(ms);
    }

    fn tick(&mut self, ms: f64) -> Ticked {
        let view = View {
            size: self.size,
            ..VIEW
        };
        self.tick_with(ms, view)
    }

    fn tick_with(&mut self, ms: f64, view: View) -> Ticked {
        self.set(ms);
        let layer = self.layer.clone();
        let candidate = Some((layer.pointer(), view));
        let spawn = || Some(thread::current());
        let ticked = self
            .ui
            .tick(candidate, 2.0, self.painter, at(ms), || Some(layer), spawn);
        drop(self.ui.take_retired());
        ticked
    }

    fn turn(&mut self, ms: f64) -> Pause {
        self.set(ms);
        self.owner.turn()
    }

    /// A tick, and the render thread's pass that it wakes.
    fn frame(&mut self, ms: f64) -> Ticked {
        let ticked = self.tick(ms);
        self.turn(ms + 0.1);
        ticked
    }

    fn finish(&self, ms: f64) {
        self.ledger.borrow_mut().finish_all(at(ms));
    }

    fn resign(&mut self, ms: f64) {
        host::close(self.mail, CloseReason::Resign, || at(ms));
        self.ui.wake();
    }

    fn phase(&mut self, phase: Phase, ms: f64) {
        self.ui.phase(phase, at(ms));
    }

    fn detach(&mut self, ms: f64) {
        let handle = self.ui.handle();
        self.ui.detach(handle, at(ms));
    }

    fn destroy(&mut self, handle: u64) -> Destroyed {
        let (destroyed, entry) = self.ui.destroy(handle);
        drop(entry);
        destroyed
    }

    /// Something happens just before the render thread makes this call.
    fn before(&self, call: &'static str, hook: impl FnOnce() + 'static) {
        let hook = (call, Box::new(hook) as Box<dyn FnOnce()>);
        self.world.borrow_mut().before.push(hook);
    }

    fn resign_before(&self, call: &'static str, ms: f64) {
        let mail = self.mail;
        self.before(call, move || {
            host::close(mail, CloseReason::Resign, || at(ms));
        });
    }

    fn report_in(&self, call: &'static str, reported: Reported) {
        self.world.borrow_mut().reports = Some((call, reported));
    }

    /// The calls since the last look.
    fn calls(&self) -> Vec<&'static str> {
        std::mem::take(&mut self.ledger.borrow_mut().calls)
    }

    /// The painter's events since the last look.
    fn events(&self) -> Vec<&'static str> {
        std::mem::take(&mut self.brush.borrow_mut().events)
    }

    fn committed(&self) -> usize {
        let ledger = self.ledger.borrow();
        ledger.buffers.iter().filter(|b| b.committed).count()
    }

    fn uncommitted(&self) -> usize {
        let ledger = self.ledger.borrow();
        let left = |b: &&crate::ledger::fake::FakeBuffer| !b.committed && !b.dropped;
        ledger.buffers.iter().filter(left).count()
    }

    fn ended(&self) -> Option<(SectionKind, Present)> {
        self.ledger.borrow().ended.last().copied()
    }

    fn state(&self) -> State {
        self.mail.state()
    }

    fn halt(&self) -> Halt {
        self.ui.status().halt
    }

    fn presented(&self) -> u64 {
        self.ui.status().presented
    }

    /// Detaches, finishes everything and lets the render thread drop the surface; returns the
    /// destroy's answer.
    fn retire(&mut self, ms: f64) -> Destroyed {
        let handle = self.ui.handle();
        self.detach(ms);
        self.finish(ms + 1.0);
        self.turn(ms + 2.0);
        self.turn(ms + 3.0);
        self.destroy(handle)
    }
}

const FRAME: &[&str] = &[
    "frame_begin",
    "acquire",
    "encode",
    "section_begin",
    "upload",
    "submit",
    "present",
    "section_end",
];

const CREATED: &[&str] = &[
    "create_surface",
    "section_begin",
    "open_device",
    "section_end",
    "device_ready",
    "configure",
];

// The frame path.

#[test]
fn the_first_frame_creates_everything_once_and_only_in_sections() {
    let mut rig = Rig::new();
    let ticked = rig.frame(0.0);
    assert_eq!((ticked.opened, ticked.handle), (1, 1));
    assert_eq!(rig.calls(), [CREATED, FRAME].concat());
    assert_eq!(rig.ledger.borrow().ended[0].0, SectionKind::Open);
    assert_eq!(rig.ended(), Some((SectionKind::Frame, Present::Ok)));
    // The device's staged writes, the frame's commands and the present.
    assert_eq!((rig.committed(), rig.uncommitted()), (3, 0));
    assert_eq!(rig.state(), State::Running);
    assert_eq!(rig.presented(), 1);
    assert_eq!(rig.world.borrow().size, VIEW.size);
    assert_eq!(rig.events(), ["device_ready", "encode"]);
    rig.finish(1.0);
    rig.frame(16.0);
    assert_eq!(rig.calls(), FRAME);
    assert_eq!(rig.committed(), 5);
    assert_eq!(rig.presented(), 2);
    // One tick, one frame.
    rig.finish(17.0);
    rig.turn(20.0);
    rig.turn(21.0);
    assert_eq!(rig.calls(), [""; 0]);
}

#[test]
fn every_pass_and_every_frame_has_its_own_pool() {
    let mut rig = Rig::running();
    rig.frame(16.0);
    assert_eq!(rig.world.borrow().pools_at_encode.last(), Some(&2));
    assert_eq!(POOLS.with(Cell::get), 0);
}

#[test]
fn a_frame_that_admit_refuses_drops_its_commands_then_its_texture() {
    let mut rig = Rig::running();
    rig.resign_before("encode", 15.0);
    rig.frame(16.0);
    let dropped = [
        "frame_begin",
        "acquire",
        "encode",
        "drop_commands",
        "drop_texture",
        "frame_dropped",
        "snapshot",
    ];
    assert_eq!(rig.calls(), dropped);
    assert_eq!(rig.events(), ["encode", "frame_dropped"]);
    assert_eq!(rig.uncommitted(), 0);
    assert_eq!(rig.presented(), 1);
}

#[test]
fn a_close_before_acquiring_acquires_nothing() {
    let mut rig = Rig::running();
    rig.resign_before("acquire", 15.0);
    rig.frame(16.0);
    assert_eq!(
        rig.calls(),
        [
            "frame_begin",
            "acquire",
            "drop_texture",
            "frame_dropped",
            "snapshot"
        ]
    );
    // The painter did not encode, so it is not told.
    assert_eq!(rig.events(), [""; 0]);
}

#[test]
fn a_close_inside_the_section_is_followed_by_the_submit_and_its_present() {
    let mut rig = Rig::running();
    rig.resign_before("submit", 15.0);
    rig.frame(16.0);
    assert_eq!(rig.calls(), [FRAME, &["snapshot"]].concat());
    assert_eq!(rig.ended(), Some((SectionKind::Frame, Present::Ok)));
    assert_eq!(rig.uncommitted(), 0);
    let diagnostics = rig.mail.diagnostics().unwrap();
    assert_eq!(diagnostics.acknowledged, 1);
    // What a close guarantees: the admitted section finishes, after the close in time, and is
    // not counted as a commit after the close; nothing follows it.
    assert_eq!(diagnostics.ledger.commits_after_close, 0);
    let buffers = rig.ledger.borrow().buffers.len();
    rig.frame(32.0);
    rig.finish(40.0);
    rig.turn(41.0);
    assert!(!rig.calls().contains(&"frame_begin"));
    assert_eq!(
        rig.ledger.borrow().buffers.len(),
        buffers,
        "nothing created"
    );
    let diagnostics = rig.mail.diagnostics().unwrap();
    assert_eq!(diagnostics.ledger.commits_after_close, 0);
    let last = diagnostics.last_closed.expect("closed out");
    assert!(
        last.close_to_last_commit_ns().is_some_and(|ns| ns > 0),
        "{last:?}"
    );
}

#[test]
fn a_failing_painter_drops_the_frame_and_is_asked_again() {
    let mut rig = Rig::running();
    rig.brush.borrow_mut().fails = true;
    rig.frame(16.0);
    assert_eq!(
        rig.calls(),
        [
            "frame_begin",
            "acquire",
            "encode",
            "drop_texture",
            "frame_dropped"
        ]
    );
    assert_eq!(rig.events(), ["encode", "frame_dropped"]);
    rig.brush.borrow_mut().fails = false;
    rig.frame(32.0);
    assert_eq!(rig.calls(), FRAME);
}

#[test]
fn a_submit_error_presents_nothing_and_fails() {
    let mut rig = Rig::running();
    rig.report_in("submit", Reported::Error);
    rig.frame(16.0);
    assert_eq!(
        rig.calls(),
        [
            "frame_begin",
            "acquire",
            "encode",
            "section_begin",
            "upload",
            "submit"
        ]
        .into_iter()
        .chain(["drop_texture", "section_end"])
        .collect::<Vec<_>>()
    );
    assert_eq!(rig.ended(), Some((SectionKind::Frame, Present::Error)));
    assert_eq!(rig.halt(), Halt::Failed);
    assert_eq!(rig.presented(), 1);
}

#[test]
fn an_admitted_upload_refusal_ends_the_section_once_without_submitting() {
    let mut rig = Rig::running();
    rig.world.borrow_mut().refused_upload = true;
    rig.frame(16.0);
    assert_eq!(
        rig.calls(),
        [
            "frame_begin",
            "acquire",
            "encode",
            "section_begin",
            "upload",
            "drop_commands",
            "drop_texture",
            "section_end",
        ]
    );
    assert_eq!(
        rig.ended(),
        Some((SectionKind::Frame, Present::NotApplicable))
    );
    assert_eq!(rig.events(), ["encode", "frame_dropped"]);
    assert_eq!(rig.uncommitted(), 0);
    assert_eq!(rig.halt(), Halt::None);
    rig.world.borrow_mut().refused_upload = false;
    rig.frame(32.0);
    assert_eq!(rig.presented(), 2);
}

#[test]
fn native_submit_without_evidence_does_not_present_or_prove_retirement() {
    let mut rig = Rig::running();
    let completed = rig.world.borrow().stream_completions.len();
    rig.world.borrow_mut().absent_submit = true;
    rig.brush.borrow_mut().writes = true;
    rig.frame(16.0);
    let (swept, submitted, present) = *rig.world.borrow().stream_sweeps.last().unwrap();
    assert_eq!(swept.committed, 0);
    assert!(!submitted);
    assert_eq!(present, Present::Error);
    assert!(!rig.calls().contains(&"present"));
    assert_eq!(rig.halt(), Halt::Failed);
    rig.turn(17.0);
    assert_eq!(rig.presented(), 1);
    assert_eq!(rig.world.borrow().stream_completions.len(), completed);
}

#[test]
fn a_section_completion_is_delivered_once_to_the_host_after_removing_the_painter() {
    let mut rig = Rig::running();
    rig.world.borrow_mut().stream_completions.clear();
    rig.frame(16.0);
    rig.frame(32.0);
    let ids: Vec<_> = rig
        .world
        .borrow()
        .stream_sweeps
        .iter()
        .rev()
        .take(2)
        .map(|(swept, _, _)| swept.section)
        .collect();
    let second = rig.ledger.borrow().buffers.len();
    for index in second - 2..second {
        rig.ledger.borrow_mut().complete(index, at(33.0));
    }
    rig.painters
        .send(PainterMail::Unregister(rig.painter))
        .unwrap();
    rig.phase(Phase::Background, 33.0);
    rig.turn(34.0);
    assert!(rig.events().contains(&"dropped"));
    assert!(rig.world.borrow().stream_completions.is_empty());
    rig.phase(Phase::Inactive, 35.0);
    rig.turn(36.0);
    assert_eq!(rig.world.borrow().stream_completions, [ids[0]]);
    rig.finish(37.0);
    rig.turn(38.0);
    rig.turn(39.0);
    assert_eq!(rig.world.borrow().stream_completions, ids);
}

#[test]
fn a_device_error_reaches_every_painter() {
    let mut rig = Rig::running();
    // Another engine's painter, registered but not attached.
    let other = Rc::new(RefCell::new(Brush::default()));
    let painter = FakePainter(Rc::clone(&other));
    rig.painters
        .send(PainterMail::Register(PainterId(2), painter))
        .unwrap();
    rig.report_in("submit", Reported::Error);
    rig.frame(16.0);
    assert_eq!(rig.halt(), Halt::Failed);
    assert_eq!(rig.brush.borrow().device_errors, ["injected"]);
    assert_eq!(
        other.borrow().device_errors,
        ["injected"],
        "not only the attached one"
    );
    // Told once: the host stays failed.
    rig.frame(32.0);
    assert_eq!(rig.brush.borrow().device_errors.len(), 1);
}

#[test]
fn staged_writes_are_committed_by_the_frames_submit() {
    let mut rig = Rig::running();
    rig.brush.borrow_mut().writes = true;
    rig.frame(16.0);
    assert_eq!(rig.calls(), FRAME);
    // Commands, staged writes and present.
    assert_eq!((rig.committed(), rig.uncommitted()), (6, 0));
}

#[test]
fn at_most_two_frames_are_in_flight() {
    let mut rig = Rig::running();
    rig.frame(16.0);
    rig.frame(32.0);
    rig.frame(48.0);
    assert_eq!(rig.presented(), 3);
    assert_eq!(rig.owner.barrier.frames_in_flight(), 2);
    rig.finish(50.0);
    rig.turn(51.0);
    assert_eq!(rig.presented(), 4, "the request waited");
}

/// Counts the `acquire` calls since the last look.
fn acquires(rig: &Rig) -> usize {
    rig.calls().iter().filter(|c| **c == "acquire").count()
}

/// Four missing drawables in a row while open: three fast retries, then the report.
fn four_timeouts(rig: &mut Rig) {
    rig.frame(16.0);
    let backoff = Duration::from_nanos(NoDrawablePolicy::BACKOFF_NS);
    assert!(matches!(rig.turn(17.0), Pause::For(pause) if pause < backoff));
    for ms in [120.0, 230.0, 340.0] {
        rig.frame(ms);
    }
    assert_eq!(acquires(rig), 4);
}

#[test]
fn a_missing_drawable_is_retried_slowly_while_open() {
    let mut rig = Rig::running();
    rig.world
        .borrow_mut()
        .statuses
        .extend([Acquired::Timeout; 6]);
    assert!(!rig.mail.drawable_unavailable());
    four_timeouts(&mut rig);
    assert!(rig.mail.drawable_unavailable(), "published with the report");
    // Reported, and retried once a second for as long as submission stays open.
    let slow = Duration::from_nanos(NoDrawablePolicy::SLOW_BACKOFF_NS);
    assert!(matches!(rig.turn(341.0), Pause::For(pause) if pause <= slow && pause > slow / 2));
    rig.frame(600.0);
    assert_eq!(acquires(&rig), 0, "not sooner");
    rig.frame(1_350.0);
    assert_eq!(acquires(&rig), 1, "the first slow retry");
    rig.frame(1_900.0);
    assert_eq!(acquires(&rig), 0);
    rig.frame(2_360.0);
    assert_eq!(acquires(&rig), 1, "the second slow retry");
    // A drawable at last: presented, and the count starts again.
    let presented = rig.presented();
    assert!(rig.mail.drawable_unavailable());
    rig.frame(3_370.0);
    assert_eq!(rig.calls(), FRAME);
    assert_eq!(rig.presented(), presented + 1);
    assert!(!rig.mail.drawable_unavailable(), "cleared by a drawable");
    rig.finish(3_380.0);
    rig.world.borrow_mut().statuses.push_back(Acquired::Timeout);
    rig.frame(3_400.0);
    assert_eq!(acquires(&rig), 1);
    let backoff = Duration::from_nanos(NoDrawablePolicy::BACKOFF_NS);
    assert!(matches!(rig.turn(3_401.0), Pause::For(pause) if pause < backoff));
}

#[test]
fn a_new_size_retries_at_once() {
    let mut rig = Rig::running();
    rig.world
        .borrow_mut()
        .statuses
        .extend([Acquired::Timeout; 4]);
    four_timeouts(&mut rig);
    assert!(rig.mail.drawable_unavailable());
    rig.size = (500, 400);
    rig.frame(400.0);
    assert_eq!(rig.calls(), [&["configure"], FRAME].concat());
    assert!(!rig.mail.drawable_unavailable(), "cleared by the new size");
}

#[test]
fn a_failure_while_closed_still_waits_for_the_next_epoch() {
    let mut rig = Rig::running();
    rig.world.borrow_mut().statuses.push_back(Acquired::Timeout);
    rig.resign_before("acquire", 15.0);
    rig.frame(16.0);
    assert_eq!(acquires(&rig), 1);
    rig.turn(17.0);
    rig.finish(18.0);
    for ms in [1_100.0, 2_200.0, 3_300.0] {
        rig.frame(ms);
    }
    assert_eq!(acquires(&rig), 0, "nothing more in this epoch");
    // The next epoch tries again, from a fresh count.
    rig.phase(Phase::Inactive, 3_400.0);
    rig.phase(Phase::Active, 3_401.0);
    rig.frame(3_500.0);
    assert_eq!(acquires(&rig), 1);
}

#[test]
fn an_idle_on_demand_scene_makes_no_attempt() {
    let config = HostConfig {
        render_mode: RenderMode::OnDemand,
        ..HostConfig::default()
    };
    let mut rig = Rig::with(config);
    rig.frame(0.0);
    rig.finish(1.0);
    rig.turn(2.0);
    rig.calls();
    rig.world
        .borrow_mut()
        .statuses
        .extend([Acquired::Timeout; 4]);
    rig.ui.request_frame();
    four_timeouts(&mut rig);
    // The request stays: it is drawn by the first slow retry that gets a drawable.
    let presented = rig.presented();
    rig.frame(1_350.0);
    assert_eq!(rig.calls(), FRAME);
    assert_eq!(rig.presented(), presented + 1);
    rig.finish(1_360.0);
    // Then nothing is wanted: no attempt, however long it waits.
    for ms in [2_400.0, 3_500.0, 10_000.0] {
        assert_eq!(rig.turn(ms), Pause::UntilWoken);
        rig.frame(ms + 1.0);
    }
    assert_eq!(acquires(&rig), 0);
}

#[test]
fn a_panic_poisons_and_nothing_follows() {
    let mut rig = Rig::running();
    rig.world.borrow_mut().panics = Some("submit");
    assert_eq!(rig.frame(16.0).state, State::Running);
    assert_eq!(rig.halt(), Halt::Poisoned);
    rig.world.borrow_mut().panics = None;
    rig.calls();
    // Nothing more, not even the acknowledgement of a close.
    rig.resign(20.0);
    assert_eq!(rig.turn(21.0), Pause::UntilWoken);
    rig.finish(22.0);
    rig.turn(23.0);
    assert_eq!(rig.calls(), [""; 0]);
    let ticked = rig.tick(100.0);
    assert_eq!(ticked.refusal, Some(Refusal::Halted));
}

// The lifecycle.

#[test]
fn startup_marks_each_milestone_once_from_configuration() {
    let mut rig = Rig::new();
    assert_eq!(rig.ui.status().startup, StartupMarks::default());
    rig.world.borrow_mut().statuses.push_back(Acquired::Timeout);
    assert_eq!(rig.tick(5.0).opened, 1);
    let mut marks = StartupMarks {
        opened: Some(Nanos::from_millis(205)),
        ..StartupMarks::default()
    };
    assert_eq!(rig.ui.status().startup, marks);
    rig.turn(12.0);
    marks.device = Some(Nanos::from_millis(212));
    assert_eq!(rig.ui.status().startup, marks);
    rig.tick(115.0);
    rig.turn(120.0);
    marks.presented = Some(Nanos::from_millis(320));
    assert_eq!(rig.ui.status().startup, marks);
    assert!(!rig.ui.configure(HostConfig::default(), at(121.0)));
    rig.finish(122.0);
    rig.resign(123.0);
    rig.turn(124.0);
    rig.phase(Phase::Active, 125.0);
    assert_eq!(rig.frame(175.0).opened, 2);
    assert_eq!(rig.presented(), 2);
    assert_eq!(rig.ui.status().startup, marks);
}

#[test]
fn resign_acknowledges_closes_out_and_reopens_only_after_settling() {
    let mut rig = Rig::running();
    rig.frame(16.0);
    rig.resign(17.0);
    rig.phase(Phase::Inactive, 17.0);
    assert_eq!(rig.turn(18.0), Pause::For(LOOK_AGAIN));
    assert_eq!(rig.mail.acknowledged(), 1);
    assert_eq!(rig.mail.closed_out(), 0, "a frame is in flight");
    assert_eq!(rig.tick(19.0).refusal, Some(Refusal::NotClosedOut));
    rig.finish(20.0);
    rig.turn(21.0);
    assert_eq!(rig.mail.closed_out(), 1);
    assert_eq!(rig.tick(22.0).refusal, Some(Refusal::Unsettled));
    rig.phase(Phase::Active, 30.0);
    let ticked = rig.tick(60.0);
    assert_eq!(
        (ticked.refusal, ticked.wants_tick),
        (Some(Refusal::Unsettled), true)
    );
    rig.calls();
    let ticked = rig.frame(80.0);
    assert_eq!((ticked.opened, ticked.handle), (2, 1));
    // The same surface, device and configuration.
    assert_eq!(rig.calls(), FRAME);
}

#[test]
fn nothing_but_the_acknowledgement_runs_in_the_background() {
    let mut rig = Rig::running();
    rig.frame(16.0);
    rig.calls();
    rig.events();
    rig.phase(Phase::Background, 17.0);
    rig.ui.memory_warning();
    rig.turn(18.0);
    assert_eq!(rig.calls(), ["snapshot"]);
    assert_eq!(rig.mail.acknowledged(), 1);
    // Detaching waits for the foreground too.
    rig.detach(19.0);
    rig.finish(20.0);
    for ms in [21.0, 22.0, 23.0] {
        rig.turn(ms);
    }
    assert_eq!(rig.calls(), [""; 0]);
    assert_eq!(rig.state(), State::Running);
    assert_eq!(rig.events(), ["trim"], "a trim touches no GPU");
    rig.phase(Phase::Inactive, 30.0);
    rig.turn(31.0);
    assert_eq!(rig.calls(), ["drop_surface", "poll"]);
    assert_eq!(rig.state(), State::Dropped);
}

#[test]
fn a_resize_waits_for_every_buffer_of_the_generation() {
    let mut rig = Rig::running();
    rig.frame(16.0);
    rig.size = (500, 400);
    rig.frame(32.0);
    assert_eq!(rig.state(), State::ResizePending);
    assert_eq!(rig.calls(), FRAME);
    rig.frame(48.0);
    assert_eq!(rig.calls(), [""; 0]);
    rig.finish(50.0);
    rig.turn(51.0);
    assert_eq!(rig.calls(), [&["configure"], FRAME].concat());
    assert_eq!(rig.state(), State::Running);
    assert_eq!(rig.world.borrow().size, (500, 400));
}

#[test]
fn nothing_is_acquired_for_zero_size_or_a_hidden_view_but_the_epoch_stays_open() {
    let mut rig = Rig::running();
    let hidden = View {
        hidden: true,
        ..VIEW
    };
    rig.tick_with(16.0, hidden);
    rig.turn(16.5);
    rig.size = (0, 0);
    rig.frame(32.0);
    assert_eq!(rig.calls(), [""; 0]);
    assert!(rig.mail.gate.word().is_open());
    assert_eq!(rig.state(), State::Running);
    rig.size = VIEW.size;
    rig.frame(48.0);
    assert_eq!(rig.calls(), FRAME);
}

#[test]
fn cpu_service_distinguishes_drawable_hidden_closed_and_detached_painters() {
    let mut rig = Rig::running();
    let other = Rc::new(RefCell::new(Brush::default()));
    rig.painters
        .send(PainterMail::Register(
            PainterId(2),
            FakePainter(Rc::clone(&other)),
        ))
        .unwrap();

    rig.turn(3.0);
    assert_eq!(rig.brush.borrow().service_drawable, Some(true));
    assert_eq!(other.borrow().service_drawable, Some(false));
    rig.tick_with(
        16.0,
        View {
            hidden: true,
            ..VIEW
        },
    );
    rig.turn(16.5);
    assert_eq!(rig.brush.borrow().service_drawable, Some(false));
    rig.size = (0, 0);
    rig.frame(32.0);
    assert_eq!(rig.brush.borrow().service_drawable, Some(false));
    rig.size = VIEW.size;
    rig.frame(48.0);
    assert_eq!(rig.brush.borrow().service_drawable, Some(true));

    rig.resign(50.0);
    rig.phase(Phase::Background, 51.0);
    rig.turn(52.0);
    assert_eq!(rig.brush.borrow().service_drawable, Some(false));
    rig.detach(53.0);
    rig.turn(54.0);
    assert_eq!(rig.brush.borrow().service_drawable, Some(false));
    assert_eq!(other.borrow().service_drawable, Some(false));
}

#[test]
fn a_view_that_never_shows_opens_nothing() {
    let mut rig = Rig::new();
    let empty = View {
        size: (0, 0),
        ..VIEW
    };
    let ticked = rig.tick_with(0.0, empty);
    assert_eq!((ticked.refusal, ticked.handle), (Some(Refusal::NoView), 0));
    assert!(!ticked.wants_tick);
}

#[test]
fn a_lost_surface_is_attached_again_twice_with_backoff_then_stays_lost() {
    let mut rig = Rig::running();
    let mut ms = 16.0;
    for (loss, backoff) in [(1u64, 1u64), (2, 2)] {
        rig.world.borrow_mut().statuses.push_back(Acquired::Lost);
        rig.frame(ms);
        assert_eq!(rig.state(), State::SurfaceLost, "loss {loss}");
        // The host detaches it; the render thread drops it once its work finished.
        rig.tick(ms + 1.0);
        rig.finish(ms + 2.0);
        rig.turn(ms + 3.0);
        assert_eq!(rig.state(), State::Dropped);
        let ticked = rig.tick(ms + 4.0);
        assert_eq!(
            (ticked.handle, ticked.refusal),
            (0, Some(Refusal::SurfaceRetry))
        );
        assert!(ticked.wants_tick);
        let backoff_ms = (SURFACE_BACKOFF_NS * backoff / MS) as f64;
        ms += 1.0 + backoff_ms;
        rig.calls();
        let ticked = rig.frame(ms);
        assert_eq!(ticked.handle, loss + 1);
        assert_eq!(rig.calls(), [&CREATED[..1], &CREATED[5..], FRAME].concat());
        rig.finish(ms + 1.0);
        ms += 16.0;
    }
    rig.world.borrow_mut().statuses.push_back(Acquired::Lost);
    rig.frame(ms);
    let ticked = rig.tick(ms + 1000.0);
    assert_eq!((ticked.state, ticked.handle), (State::SurfaceLost, 3));
    // A new activation may try again.
    rig.phase(Phase::Inactive, ms + 1001.0);
    rig.phase(Phase::Active, ms + 1002.0);
    rig.tick(ms + 1003.0);
    rig.finish(ms + 1004.0);
    rig.turn(ms + 1005.0);
    assert_eq!(rig.state(), State::Dropped);
}

#[test]
fn a_lost_device_is_parked_and_rebuilt_once_and_a_second_loss_fails() {
    let mut rig = Rig::running();
    let startup = rig.ui.status().startup;
    rig.ui.simulate_device_loss();
    rig.frame(16.0);
    assert_eq!(rig.calls(), ["lose"]);
    assert_eq!(rig.state(), State::DeviceLost);
    assert_eq!(rig.events(), ["device_lost"]);
    rig.tick(17.0);
    rig.turn(18.0);
    assert_eq!(rig.calls(), ["snapshot", "drop_surface", "park_device"]);
    assert_eq!(rig.state(), State::Dropped);
    // The host retires it and attaches the view again at once.
    let ticked = rig.tick(19.0);
    assert_eq!((ticked.opened, ticked.handle), (2, 2));
    // The next generation opens a new device, in a Rebuild section.
    let ticked = rig.frame(60.0);
    assert_eq!(ticked.handle, 2);
    assert_eq!(rig.calls(), [CREATED, FRAME].concat());
    assert_eq!(
        rig.ledger
            .borrow()
            .ended
            .iter()
            .filter(|(k, _)| *k == SectionKind::Rebuild)
            .count(),
        1
    );
    assert_eq!(rig.events(), ["device_ready", "encode"]);
    assert_eq!(rig.halt(), Halt::None);
    assert_eq!(rig.ui.status().startup, startup);
    // A second loss is the end.
    rig.finish(61.0);
    rig.report_in("acquire", Reported::Lost);
    rig.frame(76.0);
    assert_eq!(rig.halt(), Halt::Failed);
    assert_eq!(rig.state(), State::DeviceLost);
    rig.tick(77.0);
    rig.turn(78.0);
    assert_eq!(rig.state(), State::Dropped);
    assert_eq!(rig.tick(200.0).refusal, Some(Refusal::Halted));
}

#[test]
fn a_detach_waits_then_drops_and_destroy_retires() {
    let mut rig = Rig::running();
    rig.frame(16.0);
    rig.calls();
    let handle = rig.ui.handle();
    rig.detach(17.0);
    assert_eq!(rig.destroy(handle), Destroyed::Refused);
    assert_eq!(rig.turn(18.0), Pause::For(LOOK_AGAIN));
    assert_eq!(rig.state(), State::Detaching);
    assert_eq!(rig.calls(), ["snapshot"]);
    rig.finish(20.0);
    rig.turn(21.0);
    assert_eq!(rig.calls(), ["drop_surface", "poll"]);
    assert_eq!(rig.state(), State::Dropped);
    let retains = rig.layer.retains();
    assert_eq!(rig.destroy(handle), Destroyed::Retired);
    assert_eq!(rig.layer.retains(), retains - 1);
    assert_eq!(rig.destroy(handle), Destroyed::Refused, "stale");
    assert!(!rig.ui.status().live);
}

#[test]
fn a_failed_generation_waits_for_proof_and_retires_after_background() {
    let mut rig = Rig::running();
    rig.frame(16.0);
    rig.report_in("acquire", Reported::Error);
    rig.frame(32.0);
    assert_eq!(rig.halt(), Halt::Failed);
    rig.calls();

    let handle = rig.ui.handle();
    let retains = rig.layer.retains();
    rig.detach(33.0);
    rig.turn(34.0);
    assert_eq!(rig.state(), State::Detaching);
    assert_eq!(rig.destroy(handle), Destroyed::Refused);
    assert_eq!(rig.layer.retains(), retains);

    rig.phase(Phase::Background, 35.0);
    rig.ledger.borrow_mut().buffers.last_mut().unwrap().error = true;
    rig.finish(36.0);
    rig.turn(37.0);
    assert_eq!(rig.destroy(handle), Destroyed::Refused);
    assert!(!rig.calls().contains(&"drop_surface"));
    assert_eq!(rig.layer.retains(), retains);

    rig.phase(Phase::Inactive, 38.0);
    rig.turn(39.0);
    assert_eq!(rig.halt(), Halt::Failed);
    assert_eq!(rig.state(), State::DroppedWithError);
    assert_eq!(rig.destroy(handle), Destroyed::RetiredWithError);
    assert_eq!(rig.layer.retains(), retains - 1);
    assert_eq!(rig.destroy(handle), Destroyed::Refused);
}

#[test]
fn an_errored_buffer_retires_with_error() {
    let mut rig = Rig::running();
    rig.frame(16.0);
    let last = rig.ledger.borrow().buffers.len() - 1;
    rig.ledger.borrow_mut().buffers[last].error = true;
    assert_eq!(rig.retire(17.0), Destroyed::RetiredWithError);
}

#[test]
fn a_missing_record_retains_for_ever_and_no_generation_follows() {
    let mut rig = Rig::running();
    rig.frame(16.0);
    rig.ledger.borrow_mut().missing = Some(MissingReason::Unseen);
    let handle = rig.ui.handle();
    assert_eq!(rig.retire(17.0), Destroyed::Refused);
    assert_eq!(rig.state(), State::Retained);
    assert_eq!(rig.halt(), Halt::Retained);
    assert!(!rig.calls().contains(&"drop_surface"));
    for ms in [30.0, 300.0, 3000.0] {
        assert_eq!(rig.destroy(handle), Destroyed::Refused);
        let ticked = rig.frame(ms);
        assert_eq!(
            (ticked.refusal, ticked.handle),
            (Some(Refusal::Halted), handle)
        );
    }
    assert_eq!(rig.layer.retains(), 2, "the host keeps its retain");
}

/// Running, one more frame, then a record goes missing and the app resigns without detaching: the
/// render thread acknowledges the close and every known buffer finishes. Calls and events taken.
fn incomplete_after_a_resign() -> Rig {
    let mut rig = Rig::running();
    rig.frame(16.0);
    rig.ledger.borrow_mut().missing = Some(MissingReason::Unseen);
    rig.resign(17.0);
    rig.phase(Phase::Inactive, 17.0);
    rig.turn(18.0);
    assert_eq!(rig.mail.acknowledged(), 1);
    assert_eq!(rig.halt(), Halt::Retained, "at the incomplete snapshot");
    rig.finish(20.0);
    rig.turn(21.0);
    assert_eq!(rig.mail.closed_out(), 0, "never closed out");
    let diagnostics = rig.mail.diagnostics().expect("published");
    assert_eq!(diagnostics.retained_reason, Some(MissingReason::Unseen));
    assert_eq!(diagnostics.generations_retained, 0, "nothing detached");
    assert_eq!(diagnostics.frames_in_flight, 0, "known work drained");
    rig.phase(Phase::Active, 30.0);
    rig.calls();
    rig.events();
    rig
}

/// The review's reproduction (finding H2) through the host: before the fix the activation opened
/// epoch 2 and admitted a frame.
#[test]
fn a_missing_record_after_a_resign_admits_no_further_frame() {
    let mut rig = incomplete_after_a_resign();
    let handle = rig.ui.handle();
    let retains = rig.layer.retains();
    for ms in [80.0, 200.0, 2_000.0] {
        let ticked = rig.frame(ms);
        assert_eq!(
            (ticked.refusal, ticked.opened, ticked.handle),
            (Some(Refusal::Halted), 0, handle)
        );
    }
    assert_eq!(
        rig.calls(),
        [""; 0],
        "nothing acquired, encoded or committed"
    );
    assert_eq!(rig.events(), [""; 0]);
    assert_eq!(rig.presented(), 2);
    assert_eq!(rig.state(), State::Running, "still attached");
    // Nothing keeps the render thread looking while nothing runs.
    assert_eq!(rig.turn(2_001.0), Pause::UntilWoken);
    // A later detach retains the generation: missing proof never drops the surface.
    assert_eq!(rig.destroy(handle), Destroyed::Refused);
    rig.detach(2_010.0);
    rig.turn(2_011.0);
    rig.turn(2_012.0);
    assert_eq!(rig.state(), State::Retained);
    assert!(!rig.calls().contains(&"drop_surface"));
    assert_eq!(rig.destroy(handle), Destroyed::Refused);
    assert_eq!(rig.layer.retains(), retains, "the host keeps its retain");
    let diagnostics = rig.mail.diagnostics().expect("published");
    assert_eq!(diagnostics.generations_retained, 1);
    assert_eq!(diagnostics.generations_dropped, 0);
    assert_eq!(rig.frame(3_000.0).refusal, Some(Refusal::Halted));
}

#[test]
fn a_resize_under_a_missing_record_configures_nothing() {
    // After a resign and an activation.
    let mut rig = incomplete_after_a_resign();
    let retains = rig.layer.retains();
    rig.size = (500, 400);
    for ms in [80.0, 200.0] {
        assert_eq!(rig.frame(ms).refusal, Some(Refusal::Halted));
    }
    assert_eq!(rig.calls(), [""; 0]);
    assert_eq!(rig.world.borrow().size, VIEW.size, "not configured");
    assert_eq!(rig.layer.retains(), retains);
    // While the epoch stays open: the resize waits, and the pass that finds the record missing
    // halts.
    let mut rig = Rig::running();
    rig.frame(16.0);
    rig.calls();
    rig.ledger.borrow_mut().missing = Some(MissingReason::Forwarded);
    let retains = rig.layer.retains();
    rig.size = (500, 400);
    rig.frame(32.0);
    assert_eq!(rig.halt(), Halt::Retained);
    assert_eq!(rig.state(), State::ResizePending);
    rig.finish(40.0);
    for ms in [48.0, 64.0, 500.0] {
        rig.frame(ms);
    }
    assert_eq!(rig.calls(), [""; 0], "no configure, no frame");
    assert_eq!(rig.world.borrow().size, VIEW.size);
    assert_eq!(rig.layer.retains(), retains);
    let diagnostics = rig.mail.diagnostics().expect("published");
    assert_eq!(diagnostics.retained_reason, Some(MissingReason::Forwarded));
}

#[test]
fn a_record_missing_while_open_stops_frames_at_the_next_admission() {
    let mut rig = Rig::running();
    rig.ledger.borrow_mut().missing = Some(MissingReason::Handler);
    // The frame under way when it is found is dropped at its admission, before any commit.
    rig.frame(16.0);
    assert_eq!(
        rig.calls(),
        [
            "frame_begin",
            "acquire",
            "encode",
            "drop_commands",
            "drop_texture",
            "frame_dropped"
        ]
    );
    assert_eq!(rig.halt(), Halt::Retained);
    for ms in [32.0, 48.0] {
        rig.frame(ms);
    }
    assert_eq!(rig.calls(), [""; 0]);
    assert_eq!(rig.presented(), 1);
}

#[test]
fn the_painter_continues_across_a_detach_and_a_new_attach() {
    let mut rig = Rig::new();
    rig.frame(0.0);
    rig.finish(1.0);
    assert_eq!(rig.events(), ["device_ready", "encode"]);
    assert_eq!(rig.retire(16.0), Destroyed::Retired);
    assert_eq!(
        rig.calls()[CREATED.len() + FRAME.len()..],
        ["snapshot", "drop_surface", "poll"]
    );
    let ticked = rig.frame(100.0);
    assert_eq!(ticked.handle, 2);
    assert_eq!(rig.calls(), [&CREATED[..1], &CREATED[5..], FRAME].concat());
    // Not told again: the same device.
    assert_eq!(rig.events(), ["encode"]);
}

#[test]
fn an_unregistered_painter_is_dropped_on_the_render_thread_and_nothing_is_drawn() {
    let mut rig = Rig::running();
    rig.painters
        .send(PainterMail::Unregister(rig.painter))
        .unwrap();
    rig.frame(16.0);
    assert_eq!(rig.events(), ["dropped"]);
    assert_eq!(rig.calls(), [""; 0]);
}

#[test]
fn on_demand_an_idle_scene_commits_nothing_and_a_request_draws_once() {
    let config = HostConfig {
        render_mode: RenderMode::OnDemand,
        ..HostConfig::default()
    };
    let mut rig = Rig::with(config);
    rig.frame(0.0);
    rig.finish(1.0);
    rig.calls();
    let committed = rig.committed();
    for ms in [16.0, 32.0, 48.0] {
        rig.frame(ms);
    }
    assert_eq!((rig.committed(), rig.presented()), (committed, 1));
    assert_eq!(rig.calls(), [""; 0]);
    rig.ui.request_frame();
    rig.turn(60.0);
    rig.turn(61.0);
    assert_eq!(rig.calls(), FRAME);
    assert_eq!(rig.presented(), 2);
    rig.brush.borrow_mut().wants = true;
    rig.finish(62.0);
    rig.frame(64.0);
    rig.frame(80.0);
    assert_eq!(rig.presented(), 3, "the painter asked once");
}

#[test]
fn a_memory_warning_trims_every_painter_and_draws_one_frame() {
    let config = HostConfig {
        render_mode: RenderMode::OnDemand,
        ..HostConfig::default()
    };
    let mut rig = Rig::with(config);
    rig.frame(0.0);
    rig.finish(1.0);
    rig.events();
    rig.ui.memory_warning();
    rig.turn(10.0);
    assert_eq!(rig.events(), ["trim", "encode"]);
    assert_eq!(rig.presented(), 2);
}

#[test]
fn a_close_during_creation_continues_in_the_next_epoch() {
    let mut rig = Rig::new();
    rig.resign_before("open_device", 0.05);
    rig.frame(0.0);
    assert_eq!(
        rig.calls(),
        [
            "create_surface",
            "section_begin",
            "open_device",
            "section_end",
            "snapshot"
        ]
    );
    rig.phase(Phase::Inactive, 1.0);
    rig.turn(2.0);
    rig.phase(Phase::Active, 3.0);
    rig.frame(100.0);
    assert_eq!(rig.calls(), [&CREATED[4..], FRAME].concat());
}

#[test]
fn a_failed_open_ends_everything() {
    let mut rig = Rig::new();
    rig.report_in("open_device", Reported::Error);
    rig.frame(0.0);
    assert_eq!(
        rig.ui.status().startup,
        StartupMarks {
            opened: Some(Nanos::from_millis(200)),
            ..StartupMarks::default()
        }
    );
    assert_eq!(rig.ended(), Some((SectionKind::Open, Present::Error)));
    assert_eq!(rig.halt(), Halt::Failed);
}

#[test]
fn a_new_epoch_clears_the_report() {
    let mut rig = Rig::running();
    rig.world
        .borrow_mut()
        .statuses
        .extend([Acquired::Timeout; 5]);
    four_timeouts(&mut rig);
    assert!(rig.mail.drawable_unavailable());
    rig.phase(Phase::Inactive, 400.0);
    rig.turn(401.0);
    rig.finish(402.0);
    rig.phase(Phase::Active, 403.0);
    // The new epoch's first attempt times out once more: a fresh count, retried fast and
    // not reported.
    rig.frame(500.0);
    assert_eq!(acquires(&rig), 1);
    assert!(!rig.mail.drawable_unavailable());
    let backoff = Duration::from_nanos(NoDrawablePolicy::BACKOFF_NS);
    assert!(matches!(rig.turn(501.0), Pause::For(pause) if pause <= backoff));
}

/// `ms` milliseconds, as a pause.
fn wait(ms: u64) -> Pause {
    Pause::For(Duration::from_millis(ms))
}

/// A change of the attached painter (it wants a frame) or of another one (it does not), and the
/// render thread's pass that the wake makes.
fn change(rig: &mut Rig, attached: bool, ms: f64) -> Pause {
    if attached {
        rig.brush.borrow_mut().wants = true;
    }
    rig.ui.changed();
    rig.turn(ms)
}

#[test]
fn continuous_changes_between_two_ticks_are_drawn_by_the_next_ticks_one_frame() {
    let mut rig = Rig::running();
    let presented = rig.presented();
    for tick in 1..=10u32 {
        let ms = 16.0 * f64::from(tick);
        rig.frame(ms);
        assert_eq!(
            rig.presented(),
            presented + u64::from(tick),
            "the tick's frame"
        );
        rig.finish(ms + 1.0);
        rig.calls();
        // Changes of the attached painter and of others: applied, and drawn by no frame of their
        // own; each waits for the next tick, expected 50 ms after this one.
        for (step, attached) in [true, false, true, true, false].into_iter().enumerate() {
            let after = 2 + 2 * step as u64;
            let pause = change(&mut rig, attached, ms + after as f64);
            assert_eq!(pause, wait(50 - after));
        }
        assert_eq!(rig.calls(), [""; 0], "no frame between the ticks");
    }
    assert_eq!(rig.presented(), presented + 10, "one frame per tick");
    assert!(!rig.mail.take_change());
}

#[test]
fn continuous_a_change_that_no_tick_draws_is_drawn_after_the_grace() {
    let mut rig = Rig::running();
    rig.frame(16.0);
    rig.finish(17.0);
    let presented = rig.presented();
    rig.calls();
    // The ticks stop: the change waits until 50 ms after the last one.
    assert_eq!(change(&mut rig, true, 20.0), wait(46));
    assert_eq!(rig.turn(40.0), wait(26));
    assert_eq!(rig.presented(), presented);
    rig.turn(66.0);
    assert_eq!(rig.calls(), FRAME, "then drawn by the render thread itself");
    assert_eq!(rig.presented(), presented + 1);
    rig.finish(67.0);
    assert_eq!(rig.turn(68.0), Pause::UntilWoken, "once");
    // Long after the last tick a change is drawn at once.
    change(&mut rig, true, 500.0);
    assert_eq!(rig.presented(), presented + 2);
    rig.finish(501.0);
    // A painter that is not attached changed nothing here: no frame, also past the grace.
    rig.calls();
    assert_eq!(change(&mut rig, false, 600.0), Pause::UntilWoken);
    assert_eq!(rig.turn(700.0), Pause::UntilWoken);
    assert_eq!(rig.calls(), [""; 0]);
    assert_eq!(rig.presented(), presented + 2);
}

#[test]
fn continuous_slow_ticks_draw_every_change_and_the_grace_adds_no_frame() {
    let mut rig = Rig::running();
    let presented = rig.presented();
    // 10 Hz, changes all through: once two intervals say so, the next tick is expected one and
    // a half periods after each, so the changes later than 50 ms after a tick wait for the next
    // one too.
    for tick in 1..=10u32 {
        let ms = 100.0 * f64::from(tick);
        rig.frame(ms);
        assert_eq!(rig.presented(), presented + u64::from(tick));
        rig.finish(ms + 1.0);
        if tick == 1 {
            continue;
        }
        for after in [10u64, 55, 90, 99] {
            let pause = change(&mut rig, true, ms + after as f64);
            assert_eq!(pause, wait(150 - after));
        }
    }
    rig.frame(1_100.0);
    rig.finish(1_101.0);
    assert_eq!(
        rig.presented(),
        presented + 11,
        "one frame per tick, no more"
    );
    // The ticks stop: a change is drawn one and a half periods after the last one, not before.
    assert_eq!(change(&mut rig, true, 1_110.0), wait(140));
    assert_eq!(rig.turn(1_249.0), wait(1));
    assert_eq!(rig.presented(), presented + 11);
    rig.turn(1_250.0);
    assert_eq!(rig.presented(), presented + 12);
}

#[test]
fn continuous_a_change_noted_during_a_frame_is_not_lost() {
    let mut rig = Rig::running();
    rig.frame(16.0);
    rig.finish(17.0);
    let presented = rig.presented();
    // A change arrives while the tick's frame is submitted: that frame did not apply it.
    let (brush, mail) = (Rc::clone(&rig.brush), rig.mail);
    rig.before("submit", move || {
        brush.borrow_mut().wants = true;
        mail.note_change();
    });
    rig.frame(32.0);
    assert_eq!(rig.presented(), presented + 1);
    let pause = rig.turn(32.5);
    assert_eq!(
        pause,
        Pause::For(LOOK_AGAIN),
        "work in flight is looked at soon"
    );
    rig.finish(33.0);
    assert_eq!(rig.turn(34.0), wait(48), "it waits for the next tick");
    rig.turn(82.0);
    assert_eq!(rig.presented(), presented + 2, "and is drawn without one");
}

#[test]
fn on_demand_a_change_is_drawn_at_once_and_waits_for_no_tick() {
    let config = HostConfig {
        render_mode: RenderMode::OnDemand,
        ..HostConfig::default()
    };
    let mut rig = Rig::with(config);
    rig.frame(0.0);
    rig.finish(1.0);
    let presented = rig.presented();
    for tick in 1..=3u32 {
        let ms = 16.0 * f64::from(tick);
        rig.frame(ms);
        assert_eq!(
            rig.presented(),
            presented + 2 * u64::from(tick - 1),
            "a tick draws nothing"
        );
        // Two changes of the attached painter between two ticks: two frames, at once.
        for after in [2.0, 6.0] {
            change(&mut rig, true, ms + after);
            rig.finish(ms + after + 1.0);
        }
        // Another painter's: none.
        assert_eq!(change(&mut rig, false, ms + 10.0), Pause::UntilWoken);
    }
    assert_eq!(rig.presented(), presented + 6);
    assert!(!rig.mail.take_change(), "nothing noted on demand");
}

#[test]
fn continuous_without_ticks_changes_are_drawn_as_on_demand_once_past_the_grace() {
    let mut rig = Rig::running();
    rig.frame(16.0);
    rig.finish(17.0);
    let presented = rig.presented();
    // The ticks stop; the attached painter changes every 5 ms. Up to the grace after the last
    // tick the changes wait; then each is drawn at once, as on demand.
    let mut drawn = Vec::new();
    for step in 0..14u32 {
        let ms = 20.0 + 5.0 * f64::from(step);
        let before = rig.presented();
        change(&mut rig, true, ms);
        if rig.presented() > before {
            drawn.push(ms);
        }
        rig.finish(ms + 1.0);
    }
    assert_eq!(drawn, [70.0, 75.0, 80.0, 85.0]);
    assert_eq!(rig.presented(), presented + 4);
    // A tick ends that: changes wait for the next one again.
    rig.frame(90.0);
    rig.finish(91.0);
    assert_eq!(change(&mut rig, true, 92.0), wait(48));
    assert_eq!(rig.presented(), presented + 5);
}

#[test]
fn continuous_loads_a_ready_upgrade_when_the_last_stream_section_finishes() {
    let mut rig = Rig::running();
    rig.world.borrow_mut().one_frame_stream = Some(OneFrameStream::default());
    rig.frame(16.0);
    let presented = rig.presented();
    assert_eq!(rig.turn(67.0), Pause::For(LOOK_AGAIN));
    assert_eq!(rig.presented(), presented);
    {
        let mut world = rig.world.borrow_mut();
        world.stream_completions.clear();
        let stream = world.one_frame_stream.as_mut().unwrap();
        assert_eq!(stream.observed_room, [true, false]);
        stream.observed_room.clear();
        stream.upgrade_ready = true;
    }

    // No client change, display tick, or other wake after this pass. With service before
    // retirement the final ledger completion would leave nothing to wake the host.
    let previous = rig
        .world
        .borrow()
        .one_frame_stream
        .as_ref()
        .unwrap()
        .in_flight
        .unwrap();
    rig.finish(68.0);
    rig.turn(69.0);
    assert_eq!(
        rig.presented(),
        presented + 1,
        "the upgrade draws in the completion pass"
    );
    {
        let world = rig.world.borrow();
        let stream = world.one_frame_stream.as_ref().unwrap();
        assert_eq!(world.stream_completions, [previous]);
        assert_eq!(stream.observed_room, [true]);
        assert_eq!(stream.upgrades_drawn, 1);
        assert!(!stream.upgrade_ready);
    }

    rig.finish(70.0);
    assert_eq!(rig.turn(71.0), Pause::UntilWoken);
    assert_eq!(rig.turn(500.0), Pause::UntilWoken);
    assert_eq!(rig.presented(), presented + 1);
}

#[test]
fn partial_background_and_missing_completion_keep_the_last_stream_slot() {
    let mut rig = Rig::running();
    rig.world.borrow_mut().one_frame_stream = Some(OneFrameStream::default());
    rig.frame(16.0);
    let presented = rig.presented();
    let previous = {
        let mut world = rig.world.borrow_mut();
        world.stream_completions.clear();
        let stream = world.one_frame_stream.as_mut().unwrap();
        stream.observed_room.clear();
        stream.upgrade_ready = true;
        stream.in_flight.unwrap()
    };

    let first_buffer = rig.ledger.borrow().buffers.len() - 2;
    rig.ledger.borrow_mut().complete(first_buffer, at(67.0));
    assert_eq!(rig.turn(68.0), Pause::For(LOOK_AGAIN));
    assert!(rig.world.borrow().stream_completions.is_empty());

    rig.phase(Phase::Background, 69.0);
    rig.finish(70.0);
    assert_eq!(rig.turn(71.0), Pause::UntilWoken);
    assert!(rig.world.borrow().stream_completions.is_empty());

    rig.ledger.borrow_mut().missing = Some(MissingReason::Unseen);
    rig.phase(Phase::Inactive, 72.0);
    assert_eq!(rig.turn(73.0), Pause::UntilWoken);
    let world = rig.world.borrow();
    let stream = world.one_frame_stream.as_ref().unwrap();
    assert_eq!(world.stream_completions, [previous]);
    assert_eq!(stream.observed_room, [false, false, false]);
    assert_eq!(stream.in_flight, Some(previous));
    assert_eq!(stream.upgrades_drawn, 0);
    assert_eq!(rig.presented(), presented);
}

// Frame times.

impl Rig {
    /// The test's clock moves on by `ms` just before the render thread makes `call`.
    fn takes(&self, call: &'static str, ms: f64) {
        let ledger = Rc::clone(&self.ledger);
        self.before(call, move || {
            let mut ledger = ledger.borrow_mut();
            ledger.now = ledger.now.saturating_add((ms * MS as f64).round() as u64);
        });
    }

    /// A frame whose drawable takes `acquire` ms, its encode `encode` ms and its section
    /// (uploads, submit, present) `section` ms; then everything finishes.
    fn timed_frame(&mut self, ms: f64, acquire: f64, encode: f64, section: f64) {
        self.takes("acquire", acquire);
        self.takes("encode", encode);
        self.takes("submit", section);
        self.frame(ms);
        self.finish(ms + 50.0);
    }

    fn frame_times(&self) -> crate::FrameTimes {
        self.ui.status().frame_times
    }
}

#[test]
fn presented_frames_publish_their_cpu_time_without_the_drawable_wait() {
    let mut rig = Rig::new();
    assert_eq!(rig.frame_times(), crate::FrameTimes::default());
    rig.timed_frame(0.0, 7.0, 2.0, 3.0);
    let first = rig.frame_times();
    assert_eq!((first.cpu_p50_us, first.cpu_p95_us), (5_000, 5_000));
    rig.timed_frame(100.0, 30.0, 1.0, 0.5);
    rig.timed_frame(200.0, 0.0, 6.0, 3.0);
    assert_eq!(rig.presented(), 3);
    let three = rig.frame_times();
    // Of 1.5, 5 and 9 ms.
    assert_eq!((three.cpu_p50_us, three.cpu_p95_us), (5_000, 9_000));
    // No GPU time: the fake driver reported none, and every buffer finished at one moment.
    assert_eq!((three.gpu_p50_us, three.gpu_p95_us), (0, 0));
}

#[test]
fn a_dropped_frame_adds_no_sample() {
    let mut rig = Rig::new();
    rig.timed_frame(0.0, 0.0, 2.0, 2.0);
    rig.turn(60.0);
    let before = rig.frame_times();
    assert_eq!(before.cpu_p50_us, 4_000);
    // Refused at admission, after a long encode.
    let (ledger, mail) = (Rc::clone(&rig.ledger), rig.mail);
    rig.before("encode", move || {
        ledger.borrow_mut().now = at(140.0);
        host::close(mail, CloseReason::Resign, || at(99.0));
    });
    rig.frame(100.0);
    assert!(rig.calls().contains(&"frame_dropped"));
    assert_eq!(rig.presented(), 1);
    rig.turn(110.0);
    assert_eq!(rig.frame_times(), before);
    assert_eq!(rig.owner.times.times(), before);
}

#[test]
fn a_presented_frame_publishes_the_gpu_time_of_its_buffers_once_they_finish() {
    let mut rig = Rig::new();
    rig.timed_frame(0.0, 0.0, 1.0, 1.0);
    rig.turn(60.0);
    let first = rig.ledger.borrow().buffers.len();
    rig.takes("encode", 1.0);
    rig.takes("submit", 1.0);
    rig.tick(100.0);
    rig.turn(100.1);
    {
        let mut ledger = rig.ledger.borrow_mut();
        let frame = &mut ledger.buffers[first..];
        // Its commands and its present: 3 ms and 0.5 ms on the GPU.
        assert_eq!(frame.len(), 2);
        frame[0].gpu = Some((at(101.0), at(104.0)));
        frame[1].gpu = Some((at(104.0), at(104.5)));
    }
    // Not before they finish.
    rig.turn(102.0);
    assert_eq!(rig.frame_times().gpu_p50_us, 0);
    rig.finish(105.0);
    rig.turn(106.0);
    let times = rig.frame_times();
    assert_eq!((times.gpu_p50_us, times.gpu_p95_us), (3_500, 3_500));
    assert_eq!(times.cpu_p50_us, 2_000);
}

impl Rig {
    fn timed_tick(&mut self, ms: f64, period_ns: u64, profile: crate::CadenceProfile) -> Ticked {
        use crate::host::TickInput;
        self.set(ms);
        let layer = self.layer.clone();
        let view = View {
            size: self.size,
            ..VIEW
        };
        self.ui.tick_input(
            TickInput {
                candidate: Some((layer.pointer(), view)),
                scale: 2.0,
                painter: self.painter,
                now: at(ms),
                cadence: Some(crate::CadenceTick {
                    policy: crate::CadencePolicy {
                        profile,
                        ..crate::CadencePolicy::default()
                    },
                    power: crate::CadencePower::default(),
                    timing: crate::DisplayLinkTiming {
                        host_sample: at(ms),
                        timestamp_offset_ns: -500_000,
                        target_offset_ns: period_ns as i64 - 500_000,
                        period_ns,
                    },
                }),
            },
            || Some(layer),
            || Some(thread::current()),
        )
    }
}

#[test]
fn timed_frames_decimate_120_hz_and_preserve_60_and_30_hz() {
    use crate::CadenceProfile::{Balanced60, Quality60, Saver30};

    for (profile, link_hz, expected) in [
        (Quality60, 120, 60),
        (Balanced60, 60, 60),
        (Saver30, 120, 30),
        (Saver30, 30, 30),
    ] {
        let mut rig = Rig::new();
        let period = 1_000_000_000 / link_hz;
        for frame in 0..link_hz {
            let tick_ms = (frame * period) as f64 / MS as f64;
            rig.finish(tick_ms);
            rig.timed_tick(tick_ms, period, profile);
            rig.turn(tick_ms + 0.25);
        }
        rig.finish(1000.0);
        rig.turn(1000.0);
        let counts = rig.ui.cadence_status().counts;
        assert_eq!(counts.timed_ticks, link_hz);
        assert_eq!(counts.cadence_requests, expected, "{profile:?} {link_hz}");
        assert_eq!(counts.rate_limited, link_hz - expected);
        assert_eq!(
            (
                counts.admitted,
                counts.submitted,
                counts.completed,
                counts.present_calls
            ),
            (expected, expected, expected, expected)
        );
        assert!(counts.observed_frame_commits > counts.submitted);
        assert_eq!(counts.actual_presentation, None);
        assert_eq!(rig.presented(), expected);
    }
}

#[test]
fn jitter_and_a_paused_display_link_do_not_start_catch_up_frames() {
    let mut rig = Rig::new();
    let period = 1_000_000_000 / 120;
    let render = |rig: &mut Rig, ms| {
        rig.finish(ms);
        rig.timed_tick(ms, period, crate::CadenceProfile::Quality60);
        rig.turn(ms + 0.3);
    };
    for ms in [0.0, 8.6, 16.2, 24.8, 33.2, 41.9] {
        render(&mut rig, ms);
    }
    assert_eq!(rig.presented(), 3);
    rig.finish(1500.0);
    rig.turn(1500.0);
    assert_eq!(rig.presented(), 3);

    for ms in [1600.0, 1608.7, 1616.3, 1625.0, 1633.1, 1641.8] {
        render(&mut rig, ms);
    }
    let counts = rig.ui.cadence_status().counts;
    assert_eq!((counts.timed_ticks, counts.cadence_requests), (12, 6));
    assert_eq!((counts.rate_limited, counts.submitted), (6, 6));
}

#[test]
fn two_in_flight_keep_the_latest_request_and_balanced_does_not_hold_mandatory_work() {
    use crate::CadenceProfile::{Balanced60, Quality60};
    let period = 16_666_667;
    let mut rig = Rig::new();
    for ms in [0.0, 17.0] {
        rig.timed_tick(ms, period, Quality60);
        rig.turn(ms + 0.25);
    }
    assert_eq!(rig.owner.barrier.frames_in_flight(), 2);
    rig.timed_tick(34.0, period, Quality60);
    rig.turn(34.25);
    rig.turn(35.0);
    assert_eq!(rig.ui.cadence_status().counts.lead_blocked, 1);
    rig.timed_tick(51.0, period, Quality60);
    rig.finish(51.25);
    rig.turn(51.25);
    let counts = rig.ui.cadence_status().counts;
    assert_eq!(
        (
            counts.cadence_requests,
            counts.coalesced,
            counts.submitted,
            counts.completed
        ),
        (4, 1, 3, 2)
    );

    let mut balanced = Rig::new();
    balanced.timed_tick(0.0, period, Balanced60);
    balanced.turn(0.25);
    balanced.timed_tick(17.0, period, Balanced60);
    balanced.turn(17.25);
    assert_eq!(balanced.owner.barrier.frames_in_flight(), 1);
    assert_eq!(balanced.ui.cadence_status().counts.lead_blocked, 1);
    balanced.ui.request_frame();
    balanced.turn(18.0);
    assert_eq!(balanced.owner.barrier.frames_in_flight(), 2);
    assert_eq!(balanced.ui.cadence_status().counts.submitted, 2);
}

#[test]
fn a_newer_tick_during_acquire_discards_the_old_drawable_before_encoding() {
    let mut rig = Rig::running();
    let period = 16_666_667;
    let opener = rig.timed_tick(20.0, period, crate::CadenceProfile::Quality60);
    let epoch = rig.mail.gate.word().epoch();
    let mail = rig.mail;
    rig.before("acquire", move || {
        mail.cadence.publish(epoch, opener.handle, at(40.0), 2)
    });
    rig.turn(20.25);
    let calls = rig.calls();
    assert!(calls.contains(&"acquire"));
    assert!(!calls.contains(&"encode"));
    assert!(!calls.contains(&"submit"));
    assert_eq!(rig.ui.cadence_status().counts.superseded, 1);
    rig.turn(21.0);
    assert!(rig.calls().contains(&"submit"));
}

#[test]
fn expired_timed_draws_never_acquire_but_on_demand_and_dirty_wakes_still_render() {
    let mut rig = Rig::running();
    let period = 16_666_667;
    rig.timed_tick(20.0, period, crate::CadenceProfile::Quality60);
    rig.turn(40.0);
    assert!(!rig.calls().contains(&"acquire"));
    assert_eq!(rig.ui.cadence_status().counts.late, 1);

    rig.timed_tick(42.0, period, crate::CadenceProfile::Quality60);
    let mail = rig.mail;
    rig.before("encode", move || mail.note_change());
    rig.turn(42.25);
    assert!(rig.calls().contains(&"submit"));
    rig.finish(42.5);
    rig.brush.borrow_mut().wants = true;
    rig.turn(50.0);
    assert!(!rig.calls().contains(&"acquire"));
    rig.turn(100.0);
    assert!(rig.calls().contains(&"submit"));

    rig.finish(101.0);
    rig.brush.borrow_mut().wants = false;
    let requested = rig.ui.cadence_status().counts.cadence_requests;
    assert!(
        rig.timed_tick(102.0, period, crate::CadenceProfile::OnDemand)
            .wants_tick
    );
    rig.turn(102.25);
    assert!(!rig.calls().contains(&"acquire"));
    assert_eq!(rig.ui.cadence_status().counts.cadence_requests, requested);
    rig.brush.borrow_mut().wants = true;
    rig.ui.changed();
    rig.turn(103.0);
    assert!(rig.calls().contains(&"submit"));
}

#[test]
fn background_and_device_loss_do_not_apply_an_old_timed_request_to_a_new_epoch() {
    let mut rig = Rig::running();
    let period = 16_666_667;
    let owner = rig.timed_tick(20.0, period, crate::CadenceProfile::Quality60);
    let epoch = rig.mail.gate.word().epoch();
    rig.phase(Phase::Background, 21.0);
    rig.turn(22.0);
    assert!(!rig.calls().contains(&"acquire"));
    assert!(rig.mail.cadence.pending(epoch, owner.handle).is_none());

    rig.phase(Phase::Active, 30.0);
    rig.timed_tick(3000.0, period, crate::CadenceProfile::Quality60);
    assert_ne!(rig.mail.gate.word().epoch(), epoch);
    rig.report_in("encode", Reported::Lost);
    rig.turn(3000.1);
    assert_eq!(rig.state(), State::DeviceLost);
    assert!(!rig.calls().contains(&"submit"));
    rig.timed_tick(3020.0, period, crate::CadenceProfile::Quality60);
    let lost_epoch = rig.mail.gate.word().epoch();
    assert!(rig.mail.cadence.pending(lost_epoch, owner.handle).is_none());
    assert_eq!(rig.ui.cadence_status().counts.submitted, 1);
}

#[test]
fn a_newer_tick_during_encode_discards_the_ordinary_frame_without_losing_a_dirty_wake() {
    let mut rig = Rig::running();
    let period = 16_666_667;
    let opener = rig.timed_tick(20.0, period, crate::CadenceProfile::Quality60);
    let epoch = rig.mail.gate.word().epoch();
    let mail = rig.mail;
    rig.before("encode", move || {
        mail.note_change();
        mail.cadence.publish(epoch, opener.handle, at(40.0), 2);
    });
    rig.turn(20.25);
    assert!(rig.events().contains(&"frame_dropped"));
    let calls = rig.calls();
    assert!(calls.contains(&"encode"));
    assert!(!calls.contains(&"submit"));
    assert_eq!(rig.ui.cadence_status().counts.superseded, 1);
    // The new deadline expires too. The painter change is still pending.
    rig.brush.borrow_mut().wants = true;
    rig.turn(72.0);
    assert!(rig.calls().contains(&"submit"));
    assert_eq!(rig.ui.cadence_status().counts.late, 1);
}

#[test]
fn timed_resize_replaces_the_old_cue_and_does_not_wait_for_the_next_tick() {
    let mut rig = Rig::running();
    let period = 16_666_667;
    let owner = rig.timed_tick(20.0, period, crate::CadenceProfile::Balanced60);
    let epoch = rig.mail.gate.word().epoch();
    let previous = rig.mail.cadence.pending(epoch, owner.handle).unwrap();
    rig.size = (309, 247);
    rig.timed_tick(30.0, period, crate::CadenceProfile::Balanced60);
    let current = rig.mail.cadence.pending(epoch, owner.handle).unwrap();
    assert_ne!(current.sequence, previous.sequence);
    // After the timed request stale-drops, the geometry still forces a frame.
    rig.turn(50.0);
    let calls = rig.calls();
    assert!(calls.contains(&"configure"));
    assert!(calls.contains(&"submit"));
    assert_eq!(rig.world.borrow().size, (309, 247));
}
