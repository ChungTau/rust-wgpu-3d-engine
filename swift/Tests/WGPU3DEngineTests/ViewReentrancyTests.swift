#if canImport(UIKit)
import QuartzCore
import UIKit
import XCTest
@testable import WGPU3DEngine

/// Callbacks that run inside an `EngineUIView` tick and change the view: they must not leave a
/// surface claimed by a torn view, nor lose a request for more ticks. UIKit only (run by
/// `xcodebuild test` on a simulator or a device).
@MainActor
final class ViewReentrancyTests: XCTestCase {
    private var window: UIWindow?

    override func setUp() async throws {
        EngineHost.setAppPhase(.active)
        let window = UIWindow(frame: CGRect(x: 0, y: 0, width: 200, height: 200))
        window.makeKeyAndVisible()
        self.window = window
    }

    override func tearDown() async throws {
        EngineHost.onSurfaceEvent = nil
        window?.isHidden = true
        window = nil
        // Let every surface of these tests retire before the next test.
        pump(timeout: 10) { SurfaceArbiter.shared.retiringCount == 0 }
    }

    private func show(_ engine: Engine) -> EngineUIView {
        let view = EngineUIView(engine: engine, cameraControls: false)
        view.frame = CGRect(x: 0, y: 0, width: 200, height: 200)
        window?.addSubview(view)
        return view
    }

    /// Shows a view of a new engine and waits until it holds a surface.
    private func showRunning() throws -> (EngineUIView, SurfaceHandle) {
        EngineHost.renderMode = .continuous
        let engine = try Engine()
        let view = show(engine)
        XCTAssertTrue(pump(timeout: 15) { view.state.surface != nil }, "no surface: \(view.state)")
        let surface = try XCTUnwrap(view.state.surface)
        return (view, surface)
    }

    // A `.detached` callback runs after the view has given up its surface: tearing the view down
    // again inside it detaches nothing more and enqueues no second retirement (review M1).
    func testTearDownInsideDetachedEventDetachesOnce() throws {
        let (view, _) = try showRunning()
        var detached = 0
        EngineHost.onSurfaceEvent = { event in
            if case .detached = event.kind {
                detached += 1
                if detached == 1 { view.tearDown() }
            }
        }
        view.tearDown()
        XCTAssertEqual(detached, 1, "detached events")
        XCTAssertEqual(SurfaceArbiter.shared.retiringCount, 1, "retirements")
        EngineHost.onSurfaceEvent = nil
        view.removeFromSuperview()
    }

    /// Counts the surface events of `surface` until the test ends.
    private final class Events {
        var kinds: [SurfaceEvent.Kind] = []
        func count(_ kind: SurfaceEvent.Kind) -> Int { kinds.filter { $0 == kind }.count }
        var retirements: Int { count(.retired) + count(.retiredWithError) + count(.retiredByHost) }
    }

    /// Waits until no surface is retiring, then checks that `surface` was detached and retired
    /// exactly once and that nothing owns a surface.
    private func assertRetiredOnce(_ events: Events, _ surface: SurfaceHandle,
                                   file: StaticString = #filePath, line: UInt = #line) {
        let done = pump(timeout: 10) { SurfaceArbiter.shared.retiringCount == 0 }
        XCTAssertTrue(done, "the surface never retired", file: file, line: line)
        XCTAssertEqual(events.count(.detached), 1, "detached events of \(surface): \(events.kinds)",
                       file: file, line: line)
        XCTAssertEqual(events.retirements, 1, "retirements of \(surface): \(events.kinds)",
                       file: file, line: line)
        XCTAssertFalse(SurfaceArbiter.shared.isRetiring(surface), file: file, line: line)
        XCTAssertNil(SurfaceArbiter.shared.owner, "a surface is still owned",
                     file: file, line: line)
    }

    /// Records the events of `surface`, running `onEvent` for each.
    private func record(_ surface: SurfaceHandle,
                        _ onEvent: @escaping (SurfaceEvent.Kind) -> Void = { _ in }) -> Events {
        let events = Events()
        EngineHost.onSurfaceEvent = { event in
            guard event.surface == surface else { return }
            events.kinds.append(event.kind)
            onEvent(event.kind)
        }
        return events
    }

    // A callback that tears the view down on every `.detached` event must not recurse.
    func testUnconditionalTearDownInsideDetachedEventTerminates() throws {
        let (view, surface) = try showRunning()
        let events = record(surface) { kind in
            if kind == .detached { view.tearDown() }
        }
        view.tearDown()
        XCTAssertEqual(events.count(.detached), 1)
        XCTAssertEqual(SurfaceArbiter.shared.retiringCount, 1, "retirements")
        XCTAssertNil(view.state.surface)
        assertRetiredOnce(events, surface)
        view.removeFromSuperview()
    }

    // Removing the view from its window inside the `.detached` event of a tear-down.
    func testRemovingTheViewInsideDetachedEventRetiresOnce() throws {
        let (view, surface) = try showRunning()
        let events = record(surface) { kind in
            if kind == .detached { view.removeFromSuperview() }
        }
        view.tearDown()
        XCTAssertNil(view.superview)
        XCTAssertEqual(events.count(.detached), 1)
        XCTAssertEqual(SurfaceArbiter.shared.retiringCount, 1, "retirements")
        assertRetiredOnce(events, surface)
    }

    // Tearing the view down inside the `.detached` event of its removal from the window.
    func testTearDownInsideDetachedEventOfARemovalRetiresOnce() throws {
        let (view, surface) = try showRunning()
        let events = record(surface) { kind in
            if kind == .detached {
                view.tearDown()
                view.removeFromSuperview()
            }
        }
        view.removeFromSuperview()
        XCTAssertEqual(events.count(.detached), 1)
        XCTAssertEqual(SurfaceArbiter.shared.retiringCount, 1, "retirements")
        assertRetiredOnce(events, surface)
    }

    // Tearing the view down while its surface retires (inside the arbiter's pass) changes
    // nothing: the surface is already given up.
    func testTearDownInsideRetiredEventIsANoOp() throws {
        let (view, surface) = try showRunning()
        var tornInside = false
        let events = record(surface) { kind in
            if kind == .retired || kind == .retiredWithError {
                view.tearDown()
                view.tearDown()
                tornInside = true
            }
        }
        view.removeFromSuperview()
        assertRetiredOnce(events, surface)
        XCTAssertTrue(tornInside, "no retirement event: \(events.kinds)")
        XCTAssertNil(view.state.surface)
        // A torn view does not open another surface when it is shown again.
        window?.addSubview(view)
        pump(timeout: 0.5) { false }
        XCTAssertNil(view.state.surface, "a torn view opened a surface")
        XCTAssertEqual(events.count(.detached), 1)
        view.removeFromSuperview()
    }

    // A custom host detaching a surface twice gets one `.detached` event, and the view that owns
    // the surface retires it once afterwards.
    func testCustomHostDetachTwiceReportsOnce() throws {
        let (view, surface) = try showRunning()
        let events = record(surface)
        EngineHost.detach(surface)
        EngineHost.detach(surface)
        XCTAssertEqual(events.count(.detached), 1)
        view.tearDown()
        XCTAssertEqual(events.count(.detached), 1, "the view reported the detach again")
        XCTAssertEqual(SurfaceArbiter.shared.retiringCount, 1, "retirements")
        assertRetiredOnce(events, surface)
        // A retired surface is stale: detaching it again reports nothing.
        EngineHost.detach(surface)
        XCTAssertEqual(events.count(.detached), 1)
        view.removeFromSuperview()
    }

    func testTearDownInsideOpenedRetiresTheSurface() throws {
        EngineHost.renderMode = .continuous
        let engine = try Engine()
        var opened: SurfaceHandle?
        var retired: [SurfaceHandle] = []
        var first: EngineUIView?
        EngineHost.onSurfaceEvent = { event in
            switch event.kind {
            case .opened where opened == nil:
                opened = event.surface
                // Inside the tick that opened it.
                first?.tearDown()
            case .retired, .retiredWithError:
                retired.append(event.surface)
            default:
                break
            }
        }
        first = show(engine)
        let gone = pump(timeout: 15) {
            opened.map { retired.contains($0) } ?? false
        }
        XCTAssertTrue(gone, "the surface opened for a torn view never retired: \(String(describing: opened))")
        XCTAssertNil(SurfaceArbiter.shared.owner, "a torn view still owns the surface")
        first?.removeFromSuperview()
        first = nil

        // Another view opens a surface of its own afterwards.
        let second = show(engine)
        let drawn = pump(timeout: 15) {
            second.state.surface != nil && second.state.surface != opened
        }
        XCTAssertTrue(drawn, "a second view never opened a surface: \(second.state)")
        second.tearDown()
        second.removeFromSuperview()
    }

    func testRequestFrameInsideStateChangeKeepsTicking() throws {
        EngineHost.renderMode = .onDemand
        defer { EngineHost.renderMode = .continuous }
        let engine = try Engine()
        let view = show(engine)
        defer {
            view.tearDown()
            view.removeFromSuperview()
        }
        var frames = 0
        view.onFrame = { _ in frames += 1 }
        let running = pump(timeout: 15) { view.state.surface != nil }
        XCTAssertTrue(running, "no surface: \(view.state)")
        // Idle: no tick for a while.
        var last = frames
        var stillSince = Date()
        let idle = pump(timeout: 10) {
            if frames != last {
                last = frames
                stillSince = Date()
            }
            return Date().timeIntervalSince(stillSince) > 0.5
        }
        XCTAssertTrue(idle, "on-demand mode never went idle")

        // A state change whose callback asks for a frame, on a tick that wants no more ticks:
        // the request must keep the display link running.
        var changes = 0
        view.onStateChange = { _ in
            changes += 1
            engine.requestFrame()
        }
        let before = frames
        EngineHost.setAppPhase(.inactive)
        pump(timeout: 1) { false }
        XCTAssertGreaterThan(changes, 0, "the app becoming inactive changed no state")
        XCTAssertGreaterThan(frames - before, 1, "the request inside onStateChange was lost")
        view.onStateChange = nil
        EngineHost.setAppPhase(.active)
    }

    // A failing camera gesture reports its error through `state.lastError`, once per gesture
    // (review M11). The view is not in a window, so no tick clears the error.
    func testGestureErrorIsReportedOncePerGesture() throws {
        let engine = try Engine()
        let view = EngineUIView(engine: engine, cameraControls: true)
        var published: [EngineError?] = []
        view.onStateChange = { published.append($0.lastError) }
        let gestures = view.gestures

        gestures.beginGesture()
        gestures.apply { try engine.orbitRotate(yaw: .nan, pitch: 0) }
        let first = try XCTUnwrap(view.state.lastError)
        XCTAssertEqual(first.code, .invalidArgument)
        // A second, different failure in the same gesture is not published.
        gestures.apply { throw EngineError(.invalidHandle, "second failure") }
        XCTAssertEqual(view.state.lastError, first)
        XCTAssertEqual(published.count, 1, "states published: \(published)")

        // The next gesture reports again.
        gestures.beginGesture()
        gestures.apply { throw EngineError(.invalidHandle, "next gesture") }
        XCTAssertEqual(view.state.lastError?.code, .invalidHandle)
        XCTAssertEqual(published.count, 2, "states published: \(published)")
        view.tearDown()
    }

    // A pan before the first tick with a sized view is refused: that transient is not an error
    // of the view (review M11).
    func testRefusedPanBeforeFirstTickIsNotReported() throws {
        let engine = try Engine()
        let view = EngineUIView(engine: engine, cameraControls: true)
        var changes = 0
        view.onStateChange = { _ in changes += 1 }
        let gestures = view.gestures
        gestures.beginGesture()
        assertEngineError(.refused) { try engine.orbitPan(dxPixels: 4, dyPixels: 4) }
        gestures.apply { try engine.orbitPan(dxPixels: 4, dyPixels: 4) }
        XCTAssertNil(view.state.lastError)
        XCTAssertEqual(changes, 0)
        view.tearDown()
    }
}
#endif
