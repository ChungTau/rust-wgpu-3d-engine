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
}
#endif
