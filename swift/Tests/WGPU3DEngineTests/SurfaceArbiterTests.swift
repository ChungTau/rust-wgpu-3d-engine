import XCTest
@testable import WGPU3DEngine

@MainActor
final class SurfaceArbiterTests: XCTestCase {
    private final class TestEngine {}

    private final class TestView: SurfaceRetirementObserver {
        var retirements: [SurfaceHandle] = []
        var onRetirement: (() -> Void)?

        func surfaceDidRetire(_ surface: SurfaceHandle) {
            retirements.append(surface)
            onRetirement?()
        }
    }

    @MainActor
    private final class FakeHost {
        var status = HostStatus.unavailable
        var result = RetireResult.refused
        var error: EngineError?
        var destroys: [SurfaceHandle] = []
        var events: [SurfaceEvent.Kind] = []
        var onEvent: (() -> Void)?

        func makeArbiter() -> SurfaceArbiter {
            SurfaceArbiter(
                destroy: { surface in
                    self.destroys.append(surface)
                    if let error = self.error { throw error }
                    return self.result
                },
                status: { self.status },
                report: { kind, _ in
                    self.events.append(kind)
                    self.onEvent?()
                }
            )
        }
    }

    private let surface = SurfaceHandle(rawValue: 1)!

    func testFailedWaitsForDropProofThenReleasesOnce() async {
        let host = FakeHost()
        let arbiter = host.makeArbiter()
        var engine: TestEngine? = TestEngine()
        var view: TestView? = TestView()
        let currentView = { [weak view] in view }
        let currentEngine = { [weak engine] in engine }
        let surface = self.surface
        arbiter.claim(view!, surface: surface)
        var callbackOrder: [String] = []
        view?.onRetirement = { [weak arbiter] in
            callbackOrder.append("view")
            XCTAssertEqual(arbiter?.isRetiring(surface), false)
            XCTAssertNil(arbiter?.owner)
            arbiter?.step()
        }
        host.onEvent = { [weak arbiter, weak view, weak engine] in
            callbackOrder.append("event")
            XCTAssertEqual(view?.retirements, [surface])
            XCTAssertEqual(arbiter?.isRetiring(surface), false)
            if let engine, let view {
                XCTAssertEqual(arbiter?.retire(surface, engine: engine, keepAlive: view), false)
            }
            arbiter?.step()
        }
        arbiter.retire(surface, engine: engine!, keepAlive: view)
        engine = nil
        view = nil

        host.status.surface = surface
        host.status.halt = .failed
        host.status.state = .detaching
        for _ in 0..<250 {
            arbiter.step()
        }
        XCTAssertNotNil(currentEngine())
        XCTAssertNotNil(currentView())
        XCTAssertTrue(arbiter.isRetiring(surface))
        XCTAssertTrue(host.events.isEmpty)

        host.status.state = .droppedWithError
        arbiter.step()
        XCTAssertTrue(arbiter.isRetiring(surface), "a state snapshot does not release the layer")
        host.result = .retiredWithError
        arbiter.step()
        arbiter.step()

        XCTAssertEqual(host.destroys, Array(repeating: surface, count: 252))
        XCTAssertEqual(host.events, [.retiredWithError])
        XCTAssertEqual(callbackOrder, ["view", "event"])
        XCTAssertFalse(arbiter.isRetiring(surface))
        XCTAssertNil(currentView())
        XCTAssertNil(currentEngine())
    }

    func testBackgroundDefersRetirementUntilForeground() async {
        let host = FakeHost()
        let arbiter = host.makeArbiter()
        var view: TestView? = TestView()
        let currentView = { [weak view] in view }
        arbiter.setAppPhase(.background)
        arbiter.retire(surface, engine: TestEngine(), keepAlive: view)
        view = nil
        host.result = .retired

        arbiter.step()
        XCTAssertTrue(arbiter.isRetiring(surface))
        XCTAssertNotNil(currentView())
        XCTAssertTrue(host.destroys.isEmpty)

        arbiter.setAppPhase(.inactive)
        arbiter.step()
        XCTAssertEqual(host.destroys, [surface])
        XCTAssertEqual(host.events, [.retired])
        XCTAssertNil(currentView())
    }

    func testWaitingViewStaysBlockedUntilDestroyProvesRetirement() async {
        let host = FakeHost()
        let arbiter = host.makeArbiter()
        let owner = TestView()
        let waiting = TestView()
        arbiter.claim(owner, surface: surface)
        XCTAssertFalse(arbiter.isBlocked(owner))
        XCTAssertTrue(arbiter.isBlocked(waiting))
        arbiter.retire(surface, engine: TestEngine(), keepAlive: owner)
        arbiter.step()
        XCTAssertTrue(arbiter.isBlocked(waiting))
        host.result = .retired
        arbiter.step()
        XCTAssertFalse(arbiter.isBlocked(waiting))
    }

    func testUnavailableOrMismatchedStatusCannotReleaseTheView() async {
        let host = FakeHost()
        let arbiter = host.makeArbiter()
        var view: TestView? = TestView()
        let currentView = { [weak view] in view }
        arbiter.retire(surface, engine: TestEngine(), keepAlive: view)
        view = nil

        host.error = EngineError(.internal, "unavailable")
        arbiter.step()
        host.status.surface = SurfaceHandle(rawValue: 2)
        host.status.state = .retained
        host.status.halt = .poisoned
        arbiter.step()
        XCTAssertNotNil(currentView())
        XCTAssertTrue(arbiter.isRetiring(surface))
        XCTAssertTrue(host.events.isEmpty)

        host.error = EngineError(.invalidHandle, "the issued generation was released")
        arbiter.step()
        arbiter.step()
        XCTAssertFalse(arbiter.isRetiring(surface))
        XCTAssertEqual(host.events, [.retiredByHost])
        XCTAssertNil(currentView())
    }

    func testMissingRecordsKeepTheViewOnlyWhenTheGenerationIsRetained() async {
        let host = FakeHost()
        let arbiter = host.makeArbiter()
        var engine: TestEngine? = TestEngine()
        var view: TestView? = TestView()
        let currentView = { [weak view] in view }
        let currentEngine = { [weak engine] in engine }
        arbiter.retire(surface, engine: engine!, keepAlive: view)
        view = nil
        engine = nil

        host.status.surface = surface
        host.status.halt = .retained
        host.status.state = .detaching
        arbiter.step()
        XCTAssertTrue(arbiter.isRetiring(surface))
        XCTAssertTrue(host.events.isEmpty)

        host.status.state = .retained
        for _ in 0..<3 { arbiter.step() }
        XCTAssertFalse(arbiter.isRetiring(surface))
        XCTAssertEqual(host.destroys, [surface, surface])
        XCTAssertEqual(host.events, [.keptForProcess])
        XCTAssertEqual(currentView()?.retirements, [surface])
        XCTAssertNotNil(currentEngine())
    }

    func testPoisonedGenerationKeepsTheViewAndEngineOnce() async {
        let host = FakeHost()
        let arbiter = host.makeArbiter()
        var engine: TestEngine? = TestEngine()
        var view: TestView? = TestView()
        let currentView = { [weak view] in view }
        let currentEngine = { [weak engine] in engine }
        arbiter.retire(surface, engine: engine!, keepAlive: view)
        view = nil
        engine = nil

        host.status.surface = surface
        host.status.halt = .poisoned
        host.status.state = .detaching
        for _ in 0..<3 { arbiter.step() }
        XCTAssertFalse(arbiter.isRetiring(surface))
        XCTAssertEqual(host.destroys, [surface])
        XCTAssertEqual(host.events, [.keptForProcess])
        XCTAssertEqual(currentView()?.retirements, [surface])
        XCTAssertNotNil(currentEngine())
    }

    func testDropPublishedAfterARefusalCanRetireEvenIfTheHostPoisons() async {
        let host = FakeHost()
        let arbiter = host.makeArbiter()
        var view: TestView? = TestView()
        let currentView = { [weak view] in view }
        arbiter.retire(surface, engine: TestEngine(), keepAlive: view)
        view = nil

        host.status.surface = surface
        host.status.halt = .poisoned
        host.status.state = .dropped
        arbiter.step()
        XCTAssertTrue(arbiter.isRetiring(surface))
        XCTAssertNotNil(currentView())

        host.result = .retired
        arbiter.step()
        XCTAssertEqual(host.events, [.retired])
        XCTAssertNil(currentView())
    }
}
