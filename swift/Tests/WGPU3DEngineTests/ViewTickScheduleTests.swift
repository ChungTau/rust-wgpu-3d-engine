import WGPU3DEngineFFI
import XCTest
@testable import WGPU3DEngine

final class ViewTickScheduleTests: XCTestCase {
    func testHiddenOrZeroSizeStopsAfterGeometryEvenWithPendingWork() {
        let schedule = ViewTickSchedule()
        var tick = TickResult(W3DTick())
        tick.wantsTick = true
        XCTAssertEqual(schedule.next(after: tick, visible: false, wakesBefore: schedule.wakes),
                       .visibility)
        XCTAssertEqual(schedule.next(after: tick, visible: true, wakesBefore: schedule.wakes),
                       .displayLink)
    }

    func testIdlePausesButReentrantWakeKeepsDisplayLink() {
        var schedule = ViewTickSchedule()
        let tick = TickResult(W3DTick())
        let before = schedule.wakes
        XCTAssertEqual(schedule.next(after: tick, visible: true, wakesBefore: before), .visibility)
        schedule.wake()
        XCTAssertEqual(schedule.next(after: tick, visible: true, wakesBefore: before), .displayLink)
        XCTAssertEqual(schedule.next(after: tick, visible: true, wakesBefore: schedule.wakes),
                       .visibility)
    }

    func testTerminalHaltIgnoresPendingAndReentrantWakes() {
        var schedule = ViewTickSchedule()
        var tick = TickResult(W3DTick())
        tick.halt = .failed
        tick.wantsTick = true
        let before = schedule.wakes
        schedule.wake()
        XCTAssertEqual(schedule.next(after: tick, visible: true, wakesBefore: before), .stopped)
    }

    func testRecoveryUsesDeferredRetryAndActiveSettleKeepsDisplayTime() {
        let schedule = ViewTickSchedule()
        var tick = TickResult(W3DTick())
        tick.wantsTick = true
        tick.refusal = .unsettled
        XCTAssertEqual(schedule.next(after: tick, visible: true, wakesBefore: 0), .displayLink)
        XCTAssertEqual(schedule.next(after: tick, visible: false, wakesBefore: 0), .visibility)
        tick.refusal = .notClosedOut
        XCTAssertEqual(schedule.next(after: tick, visible: true, wakesBefore: 0), .retry(1.0 / 30.0))
        tick.halt = .quarantined
        XCTAssertEqual(schedule.next(after: tick, visible: false, wakesBefore: 0), .retry(0.1))
        tick.halt = .none
        tick.refusal = .surfaceRetry
        XCTAssertEqual(schedule.next(after: tick, visible: true, wakesBefore: 0), .retry(0.1))
    }
}
