@main
struct ReplayWindowTests {
    static func expect(_ condition: @autoclosure () throws -> Bool) throws {
        let result = try condition()
        precondition(result)
    }

    static func expectFailure(_ expected: ReplayWindow.Failure, _ action: () throws -> Void) throws {
        do {
            try action()
            preconditionFailure("Expected \(expected)")
        } catch let actual as ReplayWindow.Failure {
            precondition(actual == expected, "Unexpected failure \(actual)")
        }
    }

    static func make() -> ReplayWindow { ReplayWindow(armedAt: 100, warmup: 10, duration: 30) }

    static func main() throws {
        try phaseUsesFirstActualCallback()
        try exactBoundaryExcludesTerminalCallback()
        try lateCallbackFailsRatherThanWrapping()
        try watchdogHandlesEachMissingCallback()
        try interruptionPreventsFurtherCallbacks()
        try invalidClockFails()
        print("6 replay-window tests passed")
    }

    static func phaseUsesFirstActualCallback() throws {
        var window = make()
        try expect(window.tick(at: 102) == .warmup(elapsed: 0, first: true))
        try expect(window.tick(at: 111) == .warmup(elapsed: 9, first: false))
        try expect(window.tick(at: 113) == .measure(elapsed: 0, first: true))
        try expect(window.tick(at: 142.5) == .measure(elapsed: 29.5, first: false))
        try expect(window.tick(at: 143.03125) == .finish(.init(observedDuration: 30.03125,
                                                              lastIncludedElapsed: 29.5, callbacks: 2)))
    }

    static func exactBoundaryExcludesTerminalCallback() throws {
        var window = make()
        _ = try window.tick(at: 100)
        _ = try window.tick(at: 110)
        try expect(window.tick(at: 140) == .finish(.init(observedDuration: 30,
                                                       lastIncludedElapsed: 0, callbacks: 1)))
        try expectFailure(.alreadyFinished) { _ = try window.tick(at: 141) }
    }

    static func lateCallbackFailsRatherThanWrapping() throws {
        var window = make()
        _ = try window.tick(at: 100)
        _ = try window.tick(at: 110)
        _ = try window.tick(at: 139.75)
        try expectFailure(.lateBoundary(observed: 30.40625, requested: 30, allowance: 0.050)) {
            _ = try window.tick(at: 140.40625)
        }
    }

    static func watchdogHandlesEachMissingCallback() throws {
        var window = make()
        try window.checkWatchdog(at: 107)
        try expectFailure(.firstCallbackMissing) { try window.checkWatchdog(at: 108) }
        _ = try window.tick(at: 101)
        try expectFailure(.warmupBoundaryMissing) { try window.checkWatchdog(at: 119) }
        _ = try window.tick(at: 111)
        try expectFailure(.measurementBoundaryMissing) { try window.checkWatchdog(at: 142) }
    }

    static func interruptionPreventsFurtherCallbacks() throws {
        var window = make()
        _ = try window.tick(at: 100)
        window.interrupt()
        try window.checkWatchdog(at: 200)
        try expectFailure(.interrupted) { _ = try window.tick(at: 200) }
    }

    static func invalidClockFails() throws {
        var window = make()
        try expectFailure(.invalidClock) { _ = try window.tick(at: .nan) }
        _ = try window.tick(at: 101)
        try expectFailure(.invalidClock) { _ = try window.tick(at: 100) }
    }
}
