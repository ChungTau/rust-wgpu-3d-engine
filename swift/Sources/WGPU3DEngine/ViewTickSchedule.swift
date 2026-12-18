import Foundation

/// Chooses the next source of ticks after a view publishes its geometry and host state.
struct ViewTickSchedule {
    enum Next: Equatable {
        case displayLink
        case visibility
        case retry(TimeInterval)
        case stopped
    }

    private(set) var wakes: UInt64 = 0

    mutating func wake() { wakes &+= 1 }

    func next(after result: TickResult, visible: Bool, wakesBefore: UInt64) -> Next {
        if result.halt >= .retained { return .stopped }
        if wakes != wakesBefore { return .displayLink }
        if result.halt == .quarantined || result.state == .surfaceLost
            || result.state == .deviceLost {
            return .retry(0.1)
        }
        guard visible else { return .visibility }
        switch result.refusal {
        case .surfaceRetry:
            return .retry(0.1)
        case .detaching, .notClosedOut:
            return .retry(1.0 / 30.0)
        default:
            return result.wantsTick ? .displayLink : .visibility
        }
    }
}
