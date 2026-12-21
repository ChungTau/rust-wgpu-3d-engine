/// A replay is driven by actual callback arrivals on one monotonic clock.
struct ReplayWindow {
    struct Summary: Equatable {
        let observedDuration: Double
        let lastIncludedElapsed: Double
        let callbacks: Int
    }

    enum Step: Equatable {
        case warmup(elapsed: Double, first: Bool)
        case measure(elapsed: Double, first: Bool)
        case finish(Summary)
    }

    enum Failure: Error, Equatable {
        case invalidClock
        case firstCallbackMissing
        case warmupBoundaryMissing
        case measurementBoundaryMissing
        case lateBoundary(observed: Double, requested: Double, allowance: Double)
        case alreadyFinished
        case interrupted

        var message: String {
            switch self {
            case .invalidClock: "The replay callback clock was invalid or moved backwards."
            case .firstCallbackMissing: "No display callback started the replay."
            case .warmupBoundaryMissing: "No display callback completed the replay warmup."
            case .measurementBoundaryMissing: "No display callback reached the measured replay deadline."
            case let .lateBoundary(observed, requested, allowance):
                "The measured replay boundary was late: observed \(observed) s, requested \(requested) s, allowance \(allowance) s."
            case .alreadyFinished: "The replay window has already finished."
            case .interrupted: "The replay window was interrupted."
            }
        }
    }

    private enum Phase {
        case waiting
        case warming(start: Double)
        case measuring(start: Double)
        case finished
        case interrupted
    }

    static let maximumEndOvershoot = 0.050
    private static let callbackTimeout = 8.0
    private let warmup: Double
    private let duration: Double
    private var phase = Phase.waiting
    private var lastTick: Double
    private var lastIncludedElapsed = 0.0
    private var callbacks = 0
    private(set) var watchdogDeadline: Double

    init(armedAt: Double, warmup: Double, duration: Double) {
        self.warmup = warmup
        self.duration = duration
        lastTick = armedAt
        watchdogDeadline = armedAt + Self.callbackTimeout
    }

    mutating func tick(at now: Double) throws -> Step {
        guard now.isFinite, now >= lastTick else { throw Failure.invalidClock }
        lastTick = now
        switch phase {
        case .waiting:
            try checkWatchdog(at: now)
            phase = .warming(start: now)
            watchdogDeadline = now + warmup + Self.callbackTimeout
            return .warmup(elapsed: 0, first: true)
        case .warming(let start):
            try checkWatchdog(at: now)
            let elapsed = now - start
            if now < start + warmup {
                return .warmup(elapsed: elapsed, first: false)
            }
            phase = .measuring(start: now)
            // The callback itself applies the stricter end-overshoot check.
            // Leave a little headroom for a watchdog racing the final callback.
            watchdogDeadline = now + duration + Self.maximumEndOvershoot + 0.050
            callbacks = 1
            return .measure(elapsed: 0, first: true)
        case .measuring(let start):
            let elapsed = now - start
            if now >= start + duration {
                phase = .finished
                guard now <= start + duration + Self.maximumEndOvershoot else {
                    throw Failure.lateBoundary(observed: elapsed, requested: duration,
                                               allowance: Self.maximumEndOvershoot)
                }
                return .finish(Summary(observedDuration: elapsed, lastIncludedElapsed: lastIncludedElapsed,
                                       callbacks: callbacks))
            }
            lastIncludedElapsed = elapsed
            callbacks += 1
            return .measure(elapsed: elapsed, first: false)
        case .finished:
            throw Failure.alreadyFinished
        case .interrupted:
            throw Failure.interrupted
        }
    }

    mutating func interrupt() { phase = .interrupted }

    func checkWatchdog(at now: Double) throws {
        guard now.isFinite, now >= lastTick else { throw Failure.invalidClock }
        guard now >= watchdogDeadline else { return }
        switch phase {
        case .waiting: throw Failure.firstCallbackMissing
        case .warming: throw Failure.warmupBoundaryMissing
        case .measuring: throw Failure.measurementBoundaryMissing
        case .finished, .interrupted: return
        }
    }
}
