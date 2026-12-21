import Foundation

struct FootprintSchedule {
    enum Failure: String, Error {
        case missingTick = "missing_tick"
        case queryFailed = "query_failed"
        case shortResult = "short_result"
        case invalidValue = "invalid_value"
        case crossedBoundary = "crossed_boundary"
        case invalidClock = "invalid_clock"
        case unavailable
    }

    struct Sample {
        var trigger: Double?
        var readStart: Double?
        var readEnd: Double?
        var bytes: UInt64?
        var reason: Failure? = .missingTick
    }

    static let maximumBytes: UInt64 = 32 * 1024 * 1024 * 1024
    let duration: Int
    private(set) var samples: [Sample]
    private(set) var observedDuration: Double?
    private var anchor: Double?
    private var lastTimestamp: Double?
    private var lastSlot: Int?
    private var invalidClock = false

    init?(duration: Double) {
        guard duration.isFinite, (1...600).contains(duration),
              let wholeSeconds = Int(exactly: duration) else { return nil }
        self.duration = wholeSeconds
        samples = Array(repeating: Sample(), count: wholeSeconds)
    }

    mutating func record(tick: Double, clock: () -> Double, read: () -> Result<UInt64, Failure>) {
        guard !invalidClock, observedDuration == nil, observe(tick) else { return }
        if anchor == nil { anchor = tick }
        guard let anchor else { return }
        let elapsed = tick - anchor
        guard elapsed.isFinite else {
            invalidateClock()
            return
        }
        guard elapsed < Double(duration) else { return }
        let slot = Int(elapsed)
        guard lastSlot.map({ slot > $0 }) ?? true else { return }

        lastSlot = slot
        samples[slot].trigger = elapsed
        let start = clock()
        samples[slot].readStart = Self.finite(start - anchor)
        guard observe(start), let readStart = samples[slot].readStart, readStart >= elapsed else {
            invalidateClock()
            return
        }
        let upper = Double(slot + 1)
        guard readStart < upper else {
            samples[slot].reason = .crossedBoundary
            return
        }

        let result = read()
        let end = clock()
        samples[slot].readEnd = Self.finite(end - anchor)
        guard observe(end), let readEnd = samples[slot].readEnd, readEnd >= readStart else {
            invalidateClock()
            return
        }
        guard readEnd < upper else {
            samples[slot].reason = .crossedBoundary
            return
        }
        switch result {
        case .success(let bytes) where (1...Self.maximumBytes).contains(bytes):
            samples[slot].bytes = bytes
            samples[slot].reason = nil
        case .success:
            samples[slot].reason = .invalidValue
        case .failure(let reason):
            samples[slot].reason = reason
        }
    }

    mutating func finish(at tick: Double) {
        guard let anchor, observedDuration == nil else { return }
        observedDuration = Self.finite(tick - anchor)
        if !observe(tick) || observedDuration == nil {
            invalidateClock()
        }
    }

    mutating func invalidateClock() {
        invalidClock = true
        let slot = lastSlot ?? 0
        samples[slot].reason = .invalidClock
        samples[slot].bytes = nil
    }

    private mutating func observe(_ timestamp: Double) -> Bool {
        guard timestamp.isFinite, lastTimestamp.map({ timestamp >= $0 }) ?? true else {
            invalidateClock()
            return false
        }
        lastTimestamp = timestamp
        return true
    }

    private static func finite(_ value: Double) -> Double? {
        value.isFinite ? value : nil
    }

    func report() -> [String: Any] {
        [
            "schema": "w3d-unreal-ios/footprint/1",
            "source": "task_vm_info.phys_footprint",
            "unit": "bytes",
            "clock": "CACurrentMediaTime",
            "schedule": "first_tick_per_second",
            "duration_s": duration,
            "observed_duration_s": observedDuration as Any? ?? NSNull(),
            "samples": samples.enumerated().map { slot, sample -> [String: Any] in
                [
                    "slot": slot,
                    "trigger_elapsed_s": sample.trigger as Any? ?? NSNull(),
                    "read_start_s": sample.readStart as Any? ?? NSNull(),
                    "read_end_s": sample.readEnd as Any? ?? NSNull(),
                    "bytes": sample.bytes as Any? ?? NSNull(),
                    "reason": sample.reason?.rawValue as Any? ?? NSNull(),
                ]
            },
        ]
    }

    func legacySamples() -> [[String: Any]] {
        samples.compactMap { sample in
            guard let elapsed = sample.trigger, let bytes = sample.bytes else { return nil }
            return ["elapsed_s": elapsed, "bytes": bytes]
        }
    }
}
