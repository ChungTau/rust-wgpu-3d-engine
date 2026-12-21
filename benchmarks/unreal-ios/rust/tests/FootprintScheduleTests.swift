import Foundation

@main
struct FootprintScheduleTests {
    static func main() throws {
        acceptsOnlyBoundedWholeSeconds()
        takesTheFirstTickAndKeepsSkippedSlots()
        excludesTheTerminalTick()
        preservesFirstExcludedTick()
        preservesLateBoundary()
        distinguishesQueryFailures()
        rejectsInvalidByteCounts()
        skipsAReadStartingOutsideTheSlot()
        rejectsAReadEndingOutsideTheSlot()
        rejectsAClockMovingBackwardsOnADuplicate()
        rejectsAClockMovingBackwardsDuringRead()
        rejectsNonfiniteClocks()
        retainsPartialRecordsWithoutABoundary()
        retainsEverySlotWithFractionalFrameCadence()
        try writesTheWireContract()
        print("15 footprint schedule tests passed")
    }

    private static func acceptsOnlyBoundedWholeSeconds() {
        for duration in [-1, 0, 0.5, 30.5, 601, .infinity, .nan] {
            precondition(FootprintSchedule(duration: duration) == nil)
        }
        precondition(FootprintSchedule(duration: 1)?.samples.count == 1)
        precondition(FootprintSchedule(duration: 600)?.samples.count == 600)
    }

    private static func takesTheFirstTickAndKeepsSkippedSlots() {
        var schedule = FootprintSchedule(duration: 4)!
        sample(&schedule, at: 10)
        schedule.record(tick: 10.999, clock: neverClock, read: neverRead)
        sample(&schedule, at: 13.125)
        precondition(schedule.samples.map(\.trigger) == [0, nil, nil, 3.125])
        precondition(schedule.samples.map(\.reason) == [nil, .missingTick, .missingTick, nil])
    }

    private static func excludesTheTerminalTick() {
        var schedule = FootprintSchedule(duration: 2)!
        sample(&schedule, at: 0)
        sample(&schedule, at: 1)
        schedule.record(tick: 2, clock: neverClock, read: neverRead)
        schedule.finish(at: 2)
        precondition(schedule.observedDuration == 2)
        precondition(schedule.samples.map(\.trigger) == [0, 1])
    }

    private static func preservesFirstExcludedTick() {
        var schedule = FootprintSchedule(duration: 1)!
        sample(&schedule, at: 0)
        schedule.finish(at: 1.05)
        schedule.finish(at: 1.065)
        schedule.record(tick: 1.07, clock: neverClock, read: neverRead)
        precondition(schedule.observedDuration == 1.05)
    }

    private static func preservesLateBoundary() {
        var schedule = FootprintSchedule(duration: 1)!
        sample(&schedule, at: 0)
        schedule.finish(at: 1.050.nextUp)
        precondition(schedule.observedDuration == 1.050.nextUp)
    }

    private static func distinguishesQueryFailures() {
        var schedule = FootprintSchedule(duration: 3)!
        for (index, reason) in [FootprintSchedule.Failure.queryFailed, .shortResult, .unavailable].enumerated() {
            let tick = Double(index)
            sample(&schedule, at: tick, result: .failure(reason))
            schedule.record(tick: tick + 0.25, clock: neverClock, read: neverRead)
            let row = schedule.samples[index]
            precondition(row.reason == reason && row.bytes == nil)
            precondition(row.trigger == tick && row.readStart == tick + 0.125 && row.readEnd == tick + 0.25)
        }
    }

    private static func rejectsInvalidByteCounts() {
        var schedule = FootprintSchedule(duration: 4)!
        let max = FootprintSchedule.maximumBytes
        for (index, bytes) in [0, 1, max, max + 1].enumerated() {
            sample(&schedule, at: Double(index), result: .success(bytes))
        }
        precondition(schedule.samples.map(\.bytes) == [nil, 1, max, nil])
        precondition(schedule.samples.map(\.reason) == [.invalidValue, nil, nil, .invalidValue])
    }

    private static func skipsAReadStartingOutsideTheSlot() {
        var schedule = FootprintSchedule(duration: 2)!
        schedule.record(tick: 0, clock: { 1 }, read: neverRead)
        let missed = schedule.samples[0]
        precondition(missed.reason == .crossedBoundary && missed.trigger == 0)
        precondition(missed.readStart == 1 && missed.readEnd == nil && missed.bytes == nil)
        sample(&schedule, at: 1)
        precondition(schedule.samples[1].reason == nil)
    }

    private static func rejectsAReadEndingOutsideTheSlot() {
        var schedule = FootprintSchedule(duration: 1)!
        let row = sample(&schedule, at: 0, delay: 1)
        precondition(row.reason == .crossedBoundary && row.bytes == nil)
        precondition(row.readStart == 0.125 && row.readEnd == 1)
    }

    private static func rejectsAClockMovingBackwardsOnADuplicate() {
        var schedule = FootprintSchedule(duration: 2)!
        sample(&schedule, at: 0)
        schedule.record(tick: 0.125, clock: neverClock, read: neverRead)
        schedule.record(tick: 1, clock: neverClock, read: neverRead)
        let row = schedule.samples[0]
        precondition(row.reason == .invalidClock && row.bytes == nil)
        precondition(row.trigger == 0 && row.readStart == 0.125 && row.readEnd == 0.25)
    }

    private static func rejectsAClockMovingBackwardsDuringRead() {
        var schedule = FootprintSchedule(duration: 1)!
        let row = sample(&schedule, at: 0, delay: 0.0625)
        precondition(row.reason == .invalidClock && row.bytes == nil)
        precondition(row.readStart == 0.125 && row.readEnd == 0.0625)
    }

    private static func rejectsNonfiniteClocks() {
        var invalidTick = FootprintSchedule(duration: 1)!
        invalidTick.record(tick: .nan, clock: neverClock, read: neverRead)
        precondition(invalidTick.samples[0].reason == .invalidClock && invalidTick.samples[0].trigger == nil)
        var invalidStart = FootprintSchedule(duration: 1)!
        invalidStart.record(tick: 0, clock: { .infinity }, read: neverRead)
        precondition(invalidStart.samples[0].reason == .invalidClock && invalidStart.samples[0].readStart == nil)
        var invalidEnd = FootprintSchedule(duration: 1)!
        let row = sample(&invalidEnd, at: 0, delay: .nan)
        precondition(row.reason == .invalidClock && row.readEnd == nil && row.readStart == 0.125)
    }

    private static func retainsPartialRecordsWithoutABoundary() {
        var schedule = FootprintSchedule(duration: 2)!
        sample(&schedule, at: 0)
        precondition(schedule.observedDuration == nil)
        precondition(schedule.report()["observed_duration_s"] is NSNull)
        precondition(schedule.samples.map(\.reason) == [nil, .missingTick])
    }

    private static func retainsEverySlotWithFractionalFrameCadence() {
        var schedule = FootprintSchedule(duration: 60)!
        var reads = 0
        for frame in 0...1801 {
            let tick = Double(frame) / 30.03
            schedule.record(tick: tick, clock: { tick + 0.000_001 }, read: {
                reads += 1
                return .success(100)
            })
        }
        let terminalTick = 1802 / 30.03
        schedule.record(tick: terminalTick, clock: neverClock, read: neverRead)
        schedule.finish(at: terminalTick)
        precondition(reads == 60)
        for (slot, row) in schedule.samples.enumerated() {
            precondition(row.bytes == 100 && row.reason == nil)
            precondition((0...0.034).contains(row.trigger! - Double(slot)))
        }
        precondition(schedule.observedDuration == terminalTick)
    }

    private static func writesTheWireContract() throws {
        var schedule = FootprintSchedule(duration: 2)!
        sample(&schedule, at: 42)
        schedule.finish(at: 44)
        let data = try JSONSerialization.data(withJSONObject: schedule.report())
        let object = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        let keys = ["schema", "source", "unit", "clock", "schedule", "duration_s", "observed_duration_s", "samples"]
        precondition(Set(object.keys) == Set(keys))
        precondition(object["schema"] as? String == "w3d-unreal-ios/footprint/1")
        precondition(object["source"] as? String == "task_vm_info.phys_footprint")
        precondition(object["unit"] as? String == "bytes" && object["clock"] as? String == "CACurrentMediaTime")
        precondition(object["schedule"] as? String == "first_tick_per_second")
        precondition(object["duration_s"] as? Int == 2 && object["observed_duration_s"] as? Double == 2)
        let rows = object["samples"] as! [[String: Any]]
        precondition(rows.count == 2 && rows[0]["slot"] as? Int == 0 && rows[1]["slot"] as? Int == 1)
        precondition(rows[0]["trigger_elapsed_s"] as? Double == 0 && rows[0]["read_start_s"] as? Double == 0.125)
        precondition(rows[0]["read_end_s"] as? Double == 0.25 && rows[0]["bytes"] as? UInt64 == 100)
        precondition(rows[0]["reason"] is NSNull && rows[1]["reason"] as? String == "missing_tick")
        for key in ["trigger_elapsed_s", "read_start_s", "read_end_s", "bytes"] {
            precondition(rows[1][key] is NSNull)
        }
        let legacy = schedule.legacySamples()
        precondition(legacy.count == 1 && legacy[0]["elapsed_s"] as? Double == 0 && legacy[0]["bytes"] as? UInt64 == 100)
    }

    @discardableResult
    private static func sample(_ schedule: inout FootprintSchedule, at tick: Double, delay: Double = 0.25,
                               result: Result<UInt64, FootprintSchedule.Failure> = .success(100)) -> FootprintSchedule.Sample {
        var timestamps = [tick + 0.125, tick + delay].makeIterator()
        schedule.record(tick: tick, clock: { timestamps.next()! }, read: { result })
        precondition(timestamps.next() == nil)
        return schedule.samples.last(where: { $0.trigger != nil })!
    }

    private static func neverClock() -> Double { preconditionFailure("Unexpected clock read") }
    private static func neverRead() -> Result<UInt64, FootprintSchedule.Failure> {
        preconditionFailure("Unexpected memory read")
    }
}
