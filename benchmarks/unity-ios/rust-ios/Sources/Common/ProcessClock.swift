import Darwin
import Foundation

/// The startup clock both engines' apps use (the Unity side is `BenchSignpost.mm`): time since the
/// process was spawned, `sysctl(KERN_PROC_PID).kp_proc.p_starttime`, on the clock that value is in
/// (`CLOCK_REALTIME`, microsecond resolution). It covers exec, dyld, static initializers and the
/// app's own launch, which a clock started by the app (Swift static init, Unity's
/// `Time.realtimeSinceStartup`) does not.
enum ProcessClock {
    /// `startup_clock.source` of a first-present startup record: process start to the submission
    /// of the first presented frame of the loaded scene (METHODOLOGY.md section 4). The Unity app
    /// writes the same string when it measured the same interval; `compare --kind startup` refuses
    /// records whose sources differ.
    static let firstPresentSource = "process_start_to_first_present_submit_v1"
    /// `startup_clock.source` of the Rust S00 shell: process start to the first main-queue turn
    /// after the app's initialization (no rendering). Unity's shell measures another end point and
    /// records another source.
    static let shellReadySource = "process_start_to_first_main_queue_turn_v1"
    static let origin = "sysctl(KERN_PROC_PID).kp_proc.p_starttime, CLOCK_REALTIME"

    /// The process's start time in CLOCK_REALTIME nanoseconds, or nil if sysctl fails.
    static let processStartRealtimeNs: UInt64? = {
        var info = kinfo_proc()
        var size = MemoryLayout<kinfo_proc>.stride
        var mib: [Int32] = [CTL_KERN, KERN_PROC, KERN_PROC_PID, getpid()]
        guard sysctl(&mib, u_int(mib.count), &info, &size, nil, 0) == 0, size > 0 else { return nil }
        // `p_starttime` is a C macro for `p_un.__p_starttime`.
        let tv = info.kp_proc.p_un.__p_starttime
        guard tv.tv_sec > 0 else { return nil }
        return UInt64(tv.tv_sec) * 1_000_000_000 + UInt64(tv.tv_usec) * 1_000
    }()

    static func realtimeNowNs() -> UInt64 {
        clock_gettime_nsec_np(CLOCK_REALTIME)
    }

    /// Milliseconds from process start to a CLOCK_REALTIME instant, or nil.
    static func msSinceProcessStart(realtimeNs: UInt64) -> Double? {
        guard let start = processStartRealtimeNs, realtimeNs >= start else { return nil }
        return Double(realtimeNs - start) / 1e6
    }

    /// The CLOCK_REALTIME instant of a time on another monotonic clock (`DispatchTime` uptime or
    /// the engine host clock), by sampling both clocks now: `realtime(now) - (clockNow - t)`.
    static func realtimeNs(of t: UInt64, clockNow: UInt64, realtimeNow: UInt64) -> UInt64 {
        clockNow >= t ? realtimeNow &- (clockNow - t) : realtimeNow &+ (t - clockNow)
    }

    /// Milliseconds from process start to an instant of `DispatchTime.now().uptimeNanoseconds`.
    static func msSinceProcessStart(uptimeNs: UInt64) -> Double? {
        let up = DispatchTime.now().uptimeNanoseconds
        let rt = realtimeNowNs()
        return msSinceProcessStart(realtimeNs: realtimeNs(of: uptimeNs, clockNow: up, realtimeNow: rt))
    }
}
