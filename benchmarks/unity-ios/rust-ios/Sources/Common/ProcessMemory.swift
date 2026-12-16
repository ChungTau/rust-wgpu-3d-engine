import Darwin

/// Memory of this process, read the same way as the Unity reference app
/// (`unity/Assets/Plugins/iOS/BenchSignpost.mm`, `w3d_unity_phys_footprint_mb`). MiB = 2^20 bytes.
enum ProcessMemory {
    /// `task_vm_info.phys_footprint`, the current value: what Xcode's memory gauge and jetsam
    /// count. The compared memory metric (`phys_footprint_peak_mb` is the maximum of these
    /// samples over a window). `nil` if `task_info` fails.
    static func physFootprintMB() -> Double? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { raw in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), raw, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return nil }
        return Double(info.phys_footprint) / 1_048_576.0
    }

    /// `getrusage().ru_maxrss` (bytes on Darwin): the process's peak resident set size since
    /// launch. Recorded as the secondary `peak_rss_mb`; never compared with Unity's footprint.
    static func peakRSSMB() -> Double? {
        var ru = rusage()
        guard getrusage(RUSAGE_SELF, &ru) == 0 else { return nil }
        return Double(ru.ru_maxrss) / 1_048_576.0
    }
}
