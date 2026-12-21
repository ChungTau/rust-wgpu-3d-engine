import Darwin

extension ProcessMemory {
    static func taskVMFootprintBytes() -> Result<UInt64, FootprintSchedule.Failure> {
        #if targetEnvironment(simulator)
        return .failure(.unavailable)
        #else
        var info = task_vm_info_data_t()
        let wordSize = MemoryLayout<integer_t>.size
        let capacity = MemoryLayout<task_vm_info_data_t>.size / wordSize
        var count = mach_msg_type_number_t(capacity)
        let status = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: capacity) { words in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), words, &count)
            }
        }
        guard status == KERN_SUCCESS else { return .failure(.queryFailed) }
        guard let offset = MemoryLayout<task_vm_info_data_t>.offset(of: \.phys_footprint),
              Int(count) * wordSize >= offset + MemoryLayout.size(ofValue: info.phys_footprint) else {
            return .failure(.shortResult)
        }
        let bytes = info.phys_footprint
        guard bytes > 0 else { return .failure(.invalidValue) }
        return .success(bytes)
        #endif
    }
}
