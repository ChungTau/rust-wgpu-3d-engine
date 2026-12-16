#import <Foundation/Foundation.h>
#import <os/signpost.h>
#import <mach/mach.h>
#include <stdlib.h>
#include <string.h>

static os_log_t bench_log(void) {
    static os_log_t log = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        log = os_log_create("com.wgpu3d.bench.phase0.unity", "PointsOfInterest");
    });
    return log;
}

extern "C" {

const char *w3d_unity_process_args_joined(void) {
    @autoreleasepool {
        NSArray<NSString *> *args = [[NSProcessInfo processInfo] arguments];
        NSString *joined = [args componentsJoinedByString:@"\n"];
        const char *utf8 = [joined UTF8String];
        return utf8 ? strdup(utf8) : strdup("");
    }
}

const char *w3d_unity_thermal_state(void) {
    @autoreleasepool {
        switch ([[NSProcessInfo processInfo] thermalState]) {
            case NSProcessInfoThermalStateNominal: return strdup("nominal");
            case NSProcessInfoThermalStateFair: return strdup("fair");
            case NSProcessInfoThermalStateSerious: return strdup("serious");
            case NSProcessInfoThermalStateCritical: return strdup("critical");
            default: return strdup("unknown");
        }
    }
}

uint64_t w3d_unity_signpost_begin(const char *name, const char *message) {
    os_log_t log = bench_log();
    os_signpost_id_t sid = os_signpost_id_generate(log);
    if (name && strcmp(name, "bench-window") == 0) {
        os_signpost_interval_begin(log, sid, "bench-window", "%{public}s", message ? message : "");
    } else if (name && strcmp(name, "startup-init") == 0) {
        os_signpost_interval_begin(log, sid, "startup-init", "%{public}s", message ? message : "");
    } else if (name && strcmp(name, "idle-window") == 0) {
        os_signpost_interval_begin(log, sid, "idle-window", "%{public}s", message ? message : "");
    } else {
        os_signpost_interval_begin(log, sid, "bench-phase", "%{public}s", message ? message : "");
    }
    return (uint64_t)sid;
}

void w3d_unity_signpost_end(const char *name, uint64_t sid) {
    os_log_t log = bench_log();
    if (name && strcmp(name, "bench-window") == 0) {
        os_signpost_interval_end(log, (os_signpost_id_t)sid, "bench-window");
    } else if (name && strcmp(name, "startup-init") == 0) {
        os_signpost_interval_end(log, (os_signpost_id_t)sid, "startup-init");
    } else if (name && strcmp(name, "idle-window") == 0) {
        os_signpost_interval_end(log, (os_signpost_id_t)sid, "idle-window");
    } else {
        os_signpost_interval_end(log, (os_signpost_id_t)sid, "bench-phase");
    }
}

// task_vm_info.phys_footprint in MiB (2^20 bytes), the current value: the suite's compared memory
// metric. The Rust apps read the same field (rust-ios/Sources/Common/ProcessMemory.swift).
double w3d_unity_phys_footprint_mb(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
        return (double)info.phys_footprint / (1024.0 * 1024.0);
    }
    return 0.0;
}

}
