#import <Foundation/Foundation.h>
#import <os/signpost.h>
#import <mach/mach.h>
#include <atomic>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

static os_log_t bench_log(void) {
    static os_log_t log = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        log = os_log_create("com.wgpu3d.bench.phase0.unity", "PointsOfInterest");
    });
    return log;
}

// Startup clock shared with the Rust apps (rust-ios/Sources/Common/ProcessClock.swift): time since
// the process was spawned, sysctl(KERN_PROC_PID).kp_proc.p_starttime, on the clock that value is in
// (CLOCK_REALTIME). Time.realtimeSinceStartup starts only after the player's native init.
static int64_t w3d_process_start_realtime_ns(void) {
    static int64_t start_ns = 0;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        struct kinfo_proc info;
        size_t size = sizeof(info);
        int mib[4] = {CTL_KERN, KERN_PROC, KERN_PROC_PID, getpid()};
        if (sysctl(mib, 4, &info, &size, NULL, 0) == 0 && size > 0 && info.kp_proc.p_starttime.tv_sec > 0) {
            start_ns = (int64_t)info.kp_proc.p_starttime.tv_sec * 1000000000LL + (int64_t)info.kp_proc.p_starttime.tv_usec * 1000LL;
        }
    });
    return start_ns;
}

static double w3d_ms_since_process_start_at(int64_t realtime_ns) {
    int64_t start = w3d_process_start_realtime_ns();
    if (start <= 0 || realtime_ns < start) {
        return -1.0;
    }
    return (double)(realtime_ns - start) / 1.0e6;
}

// The first present of the loaded scene: BenchRunner issues this event (GL.IssuePluginEvent) at the
// end of the first frame that rendered the scene, so it runs on Unity's render thread after that
// frame's rendering commands and right before its present, the instant the Rust app takes from its
// host (the present call of frame 1). Only the first event counts.
static const int kW3DFirstPresentEvent = 0x57334450; // BenchRunner.FirstPresentEventId
static std::atomic<int64_t> g_first_present_realtime_ns{0};

static void W3DFirstPresentRenderEvent(int eventId) {
    if (eventId != kW3DFirstPresentEvent) {
        return;
    }
    int64_t expected = 0;
    g_first_present_realtime_ns.compare_exchange_strong(expected, (int64_t)clock_gettime_nsec_np(CLOCK_REALTIME));
}

extern "C" {

// Milliseconds since the process started (now), or -1 if the start time is unavailable.
double w3d_unity_ms_since_process_start(void) {
    return w3d_ms_since_process_start_at((int64_t)clock_gettime_nsec_np(CLOCK_REALTIME));
}

// The render event callback for GL.IssuePluginEvent (a UnityRenderingEvent: void (*)(int)).
void *w3d_unity_first_present_event_func(void) {
    return (void *)&W3DFirstPresentRenderEvent;
}

// Milliseconds from process start to the first-present event, or -1 if it has not run yet (or the
// start time is unavailable).
double w3d_unity_first_present_ms(void) {
    int64_t t = g_first_present_realtime_ns.load();
    return t > 0 ? w3d_ms_since_process_start_at(t) : -1.0;
}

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
