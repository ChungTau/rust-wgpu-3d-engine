#include "BenchPlatform.h"

#if PLATFORM_IOS
#include <CommonCrypto/CommonDigest.h>
#include "HAL/PlatformFramePacer.h"
#include "HAL/PlatformTime.h"
#include "IOS/IOSAppDelegate.h"
#include "Runtime/Launch/Resources/Version.h"
#import <Foundation/Foundation.h>
#import <os/signpost.h>
#include <mach/mach.h>
#include <mutex>
#include <unistd.h>

namespace
{
os_log_t BenchLog()
{
    static os_log_t Log = os_log_create("org.wgpu3d.mobilebench", "benchmark");
    return Log;
}

BenchFootprint::ThermalState ReadThermalState()
{
    using BenchFootprint::ThermalState;
    switch (NSProcessInfo.processInfo.thermalState)
    {
    case NSProcessInfoThermalStateNominal: return ThermalState::Nominal;
    case NSProcessInfoThermalStateFair: return ThermalState::Fair;
    case NSProcessInfoThermalStateSerious: return ThermalState::Serious;
    case NSProcessInfoThermalStateCritical: return ThermalState::Critical;
    }
    return ThermalState::Unavailable;
}
}

struct FBenchThermalObserver
{
    FBenchThermalObserver(int Duration, double Start) : Window(Duration), Anchor(Start) {}
    ~FBenchThermalObserver() { RemoveObserver(); }

    double Elapsed() const { return FPlatformTime::Seconds() - Anchor; }

    void RemoveObserver()
    {
        if (!Token)
            return;
        [NSNotificationCenter.defaultCenter removeObserver:Token];
#if !__has_feature(objc_arc)
        [Token release];
#endif
        Token = nil;
    }

    // NotificationCenter delivers on the posting thread. Read and close under
    // one lock, then unregister without holding it.
    std::mutex Mutex;
    BenchFootprint::ThermalWindow Window;
    const double Anchor;
    id Token = nil;
};

int32 BenchProcessId()
{
    return getpid();
}

FBenchThermalHandle BenchStartThermalWindow(int Duration, double Anchor)
{
    @autoreleasepool
    {
        FBenchThermalHandle Observer = MakeShared<FBenchThermalObserver, ESPMode::ThreadSafe>(Duration, Anchor);
        const TWeakPtr<FBenchThermalObserver, ESPMode::ThreadSafe> Weak = Observer;
        NSProcessInfo* Process = NSProcessInfo.processInfo;
        // Foundation requires a thermalState read before registering.
        (void)ReadThermalState();
        Observer->Token = [NSNotificationCenter.defaultCenter
            addObserverForName:NSProcessInfoThermalStateDidChangeNotification object:Process queue:nil
            usingBlock:^(NSNotification*)
            {
                const auto Pinned = Weak.Pin();
                if (Pinned)
                {
                    std::lock_guard<std::mutex> Guard(Pinned->Mutex);
                    Pinned->Window.Changed(ReadThermalState);
                }
            }];
#if !__has_feature(objc_arc)
        [Observer->Token retain];
#endif
        std::lock_guard<std::mutex> Guard(Observer->Mutex);
        Observer->Window.Establish(Observer->Token != nil, [&] { return Observer->Elapsed(); }, ReadThermalState);
        return Observer;
    }
}

void BenchSampleThermalWindow(const FBenchThermalHandle& Observer, double Elapsed)
{
    if (!Observer)
        return;
    std::lock_guard<std::mutex> Guard(Observer->Mutex);
    Observer->Window.Sample(Elapsed, [&] { return Observer->Elapsed(); }, ReadThermalState);
}

BenchFootprint::ThermalReport BenchCloseThermalWindow(FBenchThermalHandle& Observer, bool Completed, double Elapsed)
{
    if (!Observer)
        return {};
    BenchFootprint::ThermalReport Report;
    {
        std::lock_guard<std::mutex> Guard(Observer->Mutex);
        Report = Observer->Window.Close(Completed, Elapsed, [&] { return Observer->Elapsed(); }, ReadThermalState);
    }
    Observer->RemoveObserver();
    Observer.Reset();
    return Report;
}

bool BenchSupportsPace(int32 Pace)
{
    return FPlatformRHIFramePacer::SupportsFramePace(Pace);
}

FBenchNativeDisplay BenchGetNativeDisplay()
{
    IOSAppDelegate* Delegate = [IOSAppDelegate GetDelegate];
    FBenchNativeDisplay Result;
    if (Delegate)
    {
        Result.ContentScaleRequest = Delegate.MobileContentScaleFactor;
#if ENGINE_MAJOR_VERSION > 5 || ENGINE_MINOR_VERSION >= 9
        Result.Extent = FIntPoint(FMath::RoundToInt(Delegate.ScreenNativeSize.width),
            FMath::RoundToInt(Delegate.ScreenNativeSize.height));
        Result.MaxRefreshRate = Delegate.ScreenMaxRefreshRate;
#endif
    }
    return Result;
}

bool BenchSetPace(int32 Pace)
{
    if (!BenchSupportsPace(Pace))
        return false;
    FPlatformRHIFramePacer::SetFramePace(Pace);
    return BenchGetPace() == Pace;
}

int32 BenchGetPace()
{
    return FPlatformRHIFramePacer::GetFramePace();
}

uint64 BenchBeginInterval(const FString& Session)
{
    const os_signpost_id_t Interval = os_signpost_id_generate(BenchLog());
    os_signpost_interval_begin(BenchLog(), Interval, "render_measurement", "%{public}s", TCHAR_TO_UTF8(*Session));
    return Interval;
}

void BenchEndInterval(uint64 Interval)
{
    if (Interval)
        os_signpost_interval_end(BenchLog(), Interval, "render_measurement");
}

FString BenchDocuments()
{
    @autoreleasepool
    {
        NSString* Path = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES).firstObject;
        return Path ? UTF8_TO_TCHAR(Path.UTF8String) : FString();
    }
}
BenchFootprint::Reading BenchReadProcessFootprint()
{
    using BenchFootprint::Reason;
    task_vm_info_data_t Info{};
    mach_msg_type_number_t Count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&Info), &Count) != KERN_SUCCESS)
        return {0, Reason::QueryFailed};
    if (Count < TASK_VM_INFO_REV1_COUNT)
        return {0, Reason::ShortResult};
    if (Info.phys_footprint == 0)
        return {0, Reason::InvalidValue};
    return {Info.phys_footprint, Reason::None};
}

FString BenchSha256(TConstArrayView64<uint8> Data)
{
    uint8 Digest[CC_SHA256_DIGEST_LENGTH];
    if (Data.Num() <= 0 || Data.Num() > MAX_uint32 ||
        !CC_SHA256(Data.GetData(), static_cast<CC_LONG>(Data.Num()), Digest))
        return FString();
    return BytesToHex(Digest, UE_ARRAY_COUNT(Digest)).ToLower();
}
#endif
