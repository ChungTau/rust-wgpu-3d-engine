#pragma once

#include "BenchFootprintSchedule.h"
#include "BenchFootprintThermal.h"
#include "CoreMinimal.h"

struct FBenchNativeDisplay
{
    FIntPoint Extent = FIntPoint::ZeroValue;
    int32 MaxRefreshRate = 0;
    float ContentScaleRequest = -1.0f;
};

struct FBenchThermalObserver;
using FBenchThermalHandle = TSharedPtr<FBenchThermalObserver, ESPMode::ThreadSafe>;

#if PLATFORM_IOS
bool BenchSupportsPace(int32 Pace);
FBenchNativeDisplay BenchGetNativeDisplay();
bool BenchSetPace(int32 Pace);
int32 BenchGetPace();
uint64 BenchBeginInterval(const FString& Name);
void BenchEndInterval(uint64 Interval);
FString BenchDocuments();
BenchFootprint::Reading BenchReadProcessFootprint();
int32 BenchProcessId();
FBenchThermalHandle BenchStartThermalWindow(int Duration, double Anchor);
void BenchSampleThermalWindow(const FBenchThermalHandle& Observer, double Elapsed);
BenchFootprint::ThermalReport BenchCloseThermalWindow(FBenchThermalHandle& Observer, bool Completed, double Elapsed);
FString BenchSha256(TConstArrayView64<uint8> Data);
#else
inline bool BenchSupportsPace(int32) { return false; }
inline FBenchNativeDisplay BenchGetNativeDisplay() { return {}; }
inline bool BenchSetPace(int32) { return false; }
inline int32 BenchGetPace() { return 0; }
inline uint64 BenchBeginInterval(const FString&) { return 0; }
inline void BenchEndInterval(uint64) {}
inline FString BenchDocuments() { return FString(); }
inline BenchFootprint::Reading BenchReadProcessFootprint() { return {}; }
inline int32 BenchProcessId() { return 0; }
inline FBenchThermalHandle BenchStartThermalWindow(int, double) { return {}; }
inline void BenchSampleThermalWindow(const FBenchThermalHandle&, double) {}
inline BenchFootprint::ThermalReport BenchCloseThermalWindow(FBenchThermalHandle&, bool, double) { return {}; }
inline FString BenchSha256(TConstArrayView64<uint8>) { return FString(); }
#endif
