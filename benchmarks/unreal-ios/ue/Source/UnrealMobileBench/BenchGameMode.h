#pragma once

#include "BenchPlatform.h"
#include "CoreMinimal.h"
#include "Engine/GameViewportClient.h"
#include "Engine/LocalPlayer.h"
#include "GameFramework/GameModeBase.h"
#include "BenchGameMode.generated.h"

class ACameraActor;
class FBenchSceneViewExtension;
class FJsonObject;
class FJsonValue;
class UInstancedStaticMeshComponent;
class UStaticMesh;
class UStaticMeshComponent;
class UMaterialInterface;

UCLASS()
class UBenchLocalPlayer final : public ULocalPlayer
{
    GENERATED_BODY()
public:
    double VerticalFov = 50.0;
    double NearCm = 10.0;
    double FarCm = 40000.0;
    virtual bool GetProjectionData(FViewport* InViewport, FSceneViewProjectionData& ProjectionData,
        int32 StereoViewIndex = INDEX_NONE) const override;
};

UCLASS()
class UBenchViewport final : public UGameViewportClient
{
    GENERATED_BODY()
public:
    virtual void Draw(FViewport* InViewport, FCanvas* Canvas) override;
};

struct FBenchPose
{
    double Time = 0;
    FVector Eye;
    FVector Target;
    FVector Up;
    bool bCut = false;
};

struct FBenchLod
{
    UInstancedStaticMeshComponent* Component = nullptr;
    FVector Origin = FVector::ZeroVector;
    TArray<UStaticMesh*> Levels;
    TArray<double> DistancesCm;
    int32 Previous = INDEX_NONE;
    double CullCm = 0;
    double Hysteresis = 0;
};

struct FBenchMaskNodeState
{
    TWeakObjectPtr<UStaticMeshComponent> Component;
    TWeakObjectPtr<UStaticMesh> Mesh;
    TWeakObjectPtr<UMaterialInterface> Material;
    FTransform Transform = FTransform::Identity;
    int32 Instances = 0;
    bool bVisible = false;
};

UCLASS()
class ABenchGameMode final : public AGameModeBase
{
    GENERATED_BODY()
public:
    ABenchGameMode();
    virtual void StartPlay() override;
    virtual void EndPlay(const EEndPlayReason::Type Reason) override;
    virtual void Tick(float DeltaSeconds) override;

private:
    bool LoadScene(const FJsonObject& Manifest);
    bool LoadGeometry(const FJsonObject& Manifest);
    bool LoadLights(const FJsonObject& Manifest);
    void ApplyPose(const FBenchPose& Pose);
    void Replay(double Elapsed);
    void SampleFootprint(double Elapsed);
    bool CheckViewport(const FIntPoint& Extent);
    void Stop(const FString& Status);
    void OnInterrupted();
    void RequestCheckpoint();
    void WriteCapture(int32 Width, int32 Height, const TArray<FColor>& Pixels);
    void TickGeometryMask(double Now);
    void GeometryMaskScreenshotProcessed();
    bool CheckGeometryMaskScene(bool bRecordState);

    UPROPERTY()
    TObjectPtr<ACameraActor> Camera;
    UPROPERTY()
    TArray<TObjectPtr<UStaticMesh>> LodMeshReferences;
    TSharedPtr<FJsonObject> Run;
    TSharedPtr<FBenchSceneViewExtension, ESPMode::ThreadSafe> ViewExtension;
    TArray<FBenchPose> Keys;
    TMap<FString, FBenchPose> Checkpoints;
    TArray<FBenchLod> LodGroups;
    TArray<FBenchMaskNodeState> MaskNodes;
    TArray<TSharedPtr<FJsonValue>> MaskFrames;
    TArray<double> FrameTimesMs;
    TOptional<BenchFootprint::Schedule> Footprint;
    FBenchThermalHandle ThermalObserver;
    FString OutputDir;
    FString Checkpoint;
    FString ExpectedProfile;
    FIntPoint ExpectedExtent = FIntPoint::ZeroValue;
    FIntPoint ObservedExtent = FIntPoint::ZeroValue;
    FIntPoint CaptureExtent = FIntPoint::ZeroValue;
    double WarmupStart = -1;
    double Begin = -1;
    double PreviousTick = -1;
    double LastReplayTime = -1;
    double Duration = 0;
    double WarmupSeconds = 0;
    double LoopSeconds = 0;
    uint64 Signpost = 0;
    uint64 MaskRequestedFrame = 0;
    uint64 MaskLastCapturedFrame = 0;
    int32 Pace = 0;
    int32 RequestedSamples = 0;
    int32 EngineDefaultSamples = 0;
    int32 ShadingPath = -1;
    int32 EffectiveShadingPath = -1;
    int32 AntiAliasing = -1;
    int32 ObservedPace = 0;
    bool bRequestedPaceSupported = false;
    bool bRequestedPaceSet = false;
    bool bCaptureCallbackReceived = false;
    int32 Objects = 0;
    int32 Instances = 0;
    int32 LocalLights = 0;
    bool bReady = false;
    bool bStopped = false;
    bool bCheckpointRequested = false;
    bool bGeometryMask = false;
    bool bMaskReadbackPending = false;
    bool bMaskCallbackAccepted = false;
};
