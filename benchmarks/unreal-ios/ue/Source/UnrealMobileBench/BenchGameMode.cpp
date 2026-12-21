#include "BenchGameMode.h"

#include "BenchLighting.h"

#include "BenchPayload.h"
#include "Camera/CameraActor.h"
#include "ClearQuad.h"
#include "Camera/CameraComponent.h"
#include "Camera/PlayerCameraManager.h"
#include "Components/DirectionalLightComponent.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Components/PointLightComponent.h"
#include "Components/SpotLightComponent.h"
#include "DeviceProfiles/DeviceProfileManager.h"
#include "Engine/DirectionalLight.h"
#include "Engine/Engine.h"
#include "Engine/StaticMesh.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "GameFramework/PlayerController.h"
#include "HAL/FileManager.h"
#include "HAL/IConsoleManager.h"
#include "ImageUtils.h"
#include "ImageCore.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Math/PerspectiveMatrix.h"
#include "Misc/CommandLine.h"
#include "Misc/CoreDelegates.h"
#include "Misc/EngineVersionComparison.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Modules/ModuleManager.h"
#include "ProfilingDebugging/RealtimeGPUProfiler.h"
#include "RHI.h"
#include "RHIStaticStates.h"
#include "RenderUtils.h"
#include "RenderingThread.h"
#include "SceneUtils.h"
#include "SceneView.h"
#include "SceneViewExtension.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "StaticMeshResources.h"
#include "UnrealClient.h"

#if WITH_DEV_AUTOMATION_TESTS
#include "Misc/AutomationTest.h"
#endif

IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, UnrealMobileBench, "UnrealMobileBench");

namespace
{
constexpr const TCHAR* MaskRoles[] = {TEXT("viewport"), TEXT("black"), TEXT("white"), TEXT("restored")};
// The low bits hold an engine frame counter that can be represented exactly in JSON.
constexpr uint64 MaskFrameBits = (uint64(1) << 53) - 1;
constexpr uint64 MaskPostProcessingBit = uint64(1) << 59;
constexpr uint32 MaskStableDraws = 3;
constexpr uint32 MaskOutputFrame = 0;

FString MaskFilename(uint32 Generation)
{
    return FString(MaskRoles[Generation - 1]) + TEXT(".png");
}

uint64 MaskDrawReceipt(uint32 Generation, uint64 Frame, uint32 Draws, bool bPostProcessing)
{
    return (uint64(Generation) << 60) | (uint64(Draws) << 56) | Frame |
        (bPostProcessing ? MaskPostProcessingBit : 0);
}

bool MaskDrawMatches(uint64 Receipt, uint32 Generation)
{
    return (Receipt >> 60) == Generation && ((Receipt >> 56) & 7) >= MaskStableDraws;
}

bool MaskDrawMatchesReadback(uint64 Receipt, uint32 Generation, uint64 RequestedFrame,
    uint64 CallbackFrame, uint64 PreviousCapture)
{
    const uint64 DrawFrame = Receipt & MaskFrameBits;
    return MaskDrawMatches(Receipt, Generation) && DrawFrame == RequestedFrame &&
        DrawFrame == CallbackFrame && DrawFrame > PreviousCapture;
}
}

class FBenchBackgroundViewExtension final : public FSceneViewExtensionBase
{
public:
    FBenchBackgroundViewExtension(const FAutoRegister& Register, FLinearColor InClear)
        : FSceneViewExtensionBase(Register), Clear(InClear) {}

    virtual void SetupViewFamily(FSceneViewFamily&) override {}
    virtual void SetupView(FSceneViewFamily&, FSceneView&) override {}
    virtual void BeginRenderViewFamily(FSceneViewFamily&) override {}

    void SetMaskPhase_RenderThread(uint32 NewGeneration, FLinearColor NewClear)
    {
        Generation = NewGeneration;
        Clear = NewClear;
        StableDraws = 0;
        LastFrame = 0;
    }

    virtual void PostRenderBasePassMobile_RenderThread(FRHICommandList& RHICmdList, FSceneView& View) override
    {
        if (View.bIsSceneCapture || View.bIsReflectionCapture)
            return;
        if (Generation && (!View.Family->bIsMainViewFamily || !View.bIsGameView ||
            View.BackgroundColor != Clear || !View.OverrideOutputFrameIndexValue.IsSet() ||
            View.OverrideOutputFrameIndexValue.GetValue() != MaskOutputFrame))
            return;

        // Shipping Mobile clears to black. Fill only uncovered samples at reversed-Z far depth
        // inside the current base pass, before translucent draws and Metal's MSAA pre-tonemap.
        // Leave depth, stencil and any deferred auxiliary targets untouched.
        SCOPED_DRAW_EVENT(RHICmdList, BenchBackground);
        FClearQuadCallbacks Callbacks;
        Callbacks.PSOModifier = [](FGraphicsPipelineStateInitializer& State)
        {
            State.DepthStencilState = TStaticDepthStencilState<false, CF_Equal>::GetRHI();
            State.BlendState = TStaticBlendStateWriteMask<CW_RGBA, CW_NONE, CW_NONE, CW_NONE,
                CW_NONE, CW_NONE, CW_NONE, CW_NONE>::GetRHI();
        };
        DrawClearQuad(RHICmdList, FLinearColor(Clear.R, Clear.G, Clear.B, 1.0f), MoveTemp(Callbacks));
        bDrawSubmitted.Store(true);
        if (Generation)
        {
            const uint64 Frame = View.Family->FrameCounter;
            if (Frame > LastFrame && Frame <= MaskFrameBits)
            {
                StableDraws = Frame == LastFrame + 1 ? FMath::Min(StableDraws + 1, MaskStableDraws) : 1;
                LastFrame = Frame;
                LastMaskDraw.Store(MaskDrawReceipt(Generation, Frame, StableDraws,
                    View.Family->EngineShowFlags.PostProcessing));
            }
        }
    }

    TAtomic<bool> bDrawSubmitted{false};
    TAtomic<uint64> LastMaskDraw{0};

private:
    // Game thread changes these only through an ordered render command.
    FLinearColor Clear;
    uint64 LastFrame = 0;
    uint32 Generation = 0;
    uint32 StableDraws = 0;
};

class FBenchSceneViewExtension final : public FSceneViewExtensionBase
{
public:
    FBenchSceneViewExtension(const FAutoRegister& Register, FLinearColor InClear, bool bAlignedPixels)
        : FSceneViewExtensionBase(Register), OriginalClear(InClear), Clear(InClear)
    {
        // UE 5.9 calls the Mobile post-base-pass hooks only with more than one active extension.
        if (bAlignedPixels)
            Background = FSceneViewExtensions::NewExtension<FBenchBackgroundViewExtension>(Clear);
    }

    virtual void SetupViewFamily(FSceneViewFamily& Family) override
    {
        if (Background)
        {
            Family.EngineShowFlags.SetEyeAdaptation(false);
            Family.EngineShowFlags.SetVignette(false);
        }
    }

    virtual void BeginRenderViewFamily(FSceneViewFamily&) override {}
    virtual void SetupView(FSceneViewFamily& Family, FSceneView& View) override
    {
        // The viewport sets bIsMainViewFamily after local-player SetupView calls.
        const bool bMaskMainView = MaskGeneration && GEngine && GEngine->GameViewport &&
            Family.RenderTarget == GEngine->GameViewport->Viewport && View.bIsGameView &&
            !View.bIsSceneCapture && !View.bIsReflectionCapture;
        View.BackgroundColor = !MaskGeneration || bMaskMainView ? Clear : OriginalClear;
        if (bMaskMainView)
        {
            // The mobile tonemapper uses the output-frame index for quantization dither.
            // Keep the same dither across control and viewport images.
            View.OverrideOutputFrameIndexValue = MaskOutputFrame;
#if UE_VERSION_OLDER_THAN(5, 8, 0)
            const FMatrix& ViewProjection = View.ViewMatrices.GetViewProjectionMatrix();
#else
            const FMatrix& ViewProjection = View.ViewMatrices.GetWorldToClip();
#endif
            if (!MaskViewProjection)
                MaskViewProjection = ViewProjection;
            else if (!MaskViewProjection->Equals(ViewProjection))
                bMaskViewChanged = true;
        }
        if (Background)
        {
            auto& Settings = View.FinalPostProcessSettings;
            Settings.AutoExposureMethod = AEM_Manual;
            Settings.AutoExposureApplyPhysicalCameraExposure = false;
            Settings.AutoExposureBias = 0.0f;
            Settings.AutoExposureBiasCurve = nullptr;
            Settings.VignetteIntensity = 0.0f;
            Settings.ToneCurveAmount = 0.0f;
            Settings.ExpandGamut = 0.0f;
            Settings.BlueCorrection = 0.0f;
        }
        if (!MaskGeneration || bMaskMainView)
        {
            if (Family.RenderTarget)
                OutputFormat = static_cast<int32>(Family.RenderTarget->GetDisplayOutputFormat());
            ViewAA = View.AntiAliasingMethod;
            ViewExtent = View.UnscaledViewRect.Size();
        }
    }

    void SetMaskPhase(uint32 Generation)
    {
        Clear = Generation == 2 ? FLinearColor::Black : Generation == 3 ? FLinearColor::White : OriginalClear;
        MaskGeneration = Generation;
        const FLinearColor PhaseClear = Clear;
        ENQUEUE_RENDER_COMMAND(BenchGeometryMaskPhase)(
            [Draw = Background, Generation, PhaseClear](FRHICommandListImmediate&)
            {
                Draw->SetMaskPhase_RenderThread(Generation, PhaseClear);
            });
    }

    FLinearColor GetClear() const { return Clear; }
    bool IsMaskViewStable() const { return MaskViewProjection.IsSet() && !bMaskViewChanged; }

    int32 ViewAA = INDEX_NONE;
    int32 OutputFormat = INDEX_NONE;
    FIntPoint ViewExtent = FIntPoint::ZeroValue;
    TSharedPtr<FBenchBackgroundViewExtension, ESPMode::ThreadSafe> Background;

private:
    const FLinearColor OriginalClear;
    FLinearColor Clear;
    uint32 MaskGeneration = 0;
    TOptional<FMatrix> MaskViewProjection;
    bool bMaskViewChanged = false;
};

namespace
{
FString InputPath()
{
    return FPaths::ProjectContentDir() / TEXT("BenchInput");
}

bool ReadGeometryMaskArgs(const TCHAR* Rest, bool& bEnabled, const FString& Checkpoint)
{
    FString Token;
    int32 CheckpointArgs = 0;
    bool bCanonicalCheckpoint = false;
    while (FParse::Token(Rest, Token, false))
    {
        if (Token.StartsWith(TEXT("-BenchGeometryMask")) || Token.StartsWith(TEXT("--BenchGeometryMask")))
        {
            if (bEnabled || !Token.Equals(TEXT("-BenchGeometryMaskV2"), ESearchCase::CaseSensitive))
                return false;
            bEnabled = true;
        }
        if (Token.StartsWith(TEXT("-BenchCheckpoint")))
        {
            ++CheckpointArgs;
            bCanonicalCheckpoint = Token.Equals(TEXT("-BenchCheckpoint=") + Checkpoint, ESearchCase::CaseSensitive);
        }
    }
    if (!bEnabled)
        return true;
    for (int32 Index = 1; Index <= 12; ++Index)
        if (CheckpointArgs == 1 && bCanonicalCheckpoint &&
            Checkpoint.Equals(FString::Printf(TEXT("CP%02d"), Index), ESearchCase::CaseSensitive))
            return true;
    return false;
}

bool IsGeometryMaskManifest(const FJsonObject& Run, const FJsonObject& Manifest)
{
    const TCHAR* Expected = TEXT("04a052f5a2b5746bd85672803673e690c25eaf4108b97df826460aa7bdbdde8c");
    TArray<uint8> Bytes;
    return Run.GetStringField(TEXT("manifest_sha256")) == Expected &&
        Run.GetStringField(TEXT("scene")) == TEXT("U03") && Run.GetStringField(TEXT("density")) == TEXT("1x") &&
        Manifest.GetStringField(TEXT("scene_id")) == TEXT("U03") &&
        Manifest.GetStringField(TEXT("density_label")) == TEXT("1x") &&
        Manifest.GetObjectField(TEXT("unreal_ios"))->GetStringField(TEXT("pixel_protocol")) == TEXT("ios4_1208x2624_v1") &&
        FFileHelper::LoadFileToArray(Bytes, *(InputPath() / TEXT("manifest.json"))) &&
        BenchSha256(MakeConstArrayView64(Bytes.GetData(), Bytes.Num())) == Expected;
}

bool LoadJson(const FString& Path, TSharedPtr<FJsonObject>& Out)
{
    FString Json;
    return FFileHelper::LoadFileToString(Json, *Path)
        && FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Json), Out) && Out.IsValid();
}

const TCHAR* FootprintReason(BenchFootprint::Reason Failure)
{
    using BenchFootprint::Reason;
    switch (Failure)
    {
    case Reason::None: return nullptr;
    case Reason::MissingTick: return TEXT("missing_tick");
    case Reason::QueryFailed: return TEXT("query_failed");
    case Reason::ShortResult: return TEXT("short_result");
    case Reason::InvalidValue: return TEXT("invalid_value");
    case Reason::CrossedBoundary: return TEXT("crossed_boundary");
    case Reason::InvalidClock: return TEXT("invalid_clock");
    case Reason::Unavailable: return TEXT("unavailable");
    }
    return TEXT("unavailable");
}

void SetFootprintTime(FJsonObject& Object, const TCHAR* Field, double Time)
{
    if (std::isfinite(Time))
        Object.SetNumberField(Field, Time);
    else
        Object.SetField(Field, MakeShared<FJsonValueNull>());
}

TSharedRef<FJsonObject> FootprintReport(const BenchFootprint::Schedule& Schedule)
{
    auto Report = MakeShared<FJsonObject>();
    Report->SetStringField(TEXT("schema"), TEXT("w3d-unreal-ios/footprint/1"));
    Report->SetStringField(TEXT("source"), TEXT("task_vm_info.phys_footprint"));
    Report->SetStringField(TEXT("unit"), TEXT("bytes"));
    Report->SetStringField(TEXT("clock"), TEXT("FPlatformTime::Seconds"));
    Report->SetStringField(TEXT("schedule"), TEXT("first_tick_per_second"));
    Report->SetNumberField(TEXT("duration_s"), Schedule.Duration());
    SetFootprintTime(*Report, TEXT("observed_duration_s"), Schedule.ObservedDuration());

    TArray<TSharedPtr<FJsonValue>> Samples;
    Samples.Reserve(Schedule.Duration());
    for (int32 Slot = 0; Slot < Schedule.Duration(); ++Slot)
    {
        const auto& Sample = Schedule.Samples()[Slot];
        auto Row = MakeShared<FJsonObject>();
        Row->SetNumberField(TEXT("slot"), Slot);
        SetFootprintTime(*Row, TEXT("trigger_elapsed_s"), Sample.Trigger);
        SetFootprintTime(*Row, TEXT("read_start_s"), Sample.ReadStart);
        SetFootprintTime(*Row, TEXT("read_end_s"), Sample.ReadEnd);
        if (const TCHAR* Reason = FootprintReason(Sample.Failure))
        {
            Row->SetField(TEXT("bytes"), MakeShared<FJsonValueNull>());
            Row->SetStringField(TEXT("reason"), Reason);
        }
        else
        {
            // Keep byte counts as JSON integer tokens, including values above 2 GiB.
            Row->SetField(TEXT("bytes"), MakeShared<FJsonValueNumberString>(
                FString::Printf(TEXT("%llu"), static_cast<unsigned long long>(Sample.Bytes))));
            Row->SetField(TEXT("reason"), MakeShared<FJsonValueNull>());
        }
        Samples.Add(MakeShared<FJsonValueObject>(Row));
    }
    Report->SetArrayField(TEXT("samples"), MoveTemp(Samples));
    return Report;
}

FBenchPose Pose(const FJsonObject& Spec)
{
    using namespace BenchPayload;
    return {
        Spec.GetNumberField(TEXT("t")),
        Point(Vector(Spec.GetArrayField(TEXT("eye")))),
        Point(Vector(Spec.GetArrayField(TEXT("target")))),
        Basis(Vector(Spec.GetArrayField(TEXT("up"))))
    };
}

int32 CVar(const TCHAR* Name)
{
    const auto* Variable = IConsoleManager::Get().FindConsoleVariable(Name);
    return Variable ? Variable->GetInt() : -1;
}

float CVarFloat(const TCHAR* Name)
{
    const auto* Variable = IConsoleManager::Get().FindConsoleVariable(Name);
    return Variable ? Variable->GetFloat() : -1.0f;
}

void ForceCVar(const TCHAR* Name, int32 Value)
{
    if (auto* Variable = IConsoleManager::Get().FindConsoleVariable(Name))
        Variable->Set(Value, ECVF_SetByCode);
}

UStaticMesh* Mesh(const FString& Id)
{
    return LoadObject<UStaticMesh>(nullptr, *BenchPayload::AssetPath(TEXT("SM"), Id));
}

UMaterialInterface* Material(const FString& Id, bool bInstanced)
{
    return LoadObject<UMaterialInterface>(nullptr, *BenchPayload::AssetPath(bInstanced ? TEXT("MI") : TEXT("M"), Id));
}

void AddInstance(UInstancedStaticMeshComponent* Component, const FTransform& Transform, const FLinearColor& Tint)
{
    const int32 Index = Component->AddInstance(Transform);
    Component->SetCustomDataValue(Index, 0, Tint.R);
    Component->SetCustomDataValue(Index, 1, Tint.G);
    Component->SetCustomDataValue(Index, 2, Tint.B);
    Component->SetCustomDataValue(Index, 3, Tint.A);
}

template <typename T>
T* NewMeshComponent(AActor* Owner, UStaticMesh* StaticMesh, bool bShadows)
{
    T* Component = NewObject<T>(Owner);
    Owner->AddInstanceComponent(Component);
    Component->SetMobility(EComponentMobility::Movable);
    Component->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    Component->SetGenerateOverlapEvents(false);
    Component->SetCanEverAffectNavigation(false);
    Component->SetStaticMesh(StaticMesh);
    Component->SetCastShadow(bShadows);
    return Component;
}
}

bool UBenchLocalPlayer::GetProjectionData(FViewport* InViewport, FSceneViewProjectionData& ProjectionData,
    int32 StereoViewIndex) const
{
    if (!Super::GetProjectionData(InViewport, ProjectionData, StereoViewIndex))
        return false;
    const FIntPoint Size = ProjectionData.GetConstrainedViewRect().Size();
    if (Size.X <= 0 || Size.Y <= 0)
        return false;
    const double HalfFov = FMath::DegreesToRadians(VerticalFov * 0.5);
    ProjectionData.ProjectionMatrix = FReversedZPerspectiveMatrix(HalfFov, HalfFov,
        double(Size.Y) / Size.X, 1.0, NearCm, FarCm);
    return true;
}

void UBenchViewport::Draw(FViewport* InViewport, FCanvas* Canvas)
{
    EngineShowFlags.SetToneCurve(false);
    EngineShowFlags.SetMotionBlur(false);
    EngineShowFlags.SetBloom(false);
    Super::Draw(InViewport, Canvas);
}

ABenchGameMode::ABenchGameMode()
{
    PrimaryActorTick.bCanEverTick = true;
    DefaultPawnClass = nullptr;
    HUDClass = nullptr;
    SpectatorClass = nullptr;
    bStartPlayersAsSpectators = true;
}

void ABenchGameMode::StartPlay()
{
    Super::StartPlay();
    OutputDir = BenchDocuments();
    if (OutputDir.IsEmpty())
        OutputDir = FPaths::ProjectSavedDir();
    OutputDir = OutputDir / TEXT("UnrealMobileBench") / FGuid::NewGuid().ToString(EGuidFormats::Digits);
    IFileManager::Get().MakeDirectory(*OutputDir, true);

    TSharedPtr<FJsonObject> Manifest;
    if (!LoadJson(InputPath() / TEXT("run.json"), Run) || !LoadJson(InputPath() / TEXT("manifest.json"), Manifest))
    {
        Stop(TEXT("missing_input"));
        return;
    }
    Pace = Run->GetIntegerField(TEXT("fps"));
    ExpectedProfile = Run->GetStringField(TEXT("profile"));
    Run->TryGetStringField(TEXT("checkpoint"), Checkpoint);
    FParse::Value(FCommandLine::Get(), TEXT("BenchCheckpoint="), Checkpoint);
    if (!ReadGeometryMaskArgs(FCommandLine::Get(), bGeometryMask, Checkpoint))
    {
        Stop(TEXT("invalid_geometry_mask_arguments"));
        return;
    }
    const auto& Config = *Manifest->GetObjectField(TEXT("render_config"));
    const auto& Extra = *Manifest->GetObjectField(TEXT("unreal_ios"));
    ExpectedExtent = FIntPoint(Config.GetIntegerField(TEXT("reference_width_px")), Config.GetIntegerField(TEXT("reference_height_px")));
    Duration = Config.GetNumberField(TEXT("duration_s"));
    WarmupSeconds = Extra.GetNumberField(TEXT("warmup_s"));
    if (FParse::Param(FCommandLine::Get(), TEXT("BenchFootprintV1")))
    {
        if (!Checkpoint.IsEmpty())
        {
            Stop(TEXT("footprint_requires_replay"));
            return;
        }
        if (!BenchFootprint::Schedule::SupportsDuration(Duration))
        {
            Stop(TEXT("unsupported_footprint_duration"));
            return;
        }
        Footprint.Emplace(static_cast<int>(Duration));
    }

    ShadingPath = CVar(TEXT("r.Mobile.ShadingPath"));
    AntiAliasing = CVar(TEXT("r.Mobile.AntiAliasing"));
    const bool bDeferred = ExpectedProfile == TEXT("deferred");
    if ((Pace != 30 && Pace != 60) || (!bDeferred && ExpectedProfile != TEXT("forward")))
    {
        Stop(TEXT("unsupported_run_profile"));
        return;
    }
    RequestedSamples = Extra.GetObjectField(TEXT("msaa_by_profile"))->GetIntegerField(ExpectedProfile);
    if (bGeometryMask && (bDeferred || RequestedSamples != 4 || ExpectedExtent != FIntPoint(1208, 2624) ||
        !IsGeometryMaskManifest(*Run, *Manifest)))
    {
        Stop(TEXT("unsupported_geometry_mask_workload"));
        return;
    }
    const int32 LegacySamples = CVar(TEXT("r.MobileMSAA"));
    const int32 HdrOutput = CVar(TEXT("r.HDR.EnableHDROutput"));
    if (GDynamicRHI && IsMetalMobilePlatform(GMaxRHIShaderPlatform))
    {
        EffectiveShadingPath = IsMobileDeferredShadingEnabled(GMaxRHIShaderPlatform) ? 1 : 0;
        EngineDefaultSamples = GetDefaultMSAACount(GMaxRHIFeatureLevel);
    }
    if (!GDynamicRHI || !FString(GDynamicRHI->GetName()).Contains(TEXT("Metal")) ||
        GMaxRHIFeatureLevel != ERHIFeatureLevel::ES3_1 || CVar(TEXT("r.MobileHDR")) != 1 ||
        ShadingPath != int32(bDeferred) || EffectiveShadingPath != int32(bDeferred) ||
        AntiAliasing != (bDeferred ? 0 : 3) ||
        (LegacySamples != INDEX_NONE && LegacySamples != RequestedSamples) ||
        CVar(TEXT("r.MSAACount")) != RequestedSamples || EngineDefaultSamples != RequestedSamples || HdrOutput > 0)
    {
        Stop(TEXT("unsupported_renderer_configuration"));
        return;
    }
    ForceCVar(TEXT("r.ScreenPercentage"), 100);
    ForceCVar(TEXT("r.SecondaryScreenPercentage.GameViewport"), 100);
    ForceCVar(TEXT("r.DynamicRes.OperationMode"), 0);
    ForceCVar(TEXT("r.VSync"), 1);
    bRequestedPaceSupported = BenchSupportsPace(Pace);
    bRequestedPaceSet = BenchSetPace(Pace);
    ObservedPace = BenchGetPace();
    const FBenchNativeDisplay Display = BenchGetNativeDisplay();
    if (bGeometryMask && Display.Extent != FIntPoint(1206, 2622))
    {
        Stop(TEXT("unsupported_geometry_mask_display"));
        return;
    }
    if (CVarFloat(TEXT("r.MobileContentScaleFactor")) != 0.0f || Display.ContentScaleRequest != 0.0f)
    {
        Stop(TEXT("unsupported_native_content_scale"));
        return;
    }
    if (!bRequestedPaceSupported || !bRequestedPaceSet || ObservedPace != Pace)
    {
        Stop(TEXT("unsupported_frame_pace"));
        return;
    }
    if (CVar(TEXT("r.ScreenPercentage")) != 100 || CVar(TEXT("r.SecondaryScreenPercentage.GameViewport")) != 100 ||
        CVar(TEXT("r.DynamicRes.OperationMode")) != 0 || CVar(TEXT("r.VSync")) != 1)
    {
        Stop(TEXT("unsupported_frame_configuration"));
        return;
    }
    if (!Checkpoint.IsEmpty() && CVar(TEXT("r.ScreenshotDelegate")) != 1)
    {
        Stop(TEXT("unsupported_checkpoint_capture"));
        return;
    }
    if (!LoadScene(*Manifest))
    {
        Stop(TEXT("unsupported_or_missing_scene_assets"));
        return;
    }
    if (!Checkpoint.IsEmpty() && !Checkpoints.Contains(Checkpoint))
    {
        Stop(TEXT("unknown_checkpoint"));
        return;
    }
    FrameTimesMs.Reserve(FMath::CeilToInt(Duration * Pace) + 2 * Pace);
    FCoreDelegates::ApplicationWillDeactivateDelegate.AddUObject(this, &ABenchGameMode::OnInterrupted);
    FCoreDelegates::ApplicationWillEnterBackgroundDelegate.AddUObject(this, &ABenchGameMode::OnInterrupted);
    bReady = true;
}

void ABenchGameMode::EndPlay(const EEndPlayReason::Type Reason)
{
    if (!bStopped)
        Stop(TEXT("world_ended"));
    FCoreDelegates::ApplicationWillDeactivateDelegate.RemoveAll(this);
    FCoreDelegates::ApplicationWillEnterBackgroundDelegate.RemoveAll(this);
    UGameViewportClient::OnScreenshotCaptured().RemoveAll(this);
    ViewExtension.Reset();
    Super::EndPlay(Reason);
}

void ABenchGameMode::OnInterrupted()
{
    Stop(TEXT("interrupted"));
}

bool ABenchGameMode::LoadScene(const FJsonObject& Manifest)
{
    APlayerController* Player = GetWorld()->GetFirstPlayerController();
    auto* Local = Player ? Cast<UBenchLocalPlayer>(Player->GetLocalPlayer()) : nullptr;
    if (!Local || !Player->PlayerCameraManager)
        return false;
    Camera = GetWorld()->SpawnActor<ACameraActor>();
    if (!Camera)
        return false;
    Player->SetViewTarget(Camera);
    Player->SetCinematicMode(true, false, true, true, true);
    Camera->GetCameraComponent()->bConstrainAspectRatio = false;
    Camera->GetCameraComponent()->PostProcessBlendWeight = 0.0f;
    const auto& Path = *Manifest.GetObjectField(TEXT("camera_path"));
    Local->VerticalFov = Path.GetNumberField(TEXT("fov_y_deg"));
    Local->NearCm = 100.0 * Path.GetNumberField(TEXT("near"));
    Local->FarCm = 100.0 * Path.GetNumberField(TEXT("far"));
    LoopSeconds = Path.GetNumberField(TEXT("loop_duration_s"));
    const auto& Cuts = Manifest.GetObjectField(TEXT("unreal_ios"))->GetArrayField(TEXT("camera_cuts_s"));
    for (const auto& Value : Path.GetArrayField(TEXT("keyframes")))
    {
        FBenchPose Key = Pose(*Value->AsObject());
        Key.bCut = Cuts.ContainsByPredicate([&Key](const auto& Cut) { return FMath::IsNearlyEqual(Key.Time, Cut->AsNumber()); });
        Keys.Add(Key);
    }
    for (const auto& Value : Manifest.GetArrayField(TEXT("checkpoints")))
        Checkpoints.Add(Value->AsObject()->GetStringField(TEXT("id")), Pose(*Value->AsObject()));
    if (Keys.IsEmpty() || !LoadGeometry(Manifest) || !LoadLights(Manifest))
        return false;
    const auto& Config = *Manifest.GetObjectField(TEXT("render_config"));
    FString PixelProtocol;
    Manifest.GetObjectField(TEXT("unreal_ios"))->TryGetStringField(TEXT("pixel_protocol"), PixelProtocol);
    const bool bAlignedPixels = PixelProtocol == TEXT("ios4_1208x2624_v1");
    if (bAlignedPixels)
    {
        // Apple otherwise substitutes an explicit gamma of 2.2 when the override equals zero.
        // A negative override leaves the render target's SDR sRGB device transform in force.
        ForceCVar(TEXT("r.TonemapperGamma"), -1);
        ForceCVar(TEXT("r.LUT.TonemappingMethod"), 0);
        ForceCVar(TEXT("r.LUT.TonemappingSDRInvEOTF"), 0);
        ForceCVar(TEXT("r.EyeAdaptation.PreExposureOverride"), 1);
    }
    ViewExtension = FSceneViewExtensions::NewExtension<FBenchSceneViewExtension>(
        BenchPayload::Color(Config.GetArrayField(TEXT("clear_color"))), bAlignedPixels);
    ApplyPose(Keys[0]);
    return true;
}

bool ABenchGameMode::LoadGeometry(const FJsonObject& Manifest)
{
    using namespace BenchPayload;
    const bool bIfc = Manifest.GetStringField(TEXT("scene_id")) == TEXT("U03") &&
        Manifest.GetStringField(TEXT("density_label")) == TEXT("ifc_v1");
    TMap<FString, FIntVector> UnverifiedIfcMeshes;
    if (bIfc)
    {
        for (const auto& Value : Manifest.GetArrayField(TEXT("meshes")))
        {
            const auto& MeshSpec = *Value->AsObject();
            const FIntVector Counts(MeshSpec.GetIntegerField(TEXT("vertex_count")),
                MeshSpec.GetIntegerField(TEXT("index_count")), MeshSpec.GetIntegerField(TEXT("triangle_count")));
            UnverifiedIfcMeshes.Add(MeshSpec.GetStringField(TEXT("id")), Counts);
        }
    }
    TMap<FString, TSharedPtr<FJsonObject>> Groups;
    TMap<FString, TSharedPtr<FJsonObject>> Lods;
    bool bShadows = false;
    Manifest.GetObjectField(TEXT("lighting"))->GetObjectField(TEXT("directional"))->TryGetBoolField(TEXT("casts_shadows"), bShadows);
    for (const auto& Value : Manifest.GetArrayField(TEXT("instances")))
        Groups.Add(Value->AsObject()->GetStringField(TEXT("id")), Value->AsObject());
    for (const auto& Value : Manifest.GetArrayField(TEXT("lod_config")))
        Lods.Add(Value->AsObject()->GetStringField(TEXT("id")), Value->AsObject());

    for (const auto& Value : Manifest.GetArrayField(TEXT("nodes")))
    {
        const auto& Node = *Value->AsObject();
        if (!Node.GetBoolField(TEXT("visible")))
            continue;
        const FString MeshId = Node.GetStringField(TEXT("mesh_id"));
        UStaticMesh* StaticMesh = Mesh(MeshId);
        const FString MaterialId = Node.GetStringField(TEXT("material_id"));
        FString GroupId;
        const bool bInstanced = Node.TryGetStringField(TEXT("instance_group_id"), GroupId);
        UMaterialInterface* Interface = Material(MaterialId, bInstanced);
        if (!StaticMesh || !Interface)
            return false;
        AActor* Owner = GetWorld()->SpawnActor<AActor>();
        if (!Owner)
            return false;
        double Cols[16];
        const auto& JsonCols = Node.GetArrayField(TEXT("transform_cols"));
        if (JsonCols.Num() != 16)
            return false;
        for (int32 Index = 0; Index < 16; ++Index)
            Cols[Index] = JsonCols[Index]->AsNumber();
        const FTransform NodeTransform = Transform(Cols);
        const FLinearColor NodeTint = Color(Node.GetArrayField(TEXT("tint")));
        if (bIfc)
        {
            FIntVector ExpectedCounts;
            const FStaticMeshRenderData* RenderData = StaticMesh->GetRenderData();
            if (bInstanced || !NodeTransform.Equals(FTransform::Identity, 0.0) ||
                !UnverifiedIfcMeshes.RemoveAndCopyValue(MeshId, ExpectedCounts) ||
                !RenderData || RenderData->LODResources.Num() != 1 ||
                StaticMesh->GetStaticMaterials().Num() != 1 || StaticMesh->GetMaterialIndex(TEXT("Bench")) != 0 ||
                !Interface->IsTwoSided() || Interface->GetBlendMode() != BLEND_Opaque ||
                !Interface->GetShadingModels().HasOnlyShadingModel(MSM_Unlit))
                return false;
            const FStaticMeshLODResources& Lod = RenderData->LODResources[0];
            if (Lod.Sections.Num() != 1 || Lod.Sections[0].FirstIndex != 0 || Lod.Sections[0].MaterialIndex != 0 ||
                Lod.GetNumVertices() != ExpectedCounts.X || Lod.IndexBuffer.GetNumIndices() != ExpectedCounts.Y ||
                Lod.Sections[0].NumTriangles != ExpectedCounts.Z)
                return false;
        }
        ++Objects;
        if (!bInstanced)
        {
            auto* Component = NewMeshComponent<UStaticMeshComponent>(Owner, StaticMesh, bShadows);
            UMaterialInstanceDynamic* TintMaterial = UMaterialInstanceDynamic::Create(Interface, Component);
            TintMaterial->SetVectorParameterValue(TEXT("BenchTint"), NodeTint);
            Component->SetMaterial(0, TintMaterial);
            Component->SetWorldTransform(NodeTransform);
            Component->RegisterComponent();
            if (bGeometryMask)
                MaskNodes.AddDefaulted_GetRef().Component = Component;
            continue;
        }

        const auto* Found = Groups.Find(GroupId);
        TArray<uint8> Data;
        if (!Found || (*Found)->GetBoolField(TEXT("dynamic")) ||
            !FFileHelper::LoadFileToArray(Data, *(InputPath() / (*Found)->GetStringField(TEXT("binary_file")))) ||
            !Header(Data, 3))
            return false;
        const uint32 Count = U32(&Data[16]);
        if (Count != (*Found)->GetIntegerField(TEXT("count")) || U32(&Data[20]) != 80 || Data.Num() != 32 + 80ll * Count)
            return false;

        auto* Component = NewMeshComponent<UInstancedStaticMeshComponent>(Owner, StaticMesh, bShadows);
        Component->SetNumCustomDataFloats(4);
        Component->SetMaterial(0, Interface);
        FString LodId;
        if (Node.TryGetStringField(TEXT("lod_group_id"), LodId))
        {
            const auto* FoundLod = Lods.Find(LodId);
            if (!FoundLod)
                return false;
            const auto& Spec = **FoundLod;
            FBenchLod& Lod = LodGroups.AddDefaulted_GetRef();
            Lod.Component = Component;
            Lod.Origin = NodeTransform.GetLocation();
            Lod.Levels.Add(StaticMesh);
            LodMeshReferences.Add(StaticMesh);
            Lod.Hysteresis = Spec.GetNumberField(TEXT("hysteresis"));
            if (Spec.TryGetNumberField(TEXT("cull_distance"), Lod.CullCm))
                Lod.CullCm *= 100.0;
            for (const auto& ValueLevel : Spec.GetArrayField(TEXT("levels")))
            {
                const auto& Level = *ValueLevel->AsObject();
                UStaticMesh* LevelMesh = Mesh(Level.GetStringField(TEXT("mesh_id")));
                if (!LevelMesh)
                    return false;
                Lod.Levels.Add(LevelMesh);
                LodMeshReferences.Add(LevelMesh);
                Lod.DistancesCm.Add(100.0 * Level.GetNumberField(TEXT("distance")));
            }
        }
        Component->PreAllocateInstancesMemory(Count);
        for (uint32 Index = 0; Index < Count; ++Index)
        {
            const uint8* Record = &Data[32 + Index * 80];
            for (int32 Col = 0; Col < 16; ++Col)
                Cols[Col] = F32(Record + Col * 4);
            const FTransform Instance = Transform(Cols) * NodeTransform;
            const FLinearColor Tint = NodeTint * FLinearColor(F32(Record + 64), F32(Record + 68),
                F32(Record + 72), F32(Record + 76));
            AddInstance(Component, Instance, Tint);
        }
        Component->RegisterComponent();
        Instances += Count;
        if (bGeometryMask)
            MaskNodes.AddDefaulted_GetRef().Component = Component;
    }
    return UnverifiedIfcMeshes.IsEmpty();
}

bool ABenchGameMode::LoadLights(const FJsonObject& Manifest)
{
    using namespace BenchPayload;
    const bool bLambertUnits = BenchLighting::UsesLambertUnits(Manifest);
    const auto& Lights = *Manifest.GetObjectField(TEXT("lighting"));
    const int32 ExpectedLocals = Manifest.GetObjectField(TEXT("unreal_ios"))->GetIntegerField(TEXT("local_light_count"));
    // Mobile Deferred shades opaque local lights in its standard light pass. Its
    // translucent materials still use the forward light grid.
    if (ExpectedLocals && (!MobileForwardEnableLocalLights(GMaxRHIShaderPlatform) ||
        CVar(TEXT("r.Forward.MaxCulledLightsPerCell")) < ExpectedLocals))
        return false;
    const auto& Directional = *Lights.GetObjectField(TEXT("directional"));
    bool bShadows = false;
    Directional.TryGetBoolField(TEXT("casts_shadows"), bShadows);
    const double SunIntensity = Directional.GetNumberField(TEXT("intensity"));
    if (SunIntensity > 0.0 && Objects > 0)
    {
        auto* Sun = GetWorld()->SpawnActor<ADirectionalLight>();
        auto* Light = Sun ? Cast<UDirectionalLightComponent>(Sun->GetLightComponent()) : nullptr;
        if (!Light)
            return false;
        Light->SetMobility(EComponentMobility::Movable);
        Sun->SetActorRotation(Basis(Vector(Directional.GetArrayField(TEXT("direction")))).Rotation());
        Light->SetLightColor(Color(Directional.GetArrayField(TEXT("color"))));
        Light->SetIntensity(BenchLighting::DirectIntensity(SunIntensity, bLambertUnits));
        Light->SetCastShadows(bShadows);
        Light->DynamicShadowDistanceMovableLight = 7000.0f;
        Light->DynamicShadowCascades = 1;
        Light->MarkRenderStateDirty();
    }

    for (const auto& Value : Lights.GetArrayField(TEXT("local_lights")))
    {
        const auto& Spec = *Value->AsObject();
        AActor* Owner = GetWorld()->SpawnActor<AActor>();
        if (!Owner)
            return false;
        const bool bSpot = Spec.GetStringField(TEXT("kind")) == TEXT("spot");
        UPointLightComponent* Light = nullptr;
        if (bSpot)
        {
            auto* Spot = NewObject<USpotLightComponent>(Owner);
            Spot->SetInnerConeAngle(FMath::RadiansToDegrees(Spec.GetNumberField(TEXT("inner_angle_rad"))));
            Spot->SetOuterConeAngle(FMath::RadiansToDegrees(Spec.GetNumberField(TEXT("outer_angle_rad"))));
            Spot->SetWorldRotation(Basis(Vector(Spec.GetArrayField(TEXT("direction")))).Rotation());
            Light = Spot;
        }
        else
            Light = NewObject<UPointLightComponent>(Owner);

        Owner->AddInstanceComponent(Light);
        Light->SetMobility(EComponentMobility::Movable);
        Light->SetWorldLocation(Point(Vector(Spec.GetArrayField(TEXT("position")))));
        BenchLighting::SetLocalPhotometry(*Light, Spec, bLambertUnits);
        Light->SetCastShadows(false);
        Light->RegisterComponent();
        ++LocalLights;
    }
    return LocalLights == ExpectedLocals;
}

void ABenchGameMode::ApplyPose(const FBenchPose& PoseToApply)
{
    const auto Rotation = FRotationMatrix::MakeFromXZ(PoseToApply.Target - PoseToApply.Eye, PoseToApply.Up).Rotator();
    Camera->SetActorLocationAndRotation(PoseToApply.Eye, Rotation);
    APlayerCameraManager* Manager = GetWorld()->GetFirstPlayerController()->PlayerCameraManager;
    FMinimalViewInfo View;
    Camera->GetCameraComponent()->GetCameraView(0.0f, View);
    Manager->SetCameraCachePOV(View);
    if (PoseToApply.bCut)
        Manager->SetGameCameraCutThisFrame();

    for (FBenchLod& Group : LodGroups)
    {
        const double Distance = FVector::Distance(PoseToApply.Eye, Group.Origin);
        const int32 Old = Group.Previous;
        int32 Level = 0;
        for (int32 Boundary = 0; Boundary < Group.DistancesCm.Num(); ++Boundary)
        {
            const double Threshold = Group.DistancesCm[Boundary] * (Old > Boundary ? 1.0 - Group.Hysteresis : 1.0);
            if (Distance >= Threshold)
                Level = Boundary + 1;
        }
        const double CullBoundary = Group.CullCm * (Old == Group.Levels.Num() ? 1.0 - Group.Hysteresis : 1.0);
        if (Group.CullCm > 0 && Distance >= CullBoundary)
            Level = Group.Levels.Num();
        if (Level == Old)
            continue;
        Group.Previous = Level;
        const bool bVisible = Group.Levels.IsValidIndex(Level);
        if (bVisible)
            Group.Component->SetStaticMesh(Group.Levels[Level]);
        Group.Component->SetVisibility(bVisible);
    }
}

void ABenchGameMode::Replay(double Elapsed)
{
    const double Time = LoopSeconds > 0 ? FMath::Fmod(Elapsed, LoopSeconds) : 0;
    FBenchPose Result = Keys.Last();
    bool bCut = LastReplayTime >= 0 && Time < LastReplayTime;
    for (const FBenchPose& Key : Keys)
        bCut |= Key.bCut && LastReplayTime < Key.Time && Time >= Key.Time;
    for (int32 Index = 1; Index < Keys.Num(); ++Index)
    {
        const auto& B = Keys[Index];
        if (Time >= B.Time)
            continue;
        const auto& A = Keys[Index - 1];
        const double Fraction = B.bCut ? 0 : FMath::Clamp((Time - A.Time) / (B.Time - A.Time), 0.0, 1.0);
        Result = { Time, FMath::Lerp(A.Eye, B.Eye, Fraction),
            FMath::Lerp(A.Target, B.Target, Fraction), FMath::Lerp(A.Up, B.Up, Fraction) };
        break;
    }
    Result.bCut = bCut;
    LastReplayTime = Time;
    ApplyPose(Result);
}

void ABenchGameMode::SampleFootprint(double Elapsed)
{
    Footprint->SampleTick(Elapsed, [this] { return FPlatformTime::Seconds() - Begin; },
        BenchReadProcessFootprint);
    BenchSampleThermalWindow(ThermalObserver, Elapsed);
}

bool ABenchGameMode::CheckViewport(const FIntPoint& Extent)
{
    ObservedExtent = Extent;
    ObservedPace = BenchGetPace();
    if (!ViewExtension || ViewExtension->ViewExtent != ExpectedExtent ||
        (ViewExtension->ViewAA != AAM_None && ViewExtension->ViewAA != AAM_MSAA) ||
        (ExpectedProfile == TEXT("deferred") && ViewExtension->ViewAA != AAM_None))
    {
        Stop(TEXT("unsupported_scene_view"));
        return false;
    }
    if (ViewExtension->Background && !ViewExtension->Background->bDrawSubmitted.Load())
    {
        Stop(TEXT("aligned_background_draw_unavailable"));
        return false;
    }
    if (Extent != ExpectedExtent || ObservedPace != Pace)
    {
        Stop(Extent != ExpectedExtent ? TEXT("unsupported_viewport_extent") : TEXT("frame_pace_changed"));
        return false;
    }
    return true;
}

void ABenchGameMode::Tick(float DeltaSeconds)
{
    Super::Tick(DeltaSeconds);
    if (!bReady || bStopped)
        return;

    const double Now = FPlatformTime::Seconds();
    if (Footprint && !std::isfinite(Now))
    {
        Footprint->ObserveTick(Now);
        Stop(TEXT("invalid_footprint_clock"));
        return;
    }
    UGameViewportClient* Client = GEngine->GameViewport;
    if (!Client || !Client->Viewport)
        return;
    const FIntPoint Extent = Client->Viewport->GetSizeXY();
    if (WarmupStart < 0.0)
        WarmupStart = Now;
    if (Now - WarmupStart < WarmupSeconds && (!Footprint || Begin < 0))
    {
        if (Checkpoint.IsEmpty())
            Replay(Now - WarmupStart);
        else
            ApplyPose(Checkpoints.FindChecked(Checkpoint));
        return;
    }
    if (!CheckViewport(Extent))
        return;

    if (!Checkpoint.IsEmpty())
    {
        if (bGeometryMask)
            TickGeometryMask(Now);
        else if (!bCheckpointRequested)
            RequestCheckpoint();
        else if (Now - Begin > 5.0)
            Stop(TEXT("checkpoint_timeout"));
        return;
    }
    if (Begin < 0)
    {
        for (FBenchLod& Group : LodGroups)
            Group.Previous = INDEX_NONE;
        LastReplayTime = -1;
        Replay(0);
        Begin = PreviousTick = Now;
        if (Footprint)
            ThermalObserver = BenchStartThermalWindow(Footprint->Duration(), Begin);
        Signpost = BenchBeginInterval(FPaths::GetCleanFilename(OutputDir));
        if (Footprint)
        {
            Footprint->ObserveTick(0.0);
            SampleFootprint(0.0);
        }
        return;
    }

    const double Elapsed = Now - Begin;
    const auto Observation = Footprint ? Footprint->ObserveTick(Elapsed) : BenchFootprint::Tick::Measure;
    if (Observation == BenchFootprint::Tick::InvalidClock)
    {
        Stop(TEXT("invalid_footprint_clock"));
        return;
    }
    if (Elapsed >= Duration)
    {
        if (FrameTimesMs.IsEmpty())
            Stop(TEXT("no_timed_game_ticks"));
        else if (Observation == BenchFootprint::Tick::FinishedLate)
            Stop(TEXT("footprint_measurement_finished_late"));
        else
            Stop(TEXT("measurement_finished"));
        return;
    }
    if (FrameTimesMs.Num() == FrameTimesMs.Max())
    {
        Stop(TEXT("game_thread_tick_buffer_full"));
        return;
    }
    FrameTimesMs.Add((Now - PreviousTick) * 1000.0);
    PreviousTick = Now;
    Replay(Elapsed);
    if (Footprint)
        SampleFootprint(Elapsed);
}

void ABenchGameMode::RequestCheckpoint()
{
    bCheckpointRequested = true;
    Begin = FPlatformTime::Seconds();
    UGameViewportClient::OnScreenshotCaptured().AddUObject(this, &ABenchGameMode::WriteCapture);
    FScreenshotRequest::RequestScreenshot(OutputDir / TEXT("viewport.png"), false, false);
}

bool ABenchGameMode::CheckGeometryMaskScene(bool bRecordState)
{
    // The geometry is static. The existing checkpoint warmup selects visibility and LODs.
    // Capture compares the selected mesh/material, transform, visibility and instance count.
    if (MaskNodes.Num() != Objects || ViewExtension->ViewAA != AAM_MSAA ||
        ViewExtension->OutputFormat != int32(EDisplayOutputFormat::SDR_sRGB) ||
        CVar(TEXT("r.MSAACount")) != 4 || CVar(TEXT("r.MobileHDR")) != 1 ||
        CVar(TEXT("r.HDR.EnableHDROutput")) != 0 || CVar(TEXT("r.VSync")) != 1 ||
        CVar(TEXT("r.ScreenPercentage")) != 100 || CVar(TEXT("r.SecondaryScreenPercentage.GameViewport")) != 100 ||
        CVar(TEXT("r.DynamicRes.OperationMode")) != 0 || CVar(TEXT("r.ScreenshotDelegate")) != 1 ||
        CVarFloat(TEXT("r.TonemapperGamma")) != -1.0f || CVar(TEXT("r.LUT.TonemappingMethod")) != 0 ||
        CVar(TEXT("r.LUT.TonemappingSDRInvEOTF")) != 0 || CVarFloat(TEXT("r.EyeAdaptation.PreExposureOverride")) != 1.0f ||
        (!bRecordState && !ViewExtension->IsMaskViewStable()))
        return false;

    int64 Count = 0;
    for (FBenchMaskNodeState& Node : MaskNodes)
    {
        const auto* Component = Node.Component.Get();
        if (!Component || !Component->IsRegistered())
            return false;
        const auto* ISM = Cast<UInstancedStaticMeshComponent>(Component);
        const int32 InstanceCount = ISM ? ISM->GetInstanceCount() : 0;
        Count += InstanceCount;
        if (bRecordState)
        {
            Node.Mesh = Component->GetStaticMesh();
            Node.Material = Component->GetMaterial(0);
            Node.Transform = Component->GetComponentTransform();
            Node.Instances = InstanceCount;
            Node.bVisible = Component->IsVisible();
        }
        else if (Component->GetStaticMesh() != Node.Mesh.Get() || Component->GetMaterial(0) != Node.Material.Get() ||
            !Component->GetComponentTransform().Equals(Node.Transform) || Node.Instances != InstanceCount ||
            Node.bVisible != Component->IsVisible())
            return false;
    }
    return Count == Instances;
}

void ABenchGameMode::TickGeometryMask(double Now)
{
    const uint32 Generation = MaskFrames.Num() + 1;
    if (Begin < 0.0)
    {
        if (!CheckGeometryMaskScene(true) || !ViewExtension->Background || FScreenshotRequest::IsScreenshotRequested())
        {
            Stop(TEXT("geometry_mask_checkpoint_unavailable"));
            return;
        }
        Begin = Now;
        UGameViewportClient::OnScreenshotCaptured().AddUObject(this, &ABenchGameMode::WriteCapture);
        FScreenshotRequest::OnScreenshotRequestProcessed().AddUObject(this, &ABenchGameMode::GeometryMaskScreenshotProcessed);
        ViewExtension->SetMaskPhase(Generation);
        return;
    }
    if (Now - Begin > 5.0)
    {
        Stop(TEXT("checkpoint_timeout"));
        return;
    }
    if (bMaskReadbackPending || !MaskDrawMatches(ViewExtension->Background->LastMaskDraw.Load(), Generation))
        return;

    if (FScreenshotRequest::IsScreenshotRequested() || !CheckGeometryMaskScene(false))
    {
        Stop(TEXT("geometry_mask_scene_or_request_changed"));
        return;
    }
    bCheckpointRequested = true;
    bMaskReadbackPending = true;
    bMaskCallbackAccepted = false;
    MaskRequestedFrame = GFrameCounter;
    FScreenshotRequest::RequestScreenshot(OutputDir / MaskFilename(Generation), false, false);
}

void ABenchGameMode::GeometryMaskScreenshotProcessed()
{
    if (bStopped)
        return;
    if (!bMaskReadbackPending || !bMaskCallbackAccepted || FScreenshotRequest::IsScreenshotRequested())
    {
        Stop(TEXT("geometry_mask_readback_failed"));
        return;
    }
    bMaskReadbackPending = false;
    if (FPlatformTime::Seconds() - Begin > 5.0)
        Stop(TEXT("checkpoint_timeout"));
    else if (MaskFrames.Num() == UE_ARRAY_COUNT(MaskRoles))
        Stop(TEXT("checkpoint_finished"));
    else
        ViewExtension->SetMaskPhase(MaskFrames.Num() + 1);
}

void ABenchGameMode::WriteCapture(int32 Width, int32 Height, const TArray<FColor>& Pixels)
{
    if (bStopped || !bCheckpointRequested)
        return;
    const uint32 Generation = MaskFrames.Num() + 1;
    uint64 MaskDraw = 0;
    if (bGeometryMask)
    {
        // ProcessScreenShots runs after viewport Draw. ReadPixels enqueues its readback
        // behind the render work and flushes before broadcasting this game-thread callback.
        MaskDraw = ViewExtension->Background->LastMaskDraw.Load();
        if (!bMaskReadbackPending || bMaskCallbackAccepted || Generation > UE_ARRAY_COUNT(MaskRoles) ||
            FScreenshotRequest::GetFilename() != (OutputDir / MaskFilename(Generation)) ||
            !MaskDrawMatchesReadback(MaskDraw, Generation, MaskRequestedFrame, GFrameCounter, MaskLastCapturedFrame) ||
            !CheckGeometryMaskScene(false))
        {
            Stop(TEXT("geometry_mask_capture_not_bound_to_draw"));
            return;
        }
    }
    bCaptureCallbackReceived = true;
    CaptureExtent = FIntPoint(Width, Height);
    if (!CheckViewport(CaptureExtent))
        return;
    if (int64(Width) * Height != Pixels.Num())
    {
        Stop(TEXT("checkpoint_pixel_count_mismatch"));
        return;
    }

    TArray<FColor> Opaque = Pixels;
    for (FColor& Pixel : Opaque)
        Pixel.A = 255;
    TArray64<uint8> PNG;
    const FImageView Image(Opaque.GetData(), Width, Height);
    const FString File = bGeometryMask ? MaskFilename(Generation) : TEXT("viewport.png");
    if (!FImageUtils::CompressImage(PNG, TEXT("PNG"), Image, 0) ||
        !FFileHelper::SaveArrayToFile(PNG, *(OutputDir / File)))
    {
        Stop(TEXT("checkpoint_write_failed"));
        return;
    }
    if (bGeometryMask)
    {
        const FString Digest = BenchSha256(PNG);
        if (Digest.IsEmpty())
        {
            Stop(TEXT("geometry_mask_hash_failed"));
            return;
        }
        MaskLastCapturedFrame = MaskDraw & MaskFrameBits;
        const FLinearColor Clear = ViewExtension->GetClear();
        const auto Frame = MakeShared<FJsonObject>();
        Frame->SetStringField(TEXT("role"), MaskRoles[Generation - 1]);
        Frame->SetStringField(TEXT("file"), File);
        Frame->SetStringField(TEXT("sha256"), Digest);
        Frame->SetNumberField(TEXT("width"), Width);
        Frame->SetNumberField(TEXT("height"), Height);
        Frame->SetNumberField(TEXT("frame_index"), MaskLastCapturedFrame);
        Frame->SetArrayField(TEXT("clear_rgb"), {MakeShared<FJsonValueNumber>(Clear.R),
            MakeShared<FJsonValueNumber>(Clear.G), MakeShared<FJsonValueNumber>(Clear.B)});
        Frame->SetBoolField(TEXT("applied"), true);
        Frame->SetBoolField(TEXT("view_family_post_processing"), (MaskDraw & MaskPostProcessingBit) != 0);
        MaskFrames.Add(MakeShared<FJsonValueObject>(Frame));
        bMaskCallbackAccepted = true;
        return;
    }
    Stop(TEXT("checkpoint_finished"));
}

void ABenchGameMode::Stop(const FString& Status)
{
    if (bStopped)
        return;
    const double End = FPlatformTime::Seconds();
    BenchEndInterval(Signpost);
    const auto Thermal = BenchCloseThermalWindow(ThermalObserver,
        Signpost && Status == TEXT("measurement_finished"), End - Begin);
    bStopped = true;
    SetActorTickEnabled(false);
    if (bGeometryMask)
    {
        UGameViewportClient::OnScreenshotCaptured().RemoveAll(this);
        FScreenshotRequest::OnScreenshotRequestProcessed().RemoveAll(this);
        if (bMaskReadbackPending && FScreenshotRequest::IsScreenshotRequested() &&
            FPaths::GetPath(FScreenshotRequest::GetFilename()) == OutputDir)
            FScreenshotRequest::Reset();
        if (Begin >= 0 && ViewExtension && ViewExtension->Background)
            ViewExtension->SetMaskPhase(0);
        bMaskReadbackPending = false;
    }
    if (OutputDir.IsEmpty())
        return;

    auto Result = MakeShared<FJsonObject>();
    Result->SetStringField(TEXT("schema"), TEXT("unreal-ios-app-telemetry/1"));
    Result->SetStringField(TEXT("status"), Status);
    Result->SetObjectField(TEXT("run"), Run.IsValid() ? Run : MakeShared<FJsonObject>());
    Result->SetStringField(TEXT("session"), FPaths::GetCleanFilename(OutputDir));
    Result->SetStringField(TEXT("checkpoint"), Checkpoint);
    Result->SetNumberField(TEXT("expected_viewport_width_px"), ExpectedExtent.X);
    Result->SetNumberField(TEXT("expected_viewport_height_px"), ExpectedExtent.Y);
    Result->SetNumberField(TEXT("viewport_width_px"), ObservedExtent.X);
    Result->SetNumberField(TEXT("viewport_height_px"), ObservedExtent.Y);
    Result->SetNumberField(TEXT("observed_frame_pace"), ObservedPace);
    Result->SetNumberField(TEXT("requested_frame_pace"), Pace);
    Result->SetBoolField(TEXT("requested_frame_pace_supported"), bRequestedPaceSupported);
    Result->SetBoolField(TEXT("requested_frame_pace_set"), bRequestedPaceSet);
    Result->SetStringField(TEXT("active_device_profile"), UDeviceProfileManager::Get().GetActiveDeviceProfileName());
    Result->SetNumberField(TEXT("mobile_content_scale_factor_cvar"), CVarFloat(TEXT("r.MobileContentScaleFactor")));
    const FBenchNativeDisplay Display = BenchGetNativeDisplay();
    Result->SetNumberField(TEXT("ios_cached_content_scale_request"), Display.ContentScaleRequest);
    Result->SetNumberField(TEXT("ios_native_screen_width_px"), Display.Extent.X);
    Result->SetNumberField(TEXT("ios_native_screen_height_px"), Display.Extent.Y);
    Result->SetNumberField(TEXT("ios_max_screen_refresh_hz"), Display.MaxRefreshRate);
    Result->SetNumberField(TEXT("vsync_cvar"), CVar(TEXT("r.VSync")));
    Result->SetNumberField(TEXT("rhi_sync_interval_cvar"), CVar(TEXT("rhi.SyncInterval")));
    Result->SetNumberField(TEXT("screenshot_delegate_cvar"), CVar(TEXT("r.ScreenshotDelegate")));
    Result->SetBoolField(TEXT("checkpoint_capture_requested"), bCheckpointRequested);
    Result->SetBoolField(TEXT("checkpoint_capture_callback_received"), bCaptureCallbackReceived);
    Result->SetNumberField(TEXT("checkpoint_capture_width_px"), CaptureExtent.X);
    Result->SetNumberField(TEXT("checkpoint_capture_height_px"), CaptureExtent.Y);
    Result->SetNumberField(TEXT("mobile_shading_path_cvar"), ShadingPath);
    Result->SetNumberField(TEXT("engine_mobile_shading_path"), EffectiveShadingPath);
    Result->SetNumberField(TEXT("mobile_aa_cvar"), AntiAliasing);
    Result->SetNumberField(TEXT("msaa_configured_samples"), RequestedSamples);
    Result->SetNumberField(TEXT("engine_default_msaa_samples"), EngineDefaultSamples);
    Result->SetNumberField(TEXT("scene_view_aa"), ViewExtension ? ViewExtension->ViewAA : INDEX_NONE);
    Result->SetNumberField(TEXT("scene_view_output_format"), ViewExtension ? ViewExtension->OutputFormat : INDEX_NONE);
    if (ViewExtension && ViewExtension->Background)
    {
        Result->SetBoolField(TEXT("aligned_background_draw_submitted"), ViewExtension->Background->bDrawSubmitted.Load());
        Result->SetNumberField(TEXT("tonemapper_gamma_cvar"), CVarFloat(TEXT("r.TonemapperGamma")));
        Result->SetNumberField(TEXT("lut_tonemapping_method_cvar"), CVar(TEXT("r.LUT.TonemappingMethod")));
        Result->SetNumberField(TEXT("lut_sdr_eotf_cvar"), CVar(TEXT("r.LUT.TonemappingSDRInvEOTF")));
        Result->SetNumberField(TEXT("pre_exposure_override_cvar"), CVarFloat(TEXT("r.EyeAdaptation.PreExposureOverride")));
    }
    Result->SetNumberField(TEXT("scene_view_unscaled_width_px"), ViewExtension ? ViewExtension->ViewExtent.X : 0);
    Result->SetNumberField(TEXT("scene_view_unscaled_height_px"), ViewExtension ? ViewExtension->ViewExtent.Y : 0);
    Result->SetNumberField(TEXT("mobile_hdr_intermediate_cvar"), CVar(TEXT("r.MobileHDR")));
    Result->SetNumberField(TEXT("hdr_output_cvar"), CVar(TEXT("r.HDR.EnableHDROutput")));
    Result->SetNumberField(TEXT("mobile_forward_local_lights_mode_cvar"), CVar(TEXT("r.Mobile.Forward.EnableLocalLights")));
    Result->SetNumberField(TEXT("local_light_grid_capacity_cvar"), CVar(TEXT("r.Forward.MaxCulledLightsPerCell")));
    Result->SetNumberField(TEXT("mobile_msaa_cvar"), CVar(TEXT("r.MobileMSAA")));
    Result->SetNumberField(TEXT("msaa_cvar"), CVar(TEXT("r.MSAACount")));
    Result->SetNumberField(TEXT("primary_screen_percentage_cvar"), CVar(TEXT("r.ScreenPercentage")));
    Result->SetNumberField(TEXT("secondary_screen_percentage_cvar"), CVar(TEXT("r.SecondaryScreenPercentage.GameViewport")));
    Result->SetNumberField(TEXT("dynamic_resolution_cvar"), CVar(TEXT("r.DynamicRes.OperationMode")));
    Result->SetStringField(TEXT("rhi"), GDynamicRHI ? GDynamicRHI->GetName() : TEXT("unknown"));
    Result->SetNumberField(TEXT("scene_component_nodes"), Objects);
    Result->SetNumberField(TEXT("source_instances"), Instances);
    Result->SetNumberField(TEXT("placed_local_lights"), LocalLights);
    if (bGeometryMask)
    {
        const auto Mask = MakeShared<FJsonObject>();
        Mask->SetStringField(TEXT("protocol"), TEXT("geometry-v2"));
        Mask->SetStringField(TEXT("checkpoint"), Checkpoint);
        Mask->SetArrayField(TEXT("frames"), MaskFrames);
        Mask->SetNumberField(TEXT("output_frame_index"), MaskOutputFrame);
        Mask->SetBoolField(TEXT("rhi_supports_float_rgba_render_target"), GSupportsRenderTargetFormat_PF_FloatRGBA);
        Mask->SetBoolField(TEXT("rhi_supports_shader_framebuffer_fetch"), GSupportsShaderFramebufferFetch);
        Mask->SetBoolField(TEXT("metal_mobile_shader_platform"), IsMetalMobilePlatform(GMaxRHIShaderPlatform));
        Result->SetObjectField(TEXT("geometry_mask"), Mask);
    }
    if (Run.IsValid() && Run->GetStringField(TEXT("scene")) == TEXT("U03") &&
        Run->GetStringField(TEXT("density")) == TEXT("ifc_v1") && GetWorld())
    {
        const auto IfcMeshes = MakeShared<FJsonObject>();
        int64 TotalTriangles = 0;
        int64 TotalVertices = 0;
        int64 TotalIndices = 0;
        for (TActorIterator<AActor> Actor(GetWorld()); Actor; ++Actor)
        {
            const TInlineComponentArray<UStaticMeshComponent*> MeshComponents(*Actor);
            for (const UStaticMeshComponent* Component : MeshComponents)
            {
                const UStaticMesh* StaticMesh = Component->GetStaticMesh();
                if (!Component->IsRegistered() || !StaticMesh || !StaticMesh->GetName().StartsWith(TEXT("SM_")))
                    continue;
                const int32 Triangles = StaticMesh->GetNumTriangles(0);
                const int32 Vertices = StaticMesh->GetNumVertices(0);
                const FStaticMeshRenderData* RenderData = StaticMesh->GetRenderData();
                const int32 Indices = RenderData && RenderData->LODResources.IsValidIndex(0)
                    ? RenderData->LODResources[0].IndexBuffer.GetNumIndices() : 0;
                const auto Counts = MakeShared<FJsonObject>();
                Counts->SetNumberField(TEXT("triangles"), Triangles);
                Counts->SetNumberField(TEXT("render_vertices"), Vertices);
                Counts->SetNumberField(TEXT("indices"), Indices);
                IfcMeshes->SetObjectField(StaticMesh->GetName().RightChop(3), Counts);
                TotalTriangles += Triangles;
                TotalVertices += Vertices;
                TotalIndices += Indices;
            }
        }
        Result->SetObjectField(TEXT("ifc_loaded_meshes"), IfcMeshes);
        Result->SetNumberField(TEXT("ifc_loaded_triangles"), TotalTriangles);
        Result->SetNumberField(TEXT("ifc_loaded_render_vertices"), TotalVertices);
        Result->SetNumberField(TEXT("ifc_loaded_indices"), TotalIndices);
    }
    const double WallInterval = Signpost ? End - Begin : 0.0;
    if (Footprint)
    {
        SetFootprintTime(*Result, TEXT("wall_interval_s"), WallInterval);
        Result->SetObjectField(TEXT("process_footprint"), FootprintReport(*Footprint));
    }
    else
        Result->SetNumberField(TEXT("wall_interval_s"), WallInterval);
    Result->SetNumberField(TEXT("game_thread_intervals"), FrameTimesMs.Num());
    Result->SetBoolField(TEXT("comparative_evidence"), false);
    Result->SetField(TEXT("actual_scene_attachment_extent"), MakeShared<FJsonValueNull>());
    Result->SetField(TEXT("actual_scene_attachment_samples"), MakeShared<FJsonValueNull>());
    Result->SetField(TEXT("presented_frame_count"), MakeShared<FJsonValueNull>());
    if (!FrameTimesMs.IsEmpty())
    {
        FString Csv = TEXT("game_tick_interval_ms\n");
        for (double Value : FrameTimesMs)
            Csv += FString::Printf(TEXT("%.6f\n"), Value);
        if (!FFileHelper::SaveStringToFile(Csv, *(OutputDir / TEXT("game-ticks.csv"))))
            Result->SetStringField(TEXT("status"), TEXT("telemetry_write_failed"));
    }
    if (Footprint)
    {
        if (const int32 Pid = BenchProcessId(); Pid > 0)
            Result->SetNumberField(TEXT("process_pid"), Pid);
        Result->SetBoolField(TEXT("thermal_window_observed"),
            Thermal.Observed && Result->GetStringField(TEXT("status")) == TEXT("measurement_finished"));
        TArray<TSharedPtr<FJsonValue>> States;
        using BenchFootprint::ThermalState;
        const auto AddState = [&](ThermalState State, const TCHAR* Name)
        {
            if (Thermal.States & static_cast<uint8>(State))
                States.Add(MakeShared<FJsonValueString>(Name));
        };
        AddState(ThermalState::Critical, TEXT("critical"));
        AddState(ThermalState::Fair, TEXT("fair"));
        AddState(ThermalState::Nominal, TEXT("nominal"));
        AddState(ThermalState::Serious, TEXT("serious"));
        Result->SetArrayField(TEXT("thermal_states"), States);
    }
    FString Json;
    FJsonSerializer::Serialize(Result, TJsonWriterFactory<>::Create(&Json));
    FFileHelper::SaveStringToFile(Json, *(OutputDir / TEXT("session.json")));
}

#if WITH_DEV_AUTOMATION_TESTS
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FBenchGeometryMaskArgsTest,
    "UnrealMobileBench.GeometryMask.Args", EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FBenchGeometryMaskArgsTest::RunTest(const FString&)
{
    struct FCase { const TCHAR* Args; const TCHAR* Checkpoint; bool bValid; bool bEnabled; };
    const FCase Cases[] = {
        {TEXT(""), TEXT(""), true, false},
        {TEXT("-BenchCheckpoint=CP01"), TEXT("CP01"), true, false},
        {TEXT("-BenchCheckpoint=CP01 -BenchGeometryMaskV2"), TEXT("CP01"), true, true},
        {TEXT("-BenchGeometryMaskV2 -BenchCheckpoint=CP12"), TEXT("CP12"), true, true},
        {TEXT("-BenchGeometryMaskV2 -BenchCheckpoint=CP13"), TEXT("CP13"), false, true},
        {TEXT("-BenchGeometryMaskV2 -BenchCheckpoint=cp01"), TEXT("cp01"), false, true},
        {TEXT("-BenchGeometryMaskV2"), TEXT(""), false, true},
        {TEXT("-BenchGeometryMaskV2"), TEXT("CP01"), false, true},
        {TEXT("-BenchGeometryMaskV2 -BenchCheckpoint=CP01 -BenchCheckpoint=CP01"), TEXT("CP01"), false, true},
        {TEXT("-BenchGeometryMaskV2 -BenchGeometryMaskV2 -BenchCheckpoint=CP01"), TEXT("CP01"), false, true},
        {TEXT("--BenchGeometryMaskV2 -BenchCheckpoint=CP01"), TEXT("CP01"), false, false},
        {TEXT("-BenchGeometryMaskV2=yes -BenchCheckpoint=CP01"), TEXT("CP01"), false, false},
        {TEXT("-BenchGeometryMaskV3 -BenchCheckpoint=CP01"), TEXT("CP01"), false, false},
    };
    for (const FCase& Case : Cases)
    {
        bool bEnabled = false;
        TestEqual(Case.Args, ReadGeometryMaskArgs(Case.Args, bEnabled, Case.Checkpoint), Case.bValid);
        TestEqual(Case.Args, bEnabled, Case.bEnabled);
    }
    return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FBenchGeometryMaskDrawTest,
    "UnrealMobileBench.GeometryMask.Draw", EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FBenchGeometryMaskDrawTest::RunTest(const FString&)
{
    TestEqual(TEXT("First capture"), MaskFilename(1), FString(TEXT("viewport.png")));
    TestEqual(TEXT("Second capture"), MaskFilename(2), FString(TEXT("black.png")));
    TestEqual(TEXT("Third capture"), MaskFilename(3), FString(TEXT("white.png")));
    TestEqual(TEXT("Last capture"), MaskFilename(4), FString(TEXT("restored.png")));
    const uint64 Stable = MaskDrawReceipt(4, 51, 3, true);
    TestFalse(TEXT("Wait for new-generation background"), MaskDrawMatches(MaskDrawReceipt(1, 51, 3, true), 4));
    TestFalse(TEXT("Wait for steady draws"), MaskDrawMatches(MaskDrawReceipt(4, 51, 2, true), 4));
    TestTrue(TEXT("Require a stable matching generation"), MaskDrawMatches(Stable, 4));
    TestFalse(TEXT("Reject old generation even for identical original and restored clear"),
        MaskDrawMatchesReadback(MaskDrawReceipt(1, 51, 3, true), 4, 51, 51, 50));
    TestFalse(TEXT("Reject skipped readback"), MaskDrawMatchesReadback(Stable, 4, 50, 51, 49));
    TestFalse(TEXT("Reject stale callback"), MaskDrawMatchesReadback(Stable, 4, 51, 50, 49));
    TestFalse(TEXT("Reject repeated frame"), MaskDrawMatchesReadback(Stable, 4, 51, 51, 51));
    TestTrue(TEXT("Bind capture to a matching new draw"), MaskDrawMatchesReadback(Stable, 4, 51, 51, 50));
    TestTrue(TEXT("Post-processing state belongs to that draw"), (Stable & MaskPostProcessingBit) != 0);
    TestTrue(TEXT("Disabled post-processing does not change the capture frame"),
        MaskDrawMatchesReadback(MaskDrawReceipt(4, 51, 3, false), 4, 51, 51, 50));
    return true;
}
#endif
