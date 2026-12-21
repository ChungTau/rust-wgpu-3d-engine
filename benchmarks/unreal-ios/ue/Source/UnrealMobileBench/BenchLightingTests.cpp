#include "BenchLighting.h"

#if WITH_DEV_AUTOMATION_TESTS

#include "Components/SpotLightComponent.h"
#include "Misc/AutomationTest.h"

namespace
{
    void AddMaterial(FJsonObject& Manifest, const TCHAR* Model)
    {
        TArray<TSharedPtr<FJsonValue>> Materials = Manifest.GetArrayField(TEXT("materials"));
        const auto Material = MakeShared<FJsonObject>();
        Material->SetStringField(TEXT("shader_model"), Model);
        Materials.Add(MakeShared<FJsonValueObject>(Material));
        Manifest.SetArrayField(TEXT("materials"), MoveTemp(Materials));
    }
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FBenchLambertPhotometryTest,
    "UnrealMobileBench.Lighting.LambertPhotometry",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FBenchLambertPhotometryTest::RunTest(const FString&)
{
    FJsonObject Manifest;
    Manifest.SetArrayField(TEXT("materials"), {});
    TestFalse(TEXT("Empty material lists cannot select the conversion"), BenchLighting::UsesLambertUnits(Manifest));

    AddMaterial(Manifest, TEXT("lambert"));
    AddMaterial(Manifest, TEXT("lambert"));
    const TCHAR* Scenes[] = {TEXT("U02"), TEXT("U03"), TEXT("U05"), TEXT("future_lambert_scene")};
    for (const TCHAR* Scene : Scenes)
    {
        for (const TCHAR* Density : {TEXT("1x"), TEXT("dense"), TEXT("different_density")})
        {
            Manifest.SetStringField(TEXT("scene_id"), Scene);
            Manifest.SetStringField(TEXT("density_label"), Density);
            TestTrue(FString::Printf(TEXT("Lambert units for %s/%s"), Scene, Density),
                BenchLighting::UsesLambertUnits(Manifest));
        }
    }
    AddMaterial(Manifest, TEXT("pbr"));
    TestFalse(TEXT("Mixed materials keep their original photometry"), BenchLighting::UsesLambertUnits(Manifest));
    Manifest.SetArrayField(TEXT("materials"), {});
    AddMaterial(Manifest, TEXT("pbr"));
    TestFalse(TEXT("PBR materials keep their original photometry"), BenchLighting::UsesLambertUnits(Manifest));

    Manifest.SetStringField(TEXT("scene_id"), TEXT("U03"));
    Manifest.SetStringField(TEXT("density_label"), TEXT("ifc_v1"));
    Manifest.SetArrayField(TEXT("materials"), {});
    AddMaterial(Manifest, TEXT("unlit"));
    TestFalse(TEXT("The unlit IFC payload keeps its original photometry"), BenchLighting::UsesLambertUnits(Manifest));
    AddMaterial(Manifest, TEXT("lambert"));
    TestFalse(TEXT("A mixed Lambert and unlit payload keeps its original photometry"),
        BenchLighting::UsesLambertUnits(Manifest));

    constexpr double Intensity = 2.0;
    constexpr double Range = 8.0;
    FJsonObject LightSpec;
    LightSpec.SetNumberField(TEXT("intensity"), Intensity);
    LightSpec.SetNumberField(TEXT("range"), Range);
    LightSpec.SetArrayField(TEXT("color"), {MakeShared<FJsonValueNumber>(1.0),
        MakeShared<FJsonValueNumber>(128.0 / 255.0), MakeShared<FJsonValueNumber>(32.0 / 255.0)});

    TestTrue(TEXT("Directional intensity compensates the Lambert BRDF"),
        FMath::IsNearlyEqual(BenchLighting::DirectIntensity(Intensity, true), 6.283185307179586));
    TestEqual(TEXT("Legacy directional intensity is unchanged"), BenchLighting::DirectIntensity(Intensity, false),
        Intensity);

    UPointLightComponent* Lights[] = {NewObject<UPointLightComponent>(), NewObject<USpotLightComponent>()};
    for (UPointLightComponent* Light : Lights)
    {
        Light->SetMobility(EComponentMobility::Movable);
        BenchLighting::SetLocalPhotometry(*Light, LightSpec, true);
        TestTrue(TEXT("Native inverse-square attenuation is active"), Light->bUseInverseSquaredFalloff);
        TestEqual(TEXT("Range is 800 centimetres"), Light->AttenuationRadius, 800.0f);
        const FLinearColor Brightness = Light->GetColoredLightBrightness();
        TestTrue(TEXT("Candela converts to centimetre-based shader units"),
            FMath::IsNearlyEqual(double(Brightness.R), 62831.853071795864, 0.01));
        TestTrue(TEXT("The stored local green channel is decoded from sRGB"),
            FMath::IsNearlyEqual(double(Brightness.G / Brightness.R), 0.2158605001, 1e-6));
        TestTrue(TEXT("The stored local blue channel is decoded from sRGB"),
            FMath::IsNearlyEqual(double(Brightness.B / Brightness.R), 0.0144438436, 1e-6));

        constexpr double Distance = 2.0;
        const double Window = FMath::Square(1.0 - FMath::Square(FMath::Square(Distance / Range)));
        // UE's native inverse-square denominator adds 1 square centimetre.
        const double NativeDiffuse = Brightness.R * Window / (FMath::Square(100.0 * Distance) + 1.0)
            / 3.141592653589793;
        const double ManifestDiffuse = Intensity * Window / FMath::Square(Distance);
        TestTrue(TEXT("At two metres, the diffuse terms differ only by the native distance bias"),
            FMath::IsNearlyEqual(NativeDiffuse / ManifestDiffuse, 40000.0 / 40001.0, 1e-6));
    }

    auto* Legacy = NewObject<UPointLightComponent>();
    Legacy->SetMobility(EComponentMobility::Movable);
    BenchLighting::SetLocalPhotometry(*Legacy, LightSpec, false);
    TestFalse(TEXT("Legacy lights keep polynomial falloff"), Legacy->bUseInverseSquaredFalloff);
    TestEqual(TEXT("Legacy exponent is unchanged"), Legacy->LightFalloffExponent, 2.0f);
    TestEqual(TEXT("Legacy brightness keeps the supplied intensity"), Legacy->GetColoredLightBrightness().R, 2.0f);
    return true;
}

#endif
