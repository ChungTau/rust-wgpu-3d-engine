#pragma once

#include "Algo/AllOf.h"
#include "BenchPayload.h"
#include "Components/PointLightComponent.h"

namespace BenchLighting
{
    inline bool UsesLambertUnits(const FJsonObject& Manifest)
    {
        const auto& Materials = Manifest.GetArrayField(TEXT("materials"));
        return !Materials.IsEmpty() && Algo::AllOf(Materials, [](const auto& Value)
        {
            return Value->AsObject()->GetStringField(TEXT("shader_model")) == TEXT("lambert");
        });
    }

    // The manifest's Standard shader consumes direct diffuse irradiance
    // without a 1/pi BRDF term. UE mobile Default Lit applies that term.
    inline double DirectIntensity(double Intensity, bool bLambertUnits)
    {
        return bLambertUnits ? Intensity * UE_DOUBLE_PI : Intensity;
    }

    inline void SetLocalPhotometry(UPointLightComponent& Light, const FJsonObject& Spec, bool bLambertUnits)
    {
        const FLinearColor Color = BenchPayload::Color(Spec.GetArrayField(TEXT("color")));
        const double Intensity = Spec.GetNumberField(TEXT("intensity"));
        if (bLambertUnits)
        {
            // The manifest stores local RGB in sRGB. Store the encoded bytes
            // directly; UE decodes them when it computes the proxy's brightness.
            Light.SetLightFColor(Color.ToFColor(false));
            Light.SetUseInverseSquaredFalloff(true);
            // Both point and spot candela paths multiply by 100^2 for the
            // inverse-square distance expressed in centimetres.
            Light.SetIntensityUnits(ELightUnits::Candelas);
        }
        else
        {
            Light.SetLightColor(Color);
        }
        Light.SetIntensity(DirectIntensity(Intensity, bLambertUnits));
        Light.SetAttenuationRadius(100.0 * Spec.GetNumberField(TEXT("range")));
        if (!bLambertUnits)
        {
            Light.bUseInverseSquaredFalloff = false;
            Light.LightFalloffExponent = 2.0f;
        }
    }
}
