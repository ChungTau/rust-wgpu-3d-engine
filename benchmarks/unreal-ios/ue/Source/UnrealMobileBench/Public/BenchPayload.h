#pragma once

#include "CoreMinimal.h"
#include "Dom/JsonObject.h"

namespace BenchPayload
{
    // Canonical RH +Y-up metres -> Unreal LH +Z-up centimetres.
    inline FVector Basis(const FVector& Value) { return FVector(-Value.Z, Value.X, Value.Y); }
    inline FVector Point(const FVector& Value) { return 100.0 * Basis(Value); }

    inline FVector Vector(const TArray<TSharedPtr<FJsonValue>>& Values)
    {
        return FVector(Values[0]->AsNumber(), Values[1]->AsNumber(), Values[2]->AsNumber());
    }

    inline FLinearColor Color(const TArray<TSharedPtr<FJsonValue>>& Values)
    {
        return FLinearColor(Values[0]->AsNumber(), Values[1]->AsNumber(), Values[2]->AsNumber(),
            Values.Num() == 4 ? Values[3]->AsNumber() : 1.0);
    }

    inline FString AssetPath(const TCHAR* Kind, const FString& Id)
    {
        return FString::Printf(TEXT("/Game/BenchGenerated/%s_%s.%s_%s"), Kind, *Id, Kind, *Id);
    }

    inline uint32 U32(const uint8* Data)
    {
        return uint32(Data[0]) | uint32(Data[1]) << 8 | uint32(Data[2]) << 16 | uint32(Data[3]) << 24;
    }

    inline float F32(const uint8* Data)
    {
        const uint32 Bits = U32(Data);
        float Result;
        FMemory::Memcpy(&Result, &Bits, sizeof Result);
        return Result;
    }

    inline bool Header(const TArray<uint8>& Data, uint32 Kind)
    {
        return Data.Num() >= 32 && FMemory::Memcmp(Data.GetData(), "W3DB", 4) == 0
            && U32(&Data[4]) == 1 && U32(&Data[8]) == Kind && U32(&Data[12]) == 0;
    }

    inline FTransform Transform(const double* Cols)
    {
        // Original columns -Z/+X/+Y form the converted X/Y/Z axes respectively.
        const FVector X = -Basis(FVector(Cols[8], Cols[9], Cols[10]));
        const FVector Y = Basis(FVector(Cols[0], Cols[1], Cols[2]));
        const FVector Z = Basis(FVector(Cols[4], Cols[5], Cols[6]));
        const FVector T = Point(FVector(Cols[12], Cols[13], Cols[14]));
        return FTransform(FMatrix(X, Y, Z, T));
    }
}
