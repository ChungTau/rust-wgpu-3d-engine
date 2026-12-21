#pragma once

#include "Commandlets/Commandlet.h"
#include "BenchImportCommandlet.generated.h"

UCLASS()
class UBenchImportCommandlet : public UCommandlet
{
    GENERATED_BODY()
public:
    UBenchImportCommandlet();
    virtual int32 Main(const FString& Params) override;
};
