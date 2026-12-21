#include "BenchImportCommandlet.h"

#include "AssetCompilingManager.h"
#include "AssetRegistry/AssetRegistryModule.h"
#include "BenchPayload.h"
#include "Engine/StaticMesh.h"
#include "Engine/Texture2D.h"
#include "Engine/World.h"
#include "Factories/WorldFactory.h"
#include "Materials/Material.h"
#include "Runtime/Launch/Resources/Version.h"
#include "Materials/MaterialExpressionAppendVector.h"
#include "Materials/MaterialExpressionComponentMask.h"
#include "Materials/MaterialExpressionConstant.h"
#include "Materials/MaterialExpressionConstant4Vector.h"
#include "Materials/MaterialExpressionMultiply.h"
#include "Materials/MaterialExpressionPerInstanceCustomData.h"
#include "Materials/MaterialExpressionTextureSample.h"
#include "Materials/MaterialExpressionVectorParameter.h"
#include "Materials/MaterialExpressionVertexColor.h"
#include "Materials/MaterialExpressionVertexInterpolator.h"
#include "Misc/FileHelper.h"
#include "Misc/PackageName.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "StaticMeshAttributes.h"
#include "StaticMeshResources.h"
#include "UObject/SavePackage.h"
#include "Modules/ModuleManager.h"

IMPLEMENT_MODULE(FDefaultModuleImpl, UnrealMobileBenchEditor)

namespace
{
template <typename T>
T* NewAsset(const TCHAR* Kind, const FString& Id)
{
    const FString Name = FString::Printf(TEXT("%s_%s"), Kind, *Id);
    UPackage* Package = CreatePackage(*(TEXT("/Game/BenchGenerated/") + Name));
    return NewObject<T>(Package, *Name, RF_Public | RF_Standalone);
}

bool SaveAsset(UObject* Asset, const bool bMap = false)
{
    FAssetRegistryModule::AssetCreated(Asset);
    UPackage* Package = Asset->GetOutermost();
    const FString Target = FPackageName::LongPackageNameToFilename(Package->GetName(),
        bMap ? FPackageName::GetMapPackageExtension() : FPackageName::GetAssetPackageExtension());
    FSavePackageArgs Args;
    Args.TopLevelFlags = RF_Public | RF_Standalone;
    return UPackage::SavePackage(Package, Asset, *Target, Args);
}

bool ReadPayload(const FJsonObject& Spec, const FString& Base, uint32 Kind, TArray<uint8>& Out)
{
    return FFileHelper::LoadFileToArray(Out, *(Base / Spec.GetStringField(TEXT("binary_file"))))
        && BenchPayload::Header(Out, Kind);
}

UTexture2D* ImportTexture(const FJsonObject& Spec, const FString& Base)
{
    using namespace BenchPayload;
    TArray<uint8> Data;
    if (!ReadPayload(Spec, Base, 2, Data))
        return nullptr;
    const uint32 Width = U32(&Data[16]);
    const uint32 Height = U32(&Data[20]);
    const uint32 ByteCount = U32(&Data[28]);
    if (Width == 0 || Height == 0 || int64(Width) * Height * 4 != ByteCount || Data.Num() != 32ll + ByteCount)
        return nullptr;

    UTexture2D* Texture = NewAsset<UTexture2D>(TEXT("T"), Spec.GetStringField(TEXT("id")));
    for (uint32 Offset = 32; Offset < Data.Num(); Offset += 4)
        Swap(Data[Offset], Data[Offset + 2]);
    Texture->Source.Init(Width, Height, 1, 1, TSF_BGRA8, &Data[32]);
    Texture->SRGB = Spec.GetBoolField(TEXT("srgb"));
    Texture->NeverStream = true;
    Texture->CompressionSettings = TC_VectorDisplacementmap;
    Texture->MipGenSettings = Spec.GetBoolField(TEXT("mipmaps")) ? TMGS_SimpleAverage : TMGS_NoMipmaps;
    Texture->Filter = Spec.GetStringField(TEXT("filter")) == TEXT("nearest") ? TF_Nearest :
        (Spec.GetBoolField(TEXT("mipmaps")) ? TF_Trilinear : TF_Bilinear);
    const FString Mode = Spec.GetStringField(TEXT("address_mode"));
    Texture->AddressX = Texture->AddressY = Mode == TEXT("clamp") ? TA_Clamp :
        (Mode == TEXT("mirror") ? TA_Mirror : TA_Wrap);
    Texture->PostEditChange();
    return Texture;
}

template <typename T>
T* Expression(UMaterial* Material)
{
    T* Node = NewObject<T>(Material);
    Material->GetExpressionCollection().AddExpression(Node);
    return Node;
}

UMaterialExpression* Constant(UMaterial* Material, const FLinearColor& Value)
{
    auto* Node = Expression<UMaterialExpressionConstant4Vector>(Material);
    Node->Constant = Value;
    return Node;
}

UMaterialExpression* Scalar(UMaterial* Material, double Value)
{
    auto* Node = Expression<UMaterialExpressionConstant>(Material);
    Node->R = Value;
    return Node;
}

UMaterialExpression* Product(UMaterial* Material, UMaterialExpression* A, UMaterialExpression* B, int32 Output = 0)
{
    auto* Node = Expression<UMaterialExpressionMultiply>(Material);
    Node->A.Connect(0, A);
    Node->B.Connect(Output, B);
    return Node;
}

UMaterialExpression* Tint(UMaterial* Material, bool bInstanced)
{
    if (!bInstanced)
    {
        auto* Param = Expression<UMaterialExpressionVectorParameter>(Material);
        Param->ParameterName = TEXT("BenchTint");
        Param->DefaultValue = FLinearColor::White;
        auto* RGBA = Expression<UMaterialExpressionAppendVector>(Material);
        RGBA->A.Connect(0, Param);
        RGBA->B.Connect(4, Param);
        return RGBA;
    }

    UMaterialExpression* Lanes[4];
    for (int32 Channel = 0; Channel < 4; ++Channel)
    {
        auto* Data = Expression<UMaterialExpressionPerInstanceCustomData>(Material);
        Data->DataIndex = Channel;
        Data->ConstDefaultValue = 1.0;
        Lanes[Channel] = Data;
    }

    auto* RG = Expression<UMaterialExpressionAppendVector>(Material);
    RG->A.Connect(0, Lanes[0]);
    RG->B.Connect(0, Lanes[1]);
    auto* BA = Expression<UMaterialExpressionAppendVector>(Material);
    BA->A.Connect(0, Lanes[2]);
    BA->B.Connect(0, Lanes[3]);
    auto* RGBA = Expression<UMaterialExpressionAppendVector>(Material);
    RGBA->A.Connect(0, RG);
    RGBA->B.Connect(0, BA);
    auto* Interpolator = Expression<UMaterialExpressionVertexInterpolator>(Material);
    Interpolator->GetInput(0)->Connect(0, RGBA);
    return Interpolator;
}

UMaterial* ImportMaterial(const FJsonObject& Spec, const FLinearColor& Ambient,
    const TMap<FString, UTexture2D*>& Textures, bool bInstanced)
{
    const FString Id = Spec.GetStringField(TEXT("id"));
    const FString Blend = Spec.GetStringField(TEXT("blend"));
    const FString Model = Spec.GetStringField(TEXT("shader_model"));
    const FString Cull = Spec.GetStringField(TEXT("cull"));
    const bool bUnlit = Model == TEXT("unlit");
    const bool bMask = Blend == TEXT("mask");
    const bool bAlpha = Blend == TEXT("alpha");
    const bool bPbr = Model == TEXT("pbr");
    FString TextureId;
    UTexture2D* Texture = nullptr;
    if (Spec.TryGetStringField(TEXT("texture_id"), TextureId))
    {
        const auto* Found = Textures.Find(TextureId);
        if (!Found)
            return nullptr;
        Texture = *Found;
    }

    UMaterial* Material = NewAsset<UMaterial>(bInstanced ? TEXT("MI") : TEXT("M"), Id);
    Material->SetShadingModel(bUnlit ? MSM_Unlit : MSM_DefaultLit);
    Material->BlendMode = bMask ? BLEND_Masked : (bAlpha ? BLEND_Translucent : BLEND_Opaque);
    Material->TwoSided = Cull == TEXT("none");
    Material->bDisableDepthTest = !Spec.GetBoolField(TEXT("depth_test"));
    if (bInstanced)
    {
#if ENGINE_MAJOR_VERSION == 5 && ENGINE_MINOR_VERSION < 8
        Material->bUsedWithInstancedStaticMeshes = true;
#else
        Material->SetUsageByFlag(MATUSAGE_InstancedStaticMeshes, true);
#endif
    }
    if (bMask)
        Material->OpacityMaskClipValue = Spec.GetNumberField(TEXT("alpha_cutoff"));
    if (bAlpha && !bUnlit)
        Material->TranslucencyLightingMode = TLM_SurfacePerPixelLighting;

    auto* VertexColor = Expression<UMaterialExpressionVertexColor>(Material);
    auto* VertexRGBA = Expression<UMaterialExpressionAppendVector>(Material);
    VertexRGBA->A.Connect(0, VertexColor);
    VertexRGBA->B.Connect(4, VertexColor);
    auto* Color = Product(Material, Constant(Material, BenchPayload::Color(Spec.GetArrayField(TEXT("base_color")))),
        VertexRGBA);
    Color = Product(Material, Color, Tint(Material, bInstanced));
    if (Texture)
    {
        auto* Sample = Expression<UMaterialExpressionTextureSample>(Material);
        Sample->Texture = Texture;
        Sample->SamplerType = Texture->SRGB ? SAMPLERTYPE_Color : SAMPLERTYPE_LinearColor;
        auto* RGBA = Expression<UMaterialExpressionAppendVector>(Material);
        RGBA->A.Connect(0, Sample);
        RGBA->B.Connect(4, Sample);
        Color = Product(Material, Color, RGBA);
    }

    auto* Inputs = Material->GetEditorOnlyData();
    if (bUnlit)
        Inputs->EmissiveColor.Connect(0, Color);
    else
    {
        Inputs->BaseColor.Connect(0, Color);
        Inputs->EmissiveColor.Connect(0, Product(Material, Color, Constant(Material, Ambient)));
        Inputs->Metallic.Connect(0, Scalar(Material, bPbr ? Spec.GetNumberField(TEXT("metallic")) : 0.0));
        Inputs->Roughness.Connect(0, Scalar(Material, bPbr ? Spec.GetNumberField(TEXT("roughness")) : 1.0));
        if (!bPbr)
            Inputs->Specular.Connect(0, Scalar(Material, 0.0));
    }
    if (bMask || bAlpha)
    {
        auto* Mask = NewObject<UMaterialExpressionComponentMask>(Material);
        Material->GetExpressionCollection().AddExpression(Mask);
        Mask->Input.Connect(0, Color);
        Mask->A = true;
        if (bMask)
            Inputs->OpacityMask.Connect(0, Mask);
        else
            Inputs->Opacity.Connect(0, Mask);
    }
    Material->PostEditChange();
    return Material;
}

FVector3f ReadMeshPosition(const uint8* Record)
{
    using namespace BenchPayload;
    return FVector3f(Point(FVector(F32(Record), F32(Record + 4), F32(Record + 8))));
}

FVector3f ReadMeshNormal(const uint8* Record)
{
    using namespace BenchPayload;
    return FVector3f(Basis(FVector(F32(Record + 12), F32(Record + 16), F32(Record + 20)))).GetSafeNormal();
}

bool VerifyIfcMesh(const UStaticMesh& Mesh, const TArray<uint8>& Data, int64 IndexStart,
    uint32 VertexCount, uint32 IndexCount)
{
    using namespace BenchPayload;
    const FString MeshName = Mesh.GetName();
    const FStaticMeshRenderData* RenderData = Mesh.GetRenderData();
    if (!RenderData || RenderData->LODResources.Num() != 1 ||
        Mesh.GetStaticMaterials().Num() != 1 || Mesh.GetMaterialIndex(TEXT("Bench")) != 0)
    {
        UE_LOG(LogTemp, Error, TEXT("%s: expected one IFC LOD and material slot Bench, saw LODs=%d slots=%d Bench=%d"),
            *MeshName, RenderData ? RenderData->LODResources.Num() : 0, Mesh.GetStaticMaterials().Num(),
            Mesh.GetMaterialIndex(TEXT("Bench")));
        return false;
    }
    const FStaticMeshLODResources& Lod = RenderData->LODResources[0];
    const uint32 IndexStride = Lod.IndexBuffer.Is32Bit() ? 4 : 2;
    const bool bSectionOK = Lod.Sections.Num() == 1 && Lod.Sections[0].MaterialIndex == 0 &&
        Lod.Sections[0].FirstIndex == 0 && Lod.Sections[0].NumTriangles == IndexCount / 3;
    if (!bSectionOK || Lod.IndexBuffer.GetNumIndices() != IndexCount ||
        Lod.IndexBuffer.GetIndexDataSize() != int64(IndexCount) * IndexStride)
    {
        UE_LOG(LogTemp, Error, TEXT("%s: IFC section/index mismatch sections=%d slot=%d first=%u triangles=%u indices=%d bytes=%d stride=%u expected_indices=%u"),
            *MeshName, Lod.Sections.Num(), Lod.Sections.IsEmpty() ? INDEX_NONE : Lod.Sections[0].MaterialIndex,
            Lod.Sections.IsEmpty() ? 0 : Lod.Sections[0].FirstIndex, Lod.Sections.IsEmpty() ? 0 : Lod.Sections[0].NumTriangles,
            Lod.IndexBuffer.GetNumIndices(), Lod.IndexBuffer.GetIndexDataSize(), IndexStride, IndexCount);
        return false;
    }

    const auto& Positions = Lod.VertexBuffers.PositionVertexBuffer;
    const auto& BasisAndUV = Lod.VertexBuffers.StaticMeshVertexBuffer;
    const auto& Colors = Lod.VertexBuffers.ColorVertexBuffer;
    // UE 5.9's FStaticMeshBuildVertex view pads its single authored UV channel to MAX_STATIC_TEXCOORDS.
    const uint32 UvChannels = BasisAndUV.GetNumTexCoords();
    if (Positions.GetNumVertices() != VertexCount || BasisAndUV.GetNumVertices() != VertexCount ||
        Colors.GetNumVertices() != VertexCount || (UvChannels != 1 && UvChannels != MAX_STATIC_TEXCOORDS) ||
        BasisAndUV.GetUseHighPrecisionTangentBasis())
    {
        UE_LOG(LogTemp, Error, TEXT("%s: IFC vertex layout mismatch position=%u basis=%u color=%u texcoords=%u high_precision_basis=%d expected_vertices=%u"),
            *MeshName, Positions.GetNumVertices(), BasisAndUV.GetNumVertices(), Colors.GetNumVertices(),
            BasisAndUV.GetNumTexCoords(), BasisAndUV.GetUseHighPrecisionTangentBasis(), VertexCount);
        return false;
    }
    for (uint32 Vertex = 0; Vertex < VertexCount; ++Vertex)
    {
        const uint8* Record = &Data[32 + int64(Vertex) * 48];
        const FVector3f Normal = ReadMeshNormal(Record);
        FVector3f Tangent;
        FVector3f Other;
        Normal.FindBestAxisVectors(Tangent, Other);
        // Compare the same packed tangent basis that the fast-build vertex buffer stores.
        TStaticMeshVertexTangentDatum<FPackedNormal> ExpectedBasis;
        ExpectedBasis.SetTangents(Tangent, FVector3f::CrossProduct(Normal, Tangent).GetSafeNormal(), Normal);
        const FLinearColor Color(F32(Record + 32), F32(Record + 36), F32(Record + 40), F32(Record + 44));
        const bool bPositionMatches = Positions.VertexPosition(Vertex) == ReadMeshPosition(Record);
        const bool bTangentMatches = FVector3f(BasisAndUV.VertexTangentX(Vertex)) == ExpectedBasis.GetTangentX();
        const bool bNormalMatches = !Normal.IsZero() && BasisAndUV.VertexTangentZ(Vertex) == ExpectedBasis.GetTangentZ();
        const bool bUvMatches = BasisAndUV.GetVertexUV(Vertex, 0) == FVector2f(F32(Record + 24), F32(Record + 28));
        const bool bColorMatches = Color == FLinearColor::White && Colors.VertexColor(Vertex) == FColor::White;
        if (!bPositionMatches || !bTangentMatches || !bNormalMatches || !bUvMatches || !bColorMatches)
        {
            UE_LOG(LogTemp, Error, TEXT("%s: IFC vertex %u attribute matches position=%d tangent=%d normal=%d UV=%d color=%d"),
                *MeshName, Vertex, bPositionMatches, bTangentMatches, bNormalMatches, bUvMatches, bColorMatches);
            return false;
        }
        for (uint32 Channel = 1; Channel < UvChannels; ++Channel)
        {
            if (BasisAndUV.GetVertexUV(Vertex, Channel) != FVector2f::ZeroVector)
            {
                UE_LOG(LogTemp, Error, TEXT("%s: IFC vertex %u has nonzero padding in UV channel %u"),
                    *MeshName, Vertex, Channel);
                return false;
            }
        }
    }
    for (uint32 Index = 0; Index < IndexCount; ++Index)
    {
        // Matching IDs, rather than positions alone, also detects duplicated or welded vertices.
        const uint32 Actual = Lod.IndexBuffer.GetIndex(Index);
        const uint32 Expected = U32(&Data[IndexStart + int64(Index) * 4]);
        if (Actual != Expected)
        {
            UE_LOG(LogTemp, Error, TEXT("%s: IFC ordered index %u expected %u saw %u"), *MeshName, Index, Expected, Actual);
            return false;
        }
    }
    return true;
}

UStaticMesh* ImportMesh(const FJsonObject& Spec, const FString& Base, bool bIfc)
{
    using namespace BenchPayload;
    TArray<uint8> Data;
    if (!ReadPayload(Spec, Base, 1, Data))
        return nullptr;
    const uint32 VertexCount = U32(&Data[16]);
    const uint32 IndexCount = U32(&Data[20]);
    const int64 IndexStart = 32 + int64(VertexCount) * 48;
    if (!VertexCount || !IndexCount || IndexCount % 3 != 0 || U32(&Data[24]) != 48
        || Data.Num() != IndexStart + int64(IndexCount) * 4)
        return nullptr;

    FMeshDescription Description;
    FStaticMeshAttributes Attributes(Description);
    Attributes.Register();
    auto Positions = Attributes.GetVertexPositions();
    auto Normals = Attributes.GetVertexInstanceNormals();
    auto Tangents = Attributes.GetVertexInstanceTangents();
    auto Signs = Attributes.GetVertexInstanceBinormalSigns();
    auto UVs = Attributes.GetVertexInstanceUVs();
    auto Colors = Attributes.GetVertexInstanceColors();
    UVs.SetNumChannels(1);
    const FPolygonGroupID Group = Description.CreatePolygonGroup();
    Attributes.GetPolygonGroupMaterialSlotNames()[Group] = TEXT("Bench");
    if (bIfc)
    {
        Description.ReserveNewVertices(VertexCount);
        Description.ReserveNewVertexInstances(VertexCount);
        Description.ReserveNewTriangles(IndexCount / 3);
        Description.ReserveNewPolygons(IndexCount / 3);
    }
    const auto WriteInstanceAttributes = [&](FVertexInstanceID Instance, const uint8* Record)
    {
        const FVector3f Normal = ReadMeshNormal(Record);
        FVector3f Tangent;
        FVector3f Other;
        Normal.FindBestAxisVectors(Tangent, Other);
        Normals[Instance] = Normal;
        Tangents[Instance] = Tangent;
        Signs[Instance] = 1.0f;
        UVs.Set(Instance, 0, FVector2f(F32(Record + 24), F32(Record + 28)));
        Colors[Instance] = FVector4f(F32(Record + 32), F32(Record + 36), F32(Record + 40), F32(Record + 44));
    };
    for (uint32 Index = 0; Index < VertexCount; ++Index)
    {
        const uint8* Record = &Data[32 + Index * 48];
        const FVertexID Vertex = Description.CreateVertex();
        Positions[Vertex] = ReadMeshPosition(Record);
        if (bIfc)
        {
            // IFC supplies a complete per-vertex attribute tuple, including seams as distinct source IDs.
            const FVertexInstanceID Instance = Description.CreateVertexInstance(Vertex);
            if (Vertex.GetValue() != Index || Instance.GetValue() != Index)
                return nullptr;
            WriteInstanceAttributes(Instance, Record);
        }
    }

    for (uint32 Index = 0; Index < IndexCount; Index += 3)
    {
        TArray<FVertexInstanceID, TInlineAllocator<3>> Corners;
        FVector Triangle[3];
        // The basis reflects handedness. Keep the original corner order for UE's clockwise front faces.
        for (uint32 Corner = 0; Corner < 3; ++Corner)
        {
            const uint32 Vertex = U32(&Data[IndexStart + (Index + Corner) * 4]);
            if (Vertex >= VertexCount)
                return nullptr;
            if (bIfc)
            {
                Corners.Add(FVertexInstanceID(Vertex));
                Triangle[Corner] = FVector(Positions[FVertexID(Vertex)]);
            }
            else
            {
                const FVertexInstanceID Instance = Description.CreateVertexInstance(FVertexID(Vertex));
                WriteInstanceAttributes(Instance, &Data[32 + Vertex * 48]);
                Corners.Add(Instance);
            }
        }
        if (bIfc && FVector::CrossProduct(Triangle[1] - Triangle[0], Triangle[2] - Triangle[0]).IsZero())
            return nullptr;
        Description.CreateTriangle(Group, Corners);
    }

    UStaticMesh* Mesh = NewAsset<UStaticMesh>(TEXT("SM"), Spec.GetStringField(TEXT("id")));
    Mesh->GetStaticMaterials().Add(FStaticMaterial(nullptr, TEXT("Bench")));
    auto& BuildSettings = Mesh->AddSourceModel().BuildSettings;
    BuildSettings.bUseFullPrecisionUVs = true;
    BuildSettings.bRecomputeNormals = false;
    BuildSettings.bRecomputeTangents = false;
    BuildSettings.bGenerateLightmapUVs = false;
    UStaticMesh::FBuildMeshDescriptionsParams Params;
    Params.bFastBuild = true;
    Params.bBuildSimpleCollision = false;
    Params.bUseHashAsGuid = true;
    Params.bAllowCpuAccess = bIfc; // Retain CPU indices for the immediate editor verification.
    const TArray<const FMeshDescription*> Descriptions = { &Description };
    if (!Mesh->BuildFromMeshDescriptions(Descriptions, Params))
        return nullptr;
    if (bIfc && !VerifyIfcMesh(*Mesh, Data, IndexStart, VertexCount, IndexCount))
    {
        UE_LOG(LogTemp, Error, TEXT("IFC import changed the LOD0 section, ordered indices or vertex attributes for %s"), *Mesh->GetName());
        return nullptr;
    }
    return Mesh;
}
}

UBenchImportCommandlet::UBenchImportCommandlet()
{
    IsClient = false;
    IsServer = false;
    IsEditor = true;
    LogToConsole = true;
}

int32 UBenchImportCommandlet::Main(const FString& Params)
{
    FString ManifestPath;
    FString Json;
    TSharedPtr<FJsonObject> Manifest;
    if (!FParse::Value(*Params, TEXT("Manifest="), ManifestPath)
        || !FFileHelper::LoadFileToString(Json, *ManifestPath)
        || !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Json), Manifest))
        return 1;
    const FString Base = FPaths::GetPath(ManifestPath);
    const bool bIfc = Manifest->GetStringField(TEXT("scene_id")) == TEXT("U03") &&
        Manifest->GetStringField(TEXT("density_label")) == TEXT("ifc_v1");
    const auto IfcMeshes = MakeShared<FJsonObject>();
    TMap<FString, UTexture2D*> Textures;
    TArray<UObject*> Assets;
    for (const auto& Value : Manifest->GetArrayField(TEXT("textures")))
    {
        const auto& Spec = *Value->AsObject();
        UTexture2D* Texture = ImportTexture(Spec, Base);
        if (!Texture)
            return 2;
        Textures.Add(Spec.GetStringField(TEXT("id")), Texture);
        Assets.Add(Texture);
    }
    const auto& AmbientSpec = *Manifest->GetObjectField(TEXT("lighting"))->GetObjectField(TEXT("ambient"));
    const FLinearColor Ambient = BenchPayload::Color(AmbientSpec.GetArrayField(TEXT("color"))) *
        AmbientSpec.GetNumberField(TEXT("intensity"));
    TSet<FString> InstancedMaterials;
    for (const auto& Value : Manifest->GetArrayField(TEXT("nodes")))
    {
        const auto& Node = *Value->AsObject();
        FString Group;
        if (Node.TryGetStringField(TEXT("instance_group_id"), Group))
            InstancedMaterials.Add(Node.GetStringField(TEXT("material_id")));
    }
    for (const auto& Value : Manifest->GetArrayField(TEXT("materials")))
    {
        const auto& Spec = *Value->AsObject();
        UMaterial* Material = ImportMaterial(Spec, Ambient, Textures, false);
        if (!Material)
            return 3;
        Assets.Add(Material);
        if (InstancedMaterials.Contains(Spec.GetStringField(TEXT("id"))))
            Assets.Add(ImportMaterial(Spec, Ambient, Textures, true));
    }
    for (const auto& Value : Manifest->GetArrayField(TEXT("meshes")))
    {
        const auto& Spec = *Value->AsObject();
        UStaticMesh* Mesh = ImportMesh(Spec, Base, bIfc);
        if (!Mesh)
            return 4;
        Assets.Add(Mesh);
        if (bIfc)
        {
            const auto Counts = MakeShared<FJsonObject>();
            Counts->SetNumberField(TEXT("triangles"), Mesh->GetNumTriangles(0));
            Counts->SetNumberField(TEXT("render_vertices"), Mesh->GetNumVertices(0));
            Counts->SetNumberField(TEXT("indices"), Mesh->GetRenderData()->LODResources[0].IndexBuffer.GetNumIndices());
            IfcMeshes->SetObjectField(Spec.GetStringField(TEXT("id")), Counts);
        }
    }

    FAssetCompilingManager::Get().FinishAllCompilation();
    for (UObject* Asset : Assets)
        if (!Asset || !SaveAsset(Asset))
            return 4;

    UPackage* Package = CreatePackage(TEXT("/Game/BenchGenerated/BenchMain"));
    auto* Factory = NewObject<UWorldFactory>();
    UObject* World = Factory->FactoryCreateNew(UWorld::StaticClass(), Package, TEXT("BenchMain"),
        RF_Public | RF_Standalone, nullptr, GWarn);
    if (!World || !SaveAsset(World, true))
        return 5;
    if (bIfc)
    {
        FString Receipt;
        if (!FJsonSerializer::Serialize(IfcMeshes, TJsonWriterFactory<>::Create(&Receipt)) ||
            !FFileHelper::SaveStringToFile(Receipt, *(FPaths::ProjectSavedDir() / TEXT("BenchIfcImport.json"))))
            return 6;
    }
    return 0;
}
