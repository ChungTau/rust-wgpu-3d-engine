using UnrealBuildTool;

public class UnrealMobileBenchEditor : ModuleRules
{
    public UnrealMobileBenchEditor(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PrivateDependencyModuleNames.AddRange(new[] {
            "Core", "CoreUObject", "Engine", "Json", "UnrealEd", "MeshDescription",
            "StaticMeshDescription", "AssetRegistry", "UnrealMobileBench"
        });
    }
}
