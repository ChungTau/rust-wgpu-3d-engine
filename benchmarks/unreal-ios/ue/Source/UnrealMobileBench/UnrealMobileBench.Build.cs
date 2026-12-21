using UnrealBuildTool;

public class UnrealMobileBench : ModuleRules
{
    public UnrealMobileBench(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new[] { "Core", "CoreUObject", "Engine", "Json" });
        PrivateDependencyModuleNames.AddRange(new[] { "ApplicationCore", "ImageCore", "RenderCore", "RHI" });
        if (Target.Platform == UnrealTargetPlatform.IOS)
            PublicFrameworks.Add("UIKit");
    }
}
