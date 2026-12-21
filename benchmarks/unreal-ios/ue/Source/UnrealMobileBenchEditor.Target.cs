using UnrealBuildTool;

public class UnrealMobileBenchEditorTarget : TargetRules
{
    public UnrealMobileBenchEditorTarget(TargetInfo Target) : base(Target)
    {
        Type = TargetType.Editor;
        DefaultBuildSettings = BuildSettingsVersion.Latest;
        IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
        ExtraModuleNames.AddRange(new[] { "UnrealMobileBench", "UnrealMobileBenchEditor" });
    }
}
