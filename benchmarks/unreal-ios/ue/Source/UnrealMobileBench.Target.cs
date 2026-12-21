using UnrealBuildTool;

public class UnrealMobileBenchTarget : TargetRules
{
    public UnrealMobileBenchTarget(TargetInfo Target) : base(Target)
    {
        Type = TargetType.Game;
        DefaultBuildSettings = BuildSettingsVersion.Latest;
        IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
        ExtraModuleNames.Add("UnrealMobileBench");
    }
}
