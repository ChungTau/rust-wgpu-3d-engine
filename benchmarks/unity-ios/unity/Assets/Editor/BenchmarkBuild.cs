using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEditor.Rendering;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;

namespace WGPU3DBench.Editor
{
    public static class BenchmarkBuild
    {
        private const string SettingsDir = "Assets/Settings";
        private const string ScenesDir = "Assets/Scenes";
        private const string RendererAssetPath = "Assets/Settings/URP-Forward-Renderer.asset";
        private const string PipelineAssetPath = "Assets/Settings/URP-Forward-Pipeline.asset";
        private const string BenchMainScenePath = "Assets/Scenes/BenchMain.unity";
        private const string BenchShellScenePath = "Assets/Scenes/BenchShellS00.unity";

        public static void PrepareProjectAssets()
        {
            PrepareProjectAssetsInternal(useForwardPlus: false);
        }

        public static void BuildBenchmarkIOS()
        {
            ExportIOS(useForwardPlus: false, bundleId: BenchBundleId("com.wgpu3d.bench.phase0.unity"), scenes: new[] { BenchMainScenePath });
        }

        public static void BuildForwardPlusVariant()
        {
            ExportIOS(useForwardPlus: true, bundleId: BenchBundleId("com.wgpu3d.bench.phase0.unity.fplus"), scenes: new[] { BenchMainScenePath });
        }

        // build_unity_ios.py passes each renderer variant's bundle id from the suite spec
        // (unity_renderer.variants) and checks the built app's; the defaults are the spec's.
        private static string BenchBundleId(string fallback)
        {
            string fromSuite = Environment.GetEnvironmentVariable("BENCH_UNITY_BUNDLE_ID");
            return string.IsNullOrEmpty(fromSuite) ? fallback : fromSuite;
        }

        public static void BuildShellS00()
        {
            ExportIOS(useForwardPlus: false, bundleId: "com.wgpu3d.bench.phase0.unity.shell", scenes: new[] { BenchShellScenePath });
        }

        private static void EnsureDir(string assetDir)
        {
            string full = Path.GetFullPath(Path.Combine(Application.dataPath, "..", assetDir));
            Directory.CreateDirectory(full);
        }

        private static void PrepareProjectAssetsInternal(bool useForwardPlus)
        {
            EnsureDir(SettingsDir);
            EnsureDir(ScenesDir);

            // 1. Create or load UniversalRendererData
            var rendererData = AssetDatabase.LoadAssetAtPath<UniversalRendererData>(RendererAssetPath);
            if (rendererData == null)
            {
                rendererData = ScriptableObject.CreateInstance<UniversalRendererData>();
                AssetDatabase.CreateAsset(rendererData, RendererAssetPath);
            }
            var rendererSo = new SerializedObject(rendererData);
            var renderingModeProp = rendererSo.FindProperty("m_RenderingMode");
            if (renderingModeProp != null)
            {
                renderingModeProp.intValue = (int)(useForwardPlus ? RenderingMode.ForwardPlus : RenderingMode.Forward);
            }
            // Only a real change dirties (and re-serializes) the tracked asset.
            if (rendererSo.ApplyModifiedPropertiesWithoutUndo())
            {
                EditorUtility.SetDirty(rendererData);
            }

            // 2. Create or update UniversalRenderPipelineAsset
            var pipelineAsset = AssetDatabase.LoadAssetAtPath<UniversalRenderPipelineAsset>(PipelineAssetPath);
            if (pipelineAsset == null)
            {
                pipelineAsset = UniversalRenderPipelineAsset.Create(rendererData);
                AssetDatabase.CreateAsset(pipelineAsset, PipelineAssetPath);
            }
            var pipeSo = new SerializedObject(pipelineAsset);
            SetBool(pipeSo, "m_SupportsHDR", false);
            SetInt(pipeSo, "m_MSAA", 4);
            SetFloat(pipeSo, "m_RenderScale", 1.0f);
            SetBool(pipeSo, "m_UseSRPBatcher", true);
            SetInt(pipeSo, "m_MainLightRenderingMode", (int)LightRenderingMode.PerPixel);
            SetInt(pipeSo, "m_AdditionalLightsRenderingMode", (int)LightRenderingMode.PerPixel);
            SetInt(pipeSo, "m_AdditionalLightsPerObjectLimit", 8);
            SetBool(pipeSo, "m_MainLightShadowsSupported", false);
            SetBool(pipeSo, "m_AdditionalLightShadowsSupported", false);
            SetBool(pipeSo, "m_SoftShadowsSupported", false);
            SetBool(pipeSo, "m_RequireDepthTexture", false);
            SetBool(pipeSo, "m_RequireOpaqueTexture", false);
            if (pipeSo.ApplyModifiedPropertiesWithoutUndo())
            {
                EditorUtility.SetDirty(pipelineAsset);
            }

            if (GraphicsSettings.defaultRenderPipeline != pipelineAsset)
            {
                GraphicsSettings.defaultRenderPipeline = pipelineAsset;
            }
            if (QualitySettings.renderPipeline != pipelineAsset)
            {
                QualitySettings.renderPipeline = pipelineAsset;
            }

            // 3. Register benchmark shaders in GraphicsSettings AlwaysIncludedShaders
            RegisterAlwaysIncludedShaders(new[] { "WGPU3DBench/Unlit", "WGPU3DBench/Lambert" });

            // 4. BenchMain.unity and BenchShellS00.unity: tracked files, created only if missing and
            // otherwise checked, never re-saved. Re-creating them on every build gave new random
            // fileIDs each time, so every build rewrote both tracked scenes.
            EnsureScene(BenchMainScenePath, CreateMainScene, typeof(BenchRunner));
            EnsureScene(BenchShellScenePath, CreateShellScene, typeof(ShellStartup));

            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();
            Debug.Log($"Unity benchmark project assets prepared (ForwardPlus={useForwardPlus}).");
        }

        private static void RegisterAlwaysIncludedShaders(string[] shaderNames)
        {
            var gfxAssets = AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/GraphicsSettings.asset");
            if (gfxAssets == null || gfxAssets.Length == 0) return;
            var gfxSo = new SerializedObject(gfxAssets[0]);
            var arrProp = gfxSo.FindProperty("m_AlwaysIncludedShaders");
            if (arrProp == null || !arrProp.isArray) return;

            foreach (string shaderName in shaderNames)
            {
                Shader sh = Shader.Find(shaderName);
                if (sh == null)
                {
                    Debug.LogWarning($"Could not find shader to register: {shaderName}");
                    continue;
                }
                bool present = false;
                for (int i = 0; i < arrProp.arraySize; i++)
                {
                    if (arrProp.GetArrayElementAtIndex(i).objectReferenceValue == sh)
                    {
                        present = true;
                        break;
                    }
                }
                if (!present)
                {
                    int idx = arrProp.arraySize;
                    arrProp.InsertArrayElementAtIndex(idx);
                    arrProp.GetArrayElementAtIndex(idx).objectReferenceValue = sh;
                }
            }
            var instStrip = gfxSo.FindProperty("m_InstancingStripping");
            if (instStrip != null) instStrip.intValue = 2; // KeepAll
            var brgStrip = gfxSo.FindProperty("m_BrgStripping");
            if (brgStrip != null) brgStrip.intValue = 2;
            gfxSo.ApplyModifiedPropertiesWithoutUndo();
        }

        // A tracked scene is used as committed: the build checks that it has a "MainCamera" camera and
        // the component that runs the benchmark, and fails otherwise; it does not save it. Only a
        // missing scene is created (and saved once, to be committed).
        private static void EnsureScene(string path, Action create, Type runner)
        {
            if (AssetDatabase.LoadAssetAtPath<SceneAsset>(path) == null)
            {
                create();
                Debug.Log($"Created {path}; commit it (later builds use it as it is).");
                return;
            }
            var scene = EditorSceneManager.OpenScene(path, OpenSceneMode.Single);
            bool hasCamera = false;
            bool hasRunner = false;
            foreach (var root in scene.GetRootGameObjects())
            {
                foreach (var cam in root.GetComponentsInChildren<Camera>(true))
                {
                    hasCamera |= cam.CompareTag("MainCamera");
                }
                hasRunner |= root.GetComponentInChildren(runner, true) != null;
            }
            if (!hasCamera || !hasRunner)
            {
                throw new Exception($"{path} has no MainCamera camera or no {runner.Name}; the build does not rewrite tracked scenes: fix it in the Editor (or delete it to have it re-created) and commit it");
            }
            if (scene.isDirty)
            {
                throw new Exception($"{path} was modified on load (Unity re-serialized it); open and save it once in the Editor and commit it");
            }
        }

        private static void CreateMainScene()
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var camObj = new GameObject("Main Camera") { tag = "MainCamera" };
            var cam = camObj.AddComponent<Camera>();
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = Color.black;
            cam.allowHDR = false;
            cam.allowMSAA = true;
            cam.allowDynamicResolution = false;
            camObj.AddComponent<BenchRunner>();
            EditorSceneManager.SaveScene(scene, BenchMainScenePath);
        }

        private static void CreateShellScene()
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var camObj = new GameObject("Main Camera") { tag = "MainCamera" };
            var cam = camObj.AddComponent<Camera>();
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = Color.black;
            var shellGo = new GameObject("ShellStartup");
            shellGo.AddComponent<ShellStartup>();
            EditorSceneManager.SaveScene(scene, BenchShellScenePath);
        }

        private static void SetBool(SerializedObject so, string propName, bool val)
        {
            var p = so.FindProperty(propName);
            if (p != null) p.boolValue = val;
        }

        private static void SetInt(SerializedObject so, string propName, int val)
        {
            var p = so.FindProperty(propName);
            if (p != null) p.intValue = val;
        }

        private static void SetFloat(SerializedObject so, string propName, float val)
        {
            var p = so.FindProperty(propName);
            if (p != null) p.floatValue = val;
        }

        private static void ExportIOS(bool useForwardPlus, string bundleId, string[] scenes)
        {
            string outDir = Environment.GetEnvironmentVariable("BENCH_UNITY_XCODE_OUT")
                ?? Path.GetFullPath(Path.Combine(Application.dataPath, "../../../../out/unity-ios-phase0/builds/unity-xcode"));
            Directory.CreateDirectory(outDir);

            PrepareProjectAssetsInternal(useForwardPlus);

            // The bundle id (and the Forward+ renderer mode of that variant) differ per export; they
            // are restored afterwards so that ProjectSettings.asset and the tracked renderer asset
            // end as committed (Unity saves changed settings when it quits).
            string previousBundleId = PlayerSettings.GetApplicationIdentifier(NamedBuildTarget.iOS);
            try
            {
                ExportIOSWithSettings(useForwardPlus, bundleId, scenes, outDir);
            }
            finally
            {
                if (PlayerSettings.GetApplicationIdentifier(NamedBuildTarget.iOS) != previousBundleId)
                {
                    PlayerSettings.SetApplicationIdentifier(NamedBuildTarget.iOS, previousBundleId);
                }
                if (useForwardPlus)
                {
                    PrepareProjectAssetsInternal(useForwardPlus: false);
                }
                AssetDatabase.SaveAssets();
            }
        }

        private static void ExportIOSWithSettings(bool useForwardPlus, string bundleId, string[] scenes, string outDir)
        {
            PlayerSettings.SetApplicationIdentifier(NamedBuildTarget.iOS, bundleId);
            PlayerSettings.SetScriptingBackend(NamedBuildTarget.iOS, ScriptingImplementation.IL2CPP);
            PlayerSettings.SetArchitecture(NamedBuildTarget.iOS, 1); // ARM64
            PlayerSettings.iOS.targetOSVersionString = "15.0";
            PlayerSettings.iOS.sdkVersion = iOSSdkVersion.DeviceSDK;
            PlayerSettings.SetUseDefaultGraphicsAPIs(BuildTarget.iOS, false);
            PlayerSettings.SetGraphicsAPIs(BuildTarget.iOS, new[] { GraphicsDeviceType.Metal });
            PlayerSettings.colorSpace = ColorSpace.Linear;
            PlayerSettings.SetManagedStrippingLevel(NamedBuildTarget.iOS, ManagedStrippingLevel.High);
            PlayerSettings.stripEngineCode = true;
            PlayerSettings.defaultInterfaceOrientation = UIOrientation.Portrait;
            PlayerSettings.statusBarHidden = true;
            PlayerSettings.iOS.hideHomeButton = true;
            try { PlayerSettings.SplashScreen.show = false; } catch (Exception ex) { Debug.LogWarning($"Could not disable SplashScreen.show: {ex.Message}"); }

            var psAssets = AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/ProjectSettings.asset");
            if (psAssets != null && psAssets.Length > 0 && psAssets[0] != null)
            {
                var psSo = new SerializedObject(psAssets[0]);
                SetInt(psSo, "adjustIOSFPSUsingThermalState", 0);
                SetInt(psSo, "metalAPIValidation", 0);
                psSo.ApplyModifiedPropertiesWithoutUndo();
            }

            var opts = new BuildPlayerOptions
            {
                scenes = scenes,
                locationPathName = outDir,
                target = BuildTarget.iOS,
                options = BuildOptions.None, // Strictly non-development Release export
            };

            BuildReport report = BuildPipeline.BuildPlayer(opts);
            if (report.summary.result != BuildResult.Succeeded)
            {
                throw new Exception($"Unity iOS build failed: {report.summary.result} (errors={report.summary.totalErrors})");
            }
            Debug.Log($"Unity iOS export succeeded ({(useForwardPlus ? "Forward+" : "Forward")}): {outDir}");
        }
    }

    // Logs the keywords of every fragment variant of the bench lit shader that the build keeps
    // (after URP's stripping, which runs at callbackOrder 0). build_unity_ios.py reads these
    // lines from the export log and fails a Forward+ build that kept no _CLUSTER_LIGHT_LOOP
    // variant, or a Forward build that kept no _ADDITIONAL_LIGHTS one: either app would shade
    // fewer lights than its renderer allows without any error.
    internal sealed class BenchShaderVariantLog : IPreprocessShaders
    {
        internal const string LitShaderName = "WGPU3DBench/Lambert";

        public int callbackOrder => int.MaxValue;

        public void OnProcessShader(Shader shader, ShaderSnippetData snippet, IList<ShaderCompilerData> data)
        {
            if (shader == null || shader.name != LitShaderName || snippet.shaderType != UnityEditor.Rendering.ShaderType.Fragment)
            {
                return;
            }
            foreach (var variant in data)
            {
                var names = new List<string>();
                foreach (var keyword in variant.shaderKeywordSet.GetShaderKeywords())
                {
                    names.Add(keyword.name);
                }
                names.Sort(StringComparer.Ordinal);
                Debug.Log($"W3D-SHADER-VARIANT shader={shader.name} pass={snippet.passName} stage=fragment api={variant.shaderCompilerPlatform} keywords=[{string.Join(" ", names)}]");
            }
        }
    }
}
