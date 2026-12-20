# Unity 6.7 LTS (6000.7.0f1) URP Reference Project Settings

This Unity project is configured for fair, production-representative Release benchmarking on iOS:

- **Unity Version**: 6000.7.0f1 (Unity 6.7 LTS)
- **Render Pipeline**: Universal Render Pipeline (URP)
  - Primary Mobile Profile: Forward rendering, SRP Batcher enabled, MSAA 4x, Render Scale 1.0, Dynamic Resolution disabled, Linear Color Space, SDR output (`Allow HDR = false`) matching the Rust SDR baseline.
  - High-Light Variant: Forward+ rendering path for S07 (16/64 lights) and S03/S09 tuning evaluation. The build switches only the rendering path. `URP-Reference-Profile.json` also lists the GPU Resident Drawer (`InstancedDrawing`) for this variant, but the pipeline asset has it disabled.
- **Graphics API**: Metal only (`GraphicsDeviceType.Metal`), automatic APIs disabled.
- **Scripting Backend**: IL2CPP (`ScriptingImplementation.IL2CPP`), ARM64 only (`Android/iOS ARM64`), `Il2CppCodeGeneration.OptimizeSize` / `OptimizeSpeed` benchmarked during tuning before freeze.
- **Stripping & Release Flags**:
  - `Development Build`: false
  - `Script Debugging`: false
  - `Autoconnect Profiler`: false
  - `Deep Profiling`: false
  - `Managed Stripping Level`: High
  - `Strip Engine Code`: true
  - Unused modules excluded from `Packages/manifest.json` (no Physics, Audio, Analytics, Ads, Timeline, XR).
- **On-Demand Rendering**: `OnDemandRendering.renderFrameInterval` throttles idle frames when camera and dynamic scene state are stationary, restoring `renderFrameInterval = 1` immediately upon interaction or scene mutation.

- **Tracked files are inputs, not outputs**: `BenchmarkBuild` creates `Assets/Scenes/BenchMain.unity` and `BenchShellS00.unity` only if they are missing; otherwise it checks them (a `MainCamera` camera and the runner component) and fails rather than re-saving them. It writes the URP assets only when a value really changes, and restores the bundle identifier (and the Forward renderer mode) after each export. `benchmark build unity-ios` hashes every tracked file under `unity/` before and after the export and fails (`unity_export_modified_tracked_files`) if any changed. To change a scene, edit it in the Editor and commit it.
- **Startup clock**: `BenchSignpost.mm` reads the process start (`sysctl(KERN_PROC_PID)`) and records the first present on the render thread (`GL.IssuePluginEvent`); see METHODOLOGY.md section 4.

> **Status**: The first measurement campaign exported and built this project in batch mode (`BenchmarkBuild.BuildBenchmarkIOS`) and measured it on a device as `U0`. Whether a given machine can rebuild it is recorded by `benchmark doctor`. The memory metric was renamed from `peak_resident_mb` to `phys_footprint_peak_mb` after that campaign (same quantity, `task_vm_info.phys_footprint`); this change has not been compiled in Unity yet.
