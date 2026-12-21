# Rendering architectural scenes

The default renderer uses wgpu forward rendering. This guide covers optional controls for dense static scenes, local lighting and Apple frame pacing. Start with the default settings and change one control at a time. The [Rust API tour](rust-api.md) covers scene setup, and the [Swift integration guide](swift-integration.md) covers UIKit, SwiftUI and C.

## Inspect a recorded frame

Call `Renderer::set_frame_diagnostics_enabled(true)` before encoding and read `Renderer::frame_diagnostics()` after a successful record. Built-in pass records include order, logical resource uses, attachment load/store/resolve operations, encoded draws and dispatches, and staged upload traffic. `FrameDiagnostics::lifetime` gives the first and last recorded use of a resource. Check `passes_complete()` before interpreting totals. Custom work and actual GPU survivors of indirect draws are outside these counts. A timestamp query, a CPU encode duration and a completion observation describe different parts of the frame.

Use `Engine::sample_resource_inventory()` for texture ownership, logical bytes, upload arenas, pipeline counts and sampled peaks. The result carries coverage gaps. Renderer-owned textures, ordinary payloads and streaming reservations have distinct lifetimes. Global and per-device stream ledgers overlap. Logical bytes exclude driver storage and caller-owned resources such as drawables and readbacks. Allocator request bytes measure traffic on the sampled thread. Process physical footprint is a separate system measurement. Sampled peaks can miss work between samples.

## Choose a geometry path

Large, stable scenes can use the renderer's automatic static BVH for main-view frustum queries. The index is eligible from 1,024 nodes. It builds over bounded frame steps and falls back to a full scan while rebuilding or when revisions or resources are stale. Draw order and LOD selection are preserved. Shadow casters are collected independently. Dynamic meshes and materials that require the ordinary path are handled by the existing scan.

For an authored district, `Scene::set_city_cells` accepts a bounded `CityCellGrid` with explicit `CityCellWall` faces. A wall must prove full face coverage with static, opaque, two-sided geometry. The optimization applies to ordinary forward frames using a `Depth32Float` prepass and no custom hooks. Handle `Renderer::city_cell_visibility()` after each frame. Changes to the scene, an unsupported view or a missing rendered wall can restore the full main-view draw list. The cell query does not drop shadow casters.

For a static model with built-in Unlit materials on the Apple host, use [compact static Unlit meshes](swift-integration.md#compact-static-unlit-meshes) to reduce vertex storage. The opt-in packs the ordinary input layout at mesh creation. It requires immutable triangle lists and enforces material and LOD compatibility.

Try the offline HLOD sidecar flow on a generated scene.

```sh
W3D_REQUIRE_GPU=1 cargo run -p engine-render --example city_hlod --locked --offline
```

`CityPlan::compile` groups eligible repeated static meshes and reduces exact planar regions while preserving boundaries and attributes. `CityPlan::stage` checks the authored data against an ordinary scene with CPU copies. Its `CityInstall` drives the appropriate close or distant representation. Restore the installation before editing its instance lists. This sidecar handles provable planar groups. Use authored detail levels for geometry that needs general-purpose simplification.

- The [geometry compiler](geometry-streaming.md#offline-city-geometry) can emit the city sidecar or infer a paged fan when it can prove the required topology and attributes.
- `StreamSession::set_geometry_slab_batching(true)` batches compatible resident pages into shared GPU buffers. The logical page receipts and standalone fallback are preserved. Enable `ClusterOptions::with_slab_compaction(true)` on an indirect cluster mode to request fewer indirect calls for compatible slabs. Limits, placement rejection and unsupported inputs can keep the fixed-slot path. Inspect `ClusterStats` for the selected route and extra buffer cost.
- File-backed streaming can coalesce adjacent demanded geometry payloads under the CPU budget and still checks each page's CRC. `StreamSession::set_geometry_scheduling(GeometryScheduling::DenseFile)` allows a wider ready and upload window when the file and hub limits permit it. Sparse requests and incompatible sources retain the standard window. Inspect `ReadAheadStats` and session scheduling stats when tuning it.
- Set `TextureLimits::mip_reuse` to `MipReuse::CompressedSuffix` in the application's [streaming settings](texture-streaming.md) to reuse a matching compressed suffix on the GPU. New mips still need padded upload grants. Both allocations can remain live during a transition until recorded or submitted work releases its copy and draw references.

## Control renderer-owned resources

`ResourceBudget` provides optional scoped admission and retention caps. Use `Engine::set_resource_budget` and inspect the budget violation when a frame is refused. A limit of zero and an absent limit have different meanings. Streaming has its own hard global and device ledgers even when the renderer has no additional caps. Under pressure, optional caches and unpinned residency can be trimmed. In-flight resources remain charged until the owning queue proves completion.

The ordinary GPU cap is supported on the queue-owning Rust `Engine`, subject to the selected features having a coverage plan. It can refuse combinations with unsupported allocations. The Apple scene painter rejects this cap. An Apple hard deferred-upload cap requires CPU scene copies. Standalone encoding can leave retirements quarantined because the caller may submit later.

`Renderer::set_attachment_idle_budget` retains up to one idle forward attachment set under a logical byte cap. Ordered `Engine` submissions can reuse that set as the surface size or format changes. Unproven submission, custom hooks, pressure and budget limits can bypass retention. Read `attachment_pool_report()` together with frame attachment operations. An attachment that stays within one pass can use transient storage where the device supports it. Depth needed by later passes must be stored. Neither the transient flag nor logical capacity measures tile memory.

## Configure lighting and surface effects

- `ForwardLightingMode::WorldGrid` preserves the default light culling. `ViewCpu` and `ViewGpu` use perspective tiles and logarithmic view-depth slices. `Exhaustive` provides a reference over selected lights. Set the mode with `Engine::set_forward_lighting_mode` or a renderer profile. Read `forward_lighting_report()` for the effective mode and fallback. A mode other than `WorldGrid` selects extended forward lighting. Its feature status is `Implied` if the application omitted the tiled flag. The requested flag mask still reflects the explicit settings. Grid bounds and unsupported projections, devices or shader interfaces can select a conservative path. A GPU grid can reuse its masks only with appropriate submission evidence.
- Opaque alpha masks use the same cutoff in the forward and shadow passes, including when a streamed caster is off camera. `Renderer::set_shadow_reuse(true)` can reuse unchanged complete directional or local layers on the queue-owning `Engine`. `shadow_reuse_report()` shows which layers were recorded or reused. Exposure of a shadow target to caller-owned commands can force full recording until the target changes. The Apple host continues to record shadows without that proof.
- `Scene::set_surface_effects` controls normal-variance specular antialiasing and height fog. `Scene::set_thin_glass` configures a supported PBR material for Fresnel and optional environment refraction. Transparent glass uses the forward path. It samples the environment for refraction and does not trace scene geometry.
- `Scene::project_mesh_decal` clips a projector box against a static opaque receiver with retained CPU geometry. The decal draws with depth testing and sorted alpha. It does not write depth or cast shadows. It keeps its sorted-alpha pipeline during order-independent transparency. A receiver geometry or transform change, an invalid texture, or a frame without depth can suppress the decal. Inspect `mesh_decal_geometry` and `mesh_decal_status`, and remove or reproject through the scene. Instanced, LOD, dynamic and alpha-cut receivers are outside this path.
- The renderer can batch compatible opaque Unlit draws and coalesce visible material edits. The table is enabled by default and selected only when the scene, frame and device qualify. Textures, custom bindings, certain passes and hard budgets can require the ordinary path. A qualifying table-backed material defers its individual uniform and bind group until a draw needs the older layout. Once realised, that binding is retained across path changes. Sample `Renderer::material_uniform_inventory()` for deferred Unlit materials, live individual buffers and separate logical table bytes.
- `Renderer::set_post_process_quality` chooses half-size SSAO with depth-guided upsampling and caps bloom levels. Both settings can change pixels. The scene still enables the underlying effects. Apple can apply explicit profile post settings through the [versioned controls](swift-integration.md#renderer-profiles-and-cadence). Read `post_process_report()` for actual extents, levels and logical bytes. Set exposure with `Scene::set_exposure_stops` and a display-linear lookup strip with `Scene::set_color_grade_lut`. The grade runs with built-in tone mapping on supported outputs. Use a linear RGBA8 or RGBA16Float strip of width N² and height N, with N at most 32. Revalidate the texture handle after updating its contents. Inspect `Renderer::color_grade_report()` for fallback.

### Bake an atlas and local lighting

The CPU reference baker and the checked `BakedAsset` sidecar support UV1 irradiance atlases, spherical-harmonic cell lighting and box-projected reflection probes. Use the generated alley to check the data and preview a lighting state. Run in a directory where the output names are available.

```sh
cargo run -p engine-render --example baked_city --locked --offline -- bake alley.w3dbake
cargo run -p engine-render --example baked_city --locked --offline -- inspect alley.w3dbake
W3D_REQUIRE_GPU=1 cargo run -p engine-render --example baked_city --locked --offline -- render alley.w3dbake alley.png dusk
```

Read the sidecar with `BakedAsset::read` and install it with `Scene::set_baked_lighting_asset`. Register eligible PBR receivers with `Scene::install_baked_receiver`, which validates UV1 mapping and source geometry for atlas receivers. Use `Scene::set_baked_lighting_time` with a `TimeBlend` between the bounded day, dusk and night states. The runtime blends up to two valid local probes and can fall back to global IBL. Read `Renderer::baked_lighting_status` for each material. One sidecar can be active per scene. GPU SH usage is bounded to 64 cells. The probe limit is up to 32, subject to texture-array and memory limits. The hard ordinary GPU budget can refuse active baked lighting. Keep the original mesh and material sources with the sidecar.

## Warm material pipelines

Begin a bounded capture with `Renderer::begin_pipeline_capture`, render representative poses and collect the manifest with `take_pipeline_manifest()`. Mark required poses before likely LODs or other speculative poses. On an equivalent renderer and scene, call `prepare_pipeline_manifest` with a bounded job and cache limit. If initial resource sync stages uploads, flush or discard that batch before normal encoding. First-time sync refuses streaming and certain hard budgets. The manifest stores recipes and shader source in memory. It does not persist driver binaries or precompile feature and compute passes. Warm those separately with representative frames.

Use `set_pipeline_measurement`, `pipeline_creation_counts` and `pipeline_warmup_counts` to distinguish work done during preparation from creation on the first visible frame. Measure cold startup and warm replay separately. The [performance record](performance.md#architectural-rendering-controls) gives the tested workloads.

## Set an Apple cadence

The Apple host's timed tick accepts an optional cadence policy. `Quality60` targets 60 Hz and permits up to two ordinary frames of lead. `Balanced60` targets 60 Hz and limits that lead to one frame. `Saver30` targets 30 Hz with one frame of lead. `OnDemand` handles actual edits and explicit wakes. An idle owning view can pause its display link once its pending work drains. An explicit frame request or scene edit wakes it. The timed policy applies to the matching live surface and layer. A tick from a different layer cannot change it. A legacy owner tick restores process-wide legacy pacing. Late, superseded and coalesced ticks have separate counters. Pauses, backgrounding, detach and surface replacement still obey the host's lifecycle gate.

Fixed cadence keeps the requested target when the host observes low power or thermal interference. Adaptive mode can temporarily choose 30 Hz for low power or serious or critical thermal state. Restoring 60 Hz requires five seconds of consecutive cool observations. Cadence controls scheduling only. Set sample count and the other quality options through a renderer profile.

The host separates tick requests, admissions, submissions, observed commits, completions and present calls. An observed commit counts Metal command buffers and can differ from submitted frame count. A present call requests presentation. The compositor display time is unavailable through this API. Use fixed cadence for comparison captures and retain the power, thermal and display observations. See [timed ticks in Swift and C](swift-integration.md#renderer-profiles-and-cadence) and the [iPhone comparison protocol](../benchmarks/unreal-ios/README.md).
