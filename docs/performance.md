# Performance

This document covers renderer design and measurements on macOS, the iOS simulator and iPhone. Each result applies to its stated revision, workload, hardware and method. Compare a change with a fresh control on the same machine.

For battery comparisons, [import paired whole-device Power Profiler captures](energy.md). Report energy separately from submission counts and frame timing.

## Architectural rendering controls

The optional [architectural rendering controls](mobile-rendering.md) were exercised with offscreen Metal fixtures on Apple M5 Pro. Each comparison below used the named control and workload. The numbers describe the measured operation in those builds.

| Workload | Observed result | Limits |
|---|---|---|
| 100,000 static nodes, 10,000 visible, 96 × 96 | Setter + encode p95 median 985.417 → 162.542 µs with a fixed camera, and 977.020 → 167.729 µs with a moving camera. | Each workload used 10 same-build and 10 paired before/after comparisons with 192 warm-up and 128 measured frames per run. With 1% node edits the paired difference was +51.145 µs, below the 93.875 µs same-build p90 spread. |
| 1,000 visible Unlit material edits per frame, 96 × 96 | The shared table changed setter + encode p95 median from 443.041 to 66.353 µs. Buffer writes were 1,002 → 3 and main draws 1,000 → 1. | Same 10 plus 10 pair and frame counts. With just 24 of 10,000 materials visible, the quieter sparse-edit repeat was within same-build spread despite a slower paired CPU median. |
| Paged near view, 1,179,648 triangles | Slabs reduced direct draws from 2,048 to 64 with six byte-identical 640 × 480 checkpoints. | Both runs peaked at 47,278,784 logical GPU bytes in the global stream ledger. Staging peaks differed. Draw counts alone do not measure load time or footprint. |
| Indirect near view with slabs on, 128 frames per arm, three pairs | Optional compaction reduced 6,144 indirect calls to 256, with 32 extra dispatches and matched images. | Median tracked device GPU peak grew from 48,114,216 to 55,968,576 B. Under the tested placement rejection load both paths kept 24,576 indirect calls. |
| Two-level file-backed geometry | Read-ahead changed 792 physical reads to 72, with 5,760 extra bytes read. In a separate 768-page scheduling comparison, median time to full near detail over three pairs changed from 204.51 to 118.92 ms without slabs and 147.62 to 104.81 ms with slabs. | Time to detail includes loader service and offscreen submission. Tight CPU read pressure in a separate fixture increased read calls and bytes. A cold-start gain remains unverified. |
| 95 × 63 SSAO, 128 × 128 bloom | Half-resolution SSAO used a 48 × 32 estimator and 95 × 63 result, reducing logical work textures from 47,880 to 30,084 B. Limiting bloom from five to two levels reduced 9 passes to 3. | Both quality controls can change pixels. These totals do not measure GPU time. |

### Ordinary Unlit uniform allocation

In a later Apple M5 Pro Metal snapshot, the shared Unlit path deferred individual uniform buffers until needed by a legacy draw. With 24 visible of 10,000 resident materials, 9,976 deferred buffers removed 2,553,856 B of live logical uniform storage and the fixture's pixels matched. The table and uniform inventory tracks renderer-owned capacity. It excludes retired buffers and physical GPU storage.

Seven 96 × 96 allocation controls covered 35,840 warmed frames with 192 warm-up and 128 measured frames per process. Request counts and warmed renderer scratch growth stayed unchanged. Request bytes on the encoding thread, including wgpu, changed from 133,092 to 12,156 B per frame with 24 of 10,000 visible, both static and with 1% edits. With all 1,000 materials visible and edited each frame, bytes fell from 17,268 to 5,172 per frame.

The timing controls used ten same-build pairs and ten before/after pairs per workload. At 96 × 96 the sparse-visible static and edited main-pass p95 paired deltas were +0.396 µs initially and +0.438 µs in the quieter repeat. In the isolated 1208 × 2624 controls, paired CPU setter + encode p95 deltas for static 24-visible, edited 24-visible and 1,000 all-edited were −4.646, −4.250 and −0.104 µs. Main-pass Metal GPU p95 paired deltas were +0.126, +0.063 and −0.021 µs. The larger-resolution static GPU samples varied considerably. These Mac measurements leave GPU equivalence and iPhone performance unresolved.

### Lighting, shadows and warmup

The CPU and GPU view-grid alternatives were compared across 8,192 Metal samples at 640 × 360, covering fixed and moving cameras, 16/64/256 lights, dense lights and both depth prepass settings. Current and next image hashes matched across the tested modes. In moving cases the GPU grid staged 8,208 B, versus 15,360 B at 16/64 or 30,720 B at 256 lights for CPU masks. Warm static cases staged no grid bytes. Dispatch cost and real mobile timing still need matched evidence.

A static shadow fixture recorded three directional and seven local layers on its first frame and zero on the next unchanged frame with reuse on. Output bytes matched. The result depends on ordered Engine submission and a valid content snapshot. The Apple scene painter still redraws those layers. In a separate warmup fixture, the cold path created two material pipelines. Preparing the manifest created those two pipelines earlier and the first warmed frame created zero, with identical same-depth output. That observation measures when work occurred.

Separate allocation instrumentation sampled 35,840 warm frames over seven ordinary workloads in an intermediate integration build. Engine scratch growth was zero after warmup. The encoding thread still made allocator requests, including wgpu. A fixed direct paged diagnostic with 128 sampled frames per arm saw requested bytes of 1,731,037 → 1,141,965 per frame after paged pin and receipt scratch changes. The reduction varied by workload and did not meet a 60% goal across all cases. This metric counts requested bytes. Measure live allocation size and process footprint separately. Independent build and trim changes can affect them.

### Resident indirect table reuse during camera motion

On an Apple M5 Pro with Metal, two before/after Release runs used a two-placement resident cut with 512 unique pages and 6,144 indirect slots. Each process warmed for 192 frames and measured 128. Table hits changed from 0/128 to 128/128 and cluster staging from 295,296 to 256 bytes per measured frame. Median heap request bytes fell about 21.1% in both comparisons. CPU render p95 changed from 1.551 to 1.277 ms and from 1.418 to 1.303 ms, with 0.133 ms of variation between the original runs. Four checkpoint PNGs matched byte for byte. The churn control had no hits. Its initial CPU p95 rose 2.4% and two alternating repeats changed by −0.2% and +0.7%. These are Mac allocation and encoding observations. Full GPU span and device throughput were outside the measurement.

### Static Unlit on a physical iPhone

The retained same-app IFC diagnostic used 23 meshes (2,414,066 vertices and 5,209,155 indices). The 48- to 12-byte stride reduced logical submitted geometry from 136,711,788 to 49,805,412 bytes (−63.57%), including the identical 32-bit index bytes. In three paired fresh launches on one iPhone, the median sampled process peak changed from 377.27 to 197.74 MiB. The median paired reduction was 179.53 MiB (47.59%) and the paired reductions ranged from 47.22% to 47.59%. This measures whole-process physical footprint on the all-resident, fixed 4× MSAA workload. The accounting cannot assign the difference to individual driver or GPU allocations. See the [retained IFC footprint measurements](../benchmarks/unreal-ios/README.md#retained-ifc-footprint-measurements) for the independent historical Rust/Unreal comparison and sampling controls.

The [signed checkpoint evidence](../benchmarks/unreal-ios/README.md#device-checkpoint-results) includes passing IFC views and one lit U03/1x recook pose. Both full lit U03 gates failed. The post-hoc endpoint analysis left ten views unresolved. The [controlled trace workflow](../benchmarks/unreal-ios/README.md#verify-a-controlled-ifc-trace-offline) completed a matched physical iPhone diagnostic with private records. The verification covers the recorded replay window. Per-frame CPU timing, sustained performance, parity and energy remain outside its scope.

## Fixed-scene comparisons

Build [the offscreen benchmark](../crates/engine-render/examples/fixed_scene_bench/main.rs) once per revision in a separate Cargo target directory. Keep each executable and its source fingerprint. With `CARGO_TARGET_DIR` already set to a checkout-specific directory, run the following from the repository root.

```sh
export CARGO_NET_OFFLINE=true W3D_REQUIRE_GPU=1
export W3D_SOURCE_FINGERPRINT="$(tools/build/source-fingerprint.sh)"
cargo build --release --locked --offline -p engine-render --example fixed_scene_bench
python3 -B tools/perf/pair.py --a "$CARGO_TARGET_DIR/release/examples/fixed_scene_bench" \
    --out out/aa-materials --pairs 10 -- --scene materials --count 1000 --dirty 1
```

Create `out` first if needed. The [comparison tool](../tools/perf/pair.py) alternates the order of two fresh processes per pair. Omit `--b` to measure noise with the same executable. For A/B, pass `--b PATH` before the separator and use a new output directory. Keep the scene arguments and hardware fixed. Check image hashes, effective features, sample counts and the absolute paired differences alongside relative differences. The default workload warms up for 192 frames and records 128 frames.

`setter_encode_ns` includes scene edits and encoding. `encode_ns` covers encoding alone. The blocking flush, submission and wait run separately. Use `--allocations` in a separate run to count Rust allocation requests on the encoding thread, including wgpu. `--gpu-timing` requests a timestamp pair for each main-pass span. The span can include depth and occlusion work. It excludes passes outside the timestamp boundaries. Missing queries give no hardware timing.

For the Apple host, the iOS demo accepts `--fixed-scene` at a requested 60 Hz with the camera and animation fixed. Use [the simulator runner](../tools/ci/ios-fixed-scene.py) with a booted iOS simulator, the built simulator app and its XCFramework stamp. It checks the installed executable and engine fingerprints. It requires 192 warm-up presentations, at least 256 further presentations and a drain with no work in flight. CPU percentiles cover the final 128 presented frames. The public GPU values are provisional because the ABI exposes neither the accepted sample count nor the split between Metal timestamps and handler intervals. Use the simulator to check behaviour. Measure device power separately.

Use `--scene materials --count 10000 --visible 24 --dirty 1` to draw 24 materials while keeping 10,000 resident. Compare 0%, 1%, 10% and 100% edits. Add `--churn drawn` or `--churn unused` to replace material slots in the selected group. The setter interval includes rebinding drawn nodes. `--scene nodes --count 10000 --visible 24` tests frustum culling. `--scene instances --count 10000` draws one instanced node. Compare a static view, `--moving-camera` and `--dirty 1` instance tint changes. Check both replay checksums for a changing view. Raw samples include staged and flushed bytes, buffer and texture write counts, and separate setter and encoder counters with `--allocations`.

Use `--staggered` at 1% or 10% to vary which unused material slots are edited each frame. With `--reveal`, the last two warm-up frames change every material. The first subsequent frame adds the previously absent nodes and draws all materials. Its timings, upload counters and image checksum are recorded separately from the steady-state samples and the replay. Readback runs outside the timed intervals.

Use `--scene occlusion --occlusion --count 10000 --occlusion-visibility heavily-hidden --occlusion-batches short` to measure many GPU-culled batches. Counts of 1,000, 10,000 and 100,000 all add one occluder. Compare `almost-all-visible` with `heavily-hidden` and `single` with `short`, which uses up to 32 instances per batch. Capture `--occlusion-counts` separately to read the GPU's tested, two depth-pass and main-pass visible counts from one extra frame. The capture verifies that the image matches the last measured frame.

Use `--scene shadows --shadows --local-shadows --count 4 --shadow-receiver half --size 512x512` to measure shadowed Lambert shading and add `--pbr` for PBR. The `all-lit`, `half` and `back-facing` receiver layouts vary the normals with identical geometry and casters. `half` alternates normal directions in a checkerboard. Use either shadow flag on its own to isolate that shadow pass.

### Occlusion and shadow filtering on Apple M5 Pro

Each workload used ten alternating A/A pairs to measure variation and ten A/B pairs to compare release executables. Each run warmed up for 192 frames and timed the next 128. All 600 runs returned Metal timestamps, identical final image checksums within each workload and matching draw and upload counters. The two changes were measured separately.

**Occlusion.** Across seven 192×192 scenes with 1,000 to 100,000 instances, the paired GPU p95 differences stayed within the A/A absolute difference p90. The timestamp span begins at the first depth prepass, after the first culling dispatch. In a separate allocator run with 10,000 instances and an occluder, reusing the culling bind group saved a median of 16 allocations, two reallocations and 2,532 requested bytes per encode on the calling thread, including wgpu. This held for both a mostly visible single batch and heavily occluded short batches. Explicit readback still reported 9,799 and 501 visible instances respectively out of 10,001 tested.

**Shadows.** With a 512×512 receiver, one directional shadow map and four local lights, the change skips texture filtering for lights facing away from the shading normal. The table gives the medians of paired differences in main-pass GPU p95. Fully lit results stayed within A/A variation. Whole-frame latency and energy use need separate measurements.

| Shader | Fully lit | Half facing away | All facing away |
|---|---:|---:|---:|
| Lambert | +0.6 µs (+0.3%) | −44.7 µs (−24.7%) | −125.6 µs (−69.4%) |
| PBR | +1.9 µs (+0.9%) | −46.0 µs (−23.9%) | −123.0 µs (−65.5%) |

A separate image comparison of 12 frames with directional and local shadows at 1× and 4× MSAA found identical values for all 294,912 RGBA channels.

## Design decisions

**Transient MSAA and depth attachments.** The multisampled colour texture and the depth texture are created with `TRANSIENT_ATTACHMENT` usage and are never stored: the MSAA colour is resolved into the target and stored as `Discard`, and depth is cleared and discarded. On tile-based GPUs (Apple, mobile) such attachments can live in tile memory and cost no bandwidth. They are allocated once and reallocated only when the target size, formats or sample count change. The depth prepass and ambient occlusion are the exceptions: with either, depth is stored for the main pass (and, for ambient occlusion, sampled), so the depth texture is an ordinary one. If a device rejects a multisampled format, the sample count steps down (8, 4, 2, 1).

**One instance buffer.** The renderer writes matrices and tints in sorted draw order to one vertex buffer. The buffer grows geometrically when a frame needs more space. For one live node with one main-pass draw of at least 1,024 instances and no directional shadows, local shadows or occlusion culling, the renderer can reuse the records after a successful encode and a committed upload batch. Camera changes still update frame globals. Node edits, mutable access, a different allocation or unsettled deferred writes require a full write. Each renderer tracks its own copy.

**Warm-frame storage.** The draw list, batch list, light selection, local shadow data and upload arena keep their capacity across frames. The renderer uses fixed arrays for attachments. A frame without staged hooks can pass one command buffer directly to the engine or Apple host. The public multi-command API still returns an owned vector. `Renderer::scratch_growth_events()` counts growth in tracked buffers. Temporary allocations can occur without changing that counter. Use allocation tests for individual CPU stages and a separate measurement for the full encode path.

**Material updates.** Each renderer tracks revisions by resource type. Editing parameters through a validated setter can skip unrelated tables. When the parameter length and binding dependencies still match, the renderer stages the new bytes into the existing uniform buffer, keeps its bind groups and pipelines, and checks depth-prepass eligibility again. Structural changes, raw bind groups and recovery take the full validation path.

**Frustum culling.** Before a node becomes a draw item, its mesh's bounds, transformed by the node's transform, are tested against the six planes of the camera's view volume (`engine_core::Frustum`); a node entirely outside is skipped and counted in `RenderStats::nodes_culled`. The test is conservative (a box that only grazes the volume near an edge or corner is drawn), so culling never changes a pixel. It applies only where the bounds are known to be right: nodes drawn with a built-in shader, not instanced, whose mesh is `MeshUsage::Static`. Custom shaders can place vertices anywhere, instanced nodes would need the union of every instance, and dynamic meshes change vertices without updating their bounds, so those are always drawn. `RenderSettings::frustum_culling` (on by default) and `Node::cull` turn it off.

**Sorting and batching.** Visible nodes become draw items. Opaque items are sorted by pipeline, then material, then mesh, to minimise state changes. Blended items follow, sorted back to front by the distance to the centre of their bounds (the node's origin where the bounds are not used, as above). Neighbours with the same pipeline, material and mesh are merged into one instanced draw call, so the draw-call count depends on the number of distinct (pipeline, material, mesh) combinations, not on the number of nodes. In the benchmark below, 1 000 static nodes become 24 draw calls. The sort runs on compact keys: only the bits of the sort key that differ within the frame, plus the item's position, packed into 64 or 128 bits and radix-sorted over the bytes that vary; the 48-byte items are then moved once. The order is exactly that of a comparison sort by (key, immediates, submission order), and the sort buffers are reused across frames (`Renderer::scratch_growth_events` counts their growth).

**Shadow casters are written once.** A caster's instance record is written to the frame's instance buffer once, however many cascades or local shadow layers draw it; each layer draws runs of those shared records, grouped by pipeline and mesh. Casters are ordered so that cascade masks, which are nested, stay together: directional shadows need no more draw calls than before. Local shadow layers (cube faces and spot lights, whose masks are not nested) may need more: at most one draw per distinct set of layers its casters are drawn into, per pipeline and mesh.

**Opaque pipelines carry no blend state.** `BlendMode::Opaque` creates pipelines without a blend state, because on tile-based GPUs any blend state, even "replace", disables hidden-surface removal. Blended modes are drawn after opaque draws with depth writes off.

**Depth prepass (optional).** With `RenderSettings::depth_prepass`, opaque nodes with built-in shaders and no alpha cutoff are drawn depth-only first, with depth-only variants of their pipelines and the main pass's batches; the main pass loads that depth and shades only the front surface of each pixel. Tile-based GPUs already remove hidden opaque fragments within a tile, so the gain there is smaller than on desktop GPUs, while the geometry is processed twice and the depth buffer is no longer memoryless. It is off by default; the benchmark measures it on the 16-light PBR scene, where shading is the cost.

**Screen-space ambient occlusion (optional).** Two full-resolution fullscreen passes between the prepass and the main pass: 21 depth loads per pixel for the occlusion and 16 texel loads for the blur, into two `Rg16Float` textures (8 bytes per pixel). The material shaders read one texel per fragment.

**Pipeline cache.** Pipelines are cached per shader, mesh layout, render state, bind-group-2 layout and target (formats and sample count). Each material also caches its pipeline per mesh layout and target, so the per-node lookup in the steady state is a short linear scan, not a hash. A pipeline that fails to build is cached as failed and reported once, not every frame.

**New pipelines are compiled in parallel.** A frame that meets pipelines the cache lacks (in practice the first frame, and the first after new materials or passes) first walks the scene to collect their keys, then compiles them together on up to 4 threads (`min(available_parallelism, 4)`, the encoding thread included) before it walks the scene again to build the draws; built-in passes needed for the first time (tone mapping, bloom, ambient occlusion, occlusion culling) create their pipelines on threads of their own at the same time. Entries, statistics and errors (each reported once, in node order) are the same as compiling one by one. Metal compiles shaders in a separate service process, so these threads mostly wait for it; how far it scales depends on the machine (on an M5 Pro, about 2.7x for 4 shaders and 3.8x for 8). The two sets of threads do not share a cap (up to 7 threads on a frame that creates both), because a shared cap of 4 made the first frame with every pass about 15% slower on the M5 Pro. The helper threads are a small pool the renderer keeps (started on first need, reused, stopped with the renderer), because wgpu keeps error-scope state for every thread that ever compiled, so a new thread per batch would grow it for the device's life; handing a batch to a parked thread costs microseconds, not a thread start, so two new pipelines are enough to use them. Warm frames walk the scene once and wake no thread. `Renderer::set_compile_threads(1)` (hidden, for hosts) compiles everything on the calling thread; `Renderer::set_compile_thread_setup` runs a function first on each compile thread, which the Apple host uses to give them the render thread's QoS.

**Deferred uploads without copies.** `Renderer::encode` stages writes. Mesh, texture and storage-buffer bytes are not copied: the upload queue holds reference-counted handles to the scene's CPU copies until the flush. Partial updates (`update_mesh_vertices`, `update_buffer`) write the combined dirty range when the GPU mirror matches its base revision. A lagging mirror can require a full vertex or storage-buffer upload. Per-frame data (frame globals, instance records, hook writes) goes into one arena whose capacity is reused. See [resource-lifecycle.md](resource-lifecycle.md).

**On-demand rendering.** In `RenderMode::OnDemand`, an unchanged scene with no pending request makes `Engine::render_frame` return before touching the GPU: no acquire, no encode, no submit. This is the largest saving for static or interaction-driven content, because the frame costs nothing instead of a few hundred microseconds. The Apple host has the same mode, where an idle scene acquires no drawable and commits nothing; it is the Swift package's default render mode. In the host's continuous mode a scene change requests no frame of its own: the next display-link tick's frame draws every change made since the previous one, so changes between ticks no longer add frames (before, an iPhone 18 Pro ticking at 30 Hz presented 1.85 to 2.03 frames per tick while a scene was edited; now 1.00). If ticks stop, a change is drawn after at most 50 ms (one and a half tick periods for steady ticks slower than 30 Hz).

**Desktop idle work.** Visible examples can opt into idle or overlay ticks. Blocked windows cancel those deadlines and preserve pending work. Windowed scripts keep one 15-second progress watchdog. Transient visible surface failures retry after a short delay. On macOS Metal, the `on-demand-rendering --idle-check --frames 12` example submitted no frames in each of two 12-tick idle periods and submitted once for the intervening change. This checks submission behaviour only. Power measurements require a separate device trace.

**Mipmaps are generated on the CPU, at texture creation.** `add_texture` builds the full chain on the calling thread (box filter, sRGB images filtered in linear space), so the first frame that uses a texture only uploads. The cost moves to creation time (see the 1024x1024 row below); create textures off the render path, and pass `mipmaps: false` if you do not need them.

**Static library size.** The XCFramework's archives are built with fat LTO and one codegen unit (`tools/build/build-xcframework.sh --release`, which uses the shipping `dist-*` profile of the root `Cargo.toml`; the script's `default_profile` names it and `--help` prints it). The script builds the static library alone (`cargo rustc --crate-type staticlib`), because with `engine-ffi`'s second crate type, `rlib`, Cargo silently drops a profile's LTO, and it fails if LTO did not take effect. Opt-level `"z"` on the per-frame code costs too much CPU (encode and submit 1.5 to 2.9 times slower), while naga, which only runs when shader modules are created, can be size-optimised at no per-frame cost. The archives are not stripped; apps link with `-dead_strip` (Xcode's Release default) and strip their executable. The shipping profile is `dist-naga-z`; measured sizes and the choice are [below](#performance-work-december-2026).

**Shader guidance.** Avoid module-scope `var<private>` in WGSL: some backends copy it per invocation. The engine's source records it as a measured hazard on Metal; `engine_render::shader::contains_private_var` detects it, and lookup tables belong in `const` declarations. No numbers about this are published here.

**Plain local-light loop.** The built-in lit shaders (`standard.wgsl`, `pbr.wgsl`) have one general light loop: it scans the light bits of the fragment's [light grid](#light-culling-grid) cell and multiplies each light by `local_light_shadow`. In frames with at most 16 lights (`frame.local_light_count.y` is 0) and without local shadow layers (`frame.local_shadow_params.w` is 0), which is the default, the lights are those of `frame.local_lights` and every shadow factor is 1, so the shaders take a plain loop over those lights instead (counted without the grid, a scan of one 32-bit word of the cell's bits with it), with the same maths in the same order; `tests/gpu_light_loop.rs` checks that every combination draws the same pixels as the general loop. The branch depends only on the frame uniform, so it is uniform across every draw and needs no pipeline variants. On an iPhone 18 Pro it took the 4-light scene S09 of the Unity comparison from 2.66 to 1.90 ms of GPU time per frame (experimental build of the same change, `--metal-trace`, 5 runs); on the M5 Pro, an S09-like headless scene (2 400 instanced Lambert objects over a ground, 4 ranged point lights, 1206 × 2622, MSAA 4) went from 0.599 to 0.448 ms of main-pass GPU time (−25%), its PBR version from 0.809 to 0.669 ms (−17%), and the general loop, still taken with tiled lighting or local shadows, is unchanged (0.601 and 0.808 ms with the plain loop switched off). Pipeline specialisation (WGSL `override` constants per pipeline) would drop the unused loop from the compiled shader as well, at the price of up to four lit pipelines per material and new pipelines, compiled mid-session, whenever a frame turns tiled lighting or local shadows on; it is not done.

**Lights skipped beyond their range.** In both light loops the lit shaders first test whether the fragment is beyond a ranged light's range (`beyond_light_range`: squared distance against the range grown by 0.1%, about six operations) and skip the light before its falloff, cone, BRDF and shadow lookup if so. Beyond the range the window clamp(1 − (d / range)⁴, 0, 1)² is exactly 0, so the light's whole contribution was exactly 0 already and no pixel changes; the 0.1% covers rounding of `distance / range` under the Metal compiler's fast maths. Unbounded lights are never skipped. The test is per fragment, so it diverges within a SIMD group only along a range's edge, where the group runs the light for all its fragments. What it saves depends on how many lights miss each fragment and on the light's cost: on the M5 Pro, in an S07-like scene (24 × 24 ground, 25 pillars, 16 point lights of range 6.5, 1206 × 2622, MSAA 4) main-pass GPU time went from 0.513 to 0.471 ms for Lambert (−8%) and from 0.939 to 0.627 ms for PBR (−33%), with range 3 from 0.488 to 0.394 ms and 0.890 to 0.458 ms; with every light reaching every pixel (range 100) it costs 0.513 → 0.603 ms (+18%) and 0.939 → 0.999 ms (+6%), and in the S09-like scene above it is neutral for Lambert (0.448 → 0.451 ms) and saves 9% for PBR (0.670 → 0.613 ms). On the iPhone 18 Pro (benchmark suite, Lambert, GPU busy per frame, 3 runs each) S07-16 went from 4.73 to 4.24 ms (−10%), S07-64 from 7.57 to 7.46 ms (within noise) and S09 from 1.51 to 1.40 ms (−7.5%, against earlier baseline runs). A skipped Lambert light still costs about two thirds of a shaded one there (0.016 against 0.024 ms per light): most of a cheap light's cost is the loop iteration and its uniform loads, not its maths. Unrolling the plain loop by two lights (same order, same maths) took a further 7% off the Lambert case in a measurement and is not done; culling lights per region of the world ([the light grid](#light-culling-grid), which came later) is the way to stop paying per light at all.

**Local light selection.** The renderer orders lights by distance and breaks ties by scene slot. With more than twice the light limit in view, it partitions the candidates and sorts only the selected prefix. Both paths preserve the order used to accumulate light and select shadows.

**Light culling grid.** For scenes that benefit from a grid, the CPU marks which ranged lights can reach each cell of a world-space grid over the lights' spheres (64 × 64 columns and 64 slabs, one bit per light) and uploads it as a small texture; each fragment loops only over the lights of its column and slab (see [rust-api.md](rust-api.md#light-culling) and [below](#light-culling-grid)). It needs no depth prepass or GPU pass. Changes to the selected positions, ranges or order invalidate the grid. A camera move can therefore change the mask even with stationary lights. The renderer keeps the mask storage for reuse until trimmed. With `RenderSettings::tiled_lighting`, up to 256 lights are shaded instead of 16 (see [rust-api.md](rust-api.md#tiled-lighting)); without it the grid still culls the first 16. Unbounded lights are in every cell.

**Order-independent transparency (optional, Apple GPUs).** With `RenderSettings::order_independent_transparency`, blended draws of the built-in shaders no longer need sorting (see [rust-api.md](rust-api.md#order-independent-transparency-experimental-apple-gpus)). They are grouped by state and merged like opaque draws, which cuts their draw calls (983 to 25 for the benchmark's 1 000 translucent nodes) and the CPU time to encode them. On the GPU it adds two memoryless colour targets to the main pass, which cost tile memory and no bandwidth, and one full-screen composite. Each translucent fragment writes three targets instead of one. Measure both ways with the benchmark's rows.

**Occlusion culling (optional).** With `RenderSettings::occlusion_culling`, two compute passes test every eligible instance against the view and a depth pyramid of the prepass (see [rust-api.md](rust-api.md#occlusion-culling)). The cost is fixed per frame: two dispatches over the instances, a pyramid build of about a third of the target's pixels at half resolution, a second prepass phase and the CPU work of rewriting the batches' indirect arguments (and, when the batch layout changes, each instance's batch index). It pays when much of the geometry is hidden behind other opaque geometry; in an open scene it is overhead. Measure both ways with the benchmark's rows.

**Levels of detail.** Each frame, every node with a `Lod` gets a level from its distance to the camera (one bounds lookup and a few comparisons per node), shared by the main pass and the shadow passes, so a coarse level also makes its shadows cheaper and the cull distance removes the node from both. Different levels of one mesh are different meshes, so nodes at different levels do not batch together. Nodes without levels cost nothing extra.

**Culling and draw cost.** CPU frustum culling covers the nodes described above. Optional occlusion culling covers static meshes in the depth prepass. For other objects, applications can use `Node::visible` and the camera and bounds helpers. The renderer selects node detail on the CPU, binds materials per batch and records draws on one thread.

**[GPU-driven drawing](gpu-driven-rendering.md).** For supported paged geometry, a compute pass can reject individual meshlets before the main pass. A rejected meshlet still has an indirect command with zero instances. This can reduce vertex work while increasing command count. Check the cost of table uploads, compute and command recording against direct rendering before choosing a minimum slot count for `Auto`.

**Paged geometry.** The [geometry streaming guide](geometry-streaming.md#how-the-renderer-chooses-detail) describes how to give a static mesh a coarse starting level and refine it after the parent has been drawn. Each page has its own vertex and index ranges in a GPU buffer. Placements can share those bytes. Each visible placement still issues draws for the selected pages in each eligible pass. At full detail the extra buffer bindings and draws can cost more than a single ordinary mesh. Keep a conventional pack for comparison.

### Static mesh range culling

`Renderer::set_static_range_draw_cap(Option<NonZeroUsize>)` is a Rust-only control, disabled by default. During upload, the renderer builds bounds for consecutive 256-triangle chunks in the original index buffer. In the direct main colour pass it can skip chunks whose bounds lie entirely outside the camera frustum. The remaining index ranges keep their original order. This can reduce the number of triangles submitted while adding draw calls.

The cap reserves one draw for each unchanged batch in the sorted main-colour mesh list, before material-table batching. Eligible batches share the remaining slots. Adjacent visible chunks share a draw. If the plan would use too many slots, it draws across the smallest gaps first. If the cap cannot also fit one draw per eligible batch with visible chunks, the renderer uses the original draws, which may exceed the cap. Fullscreen draws and other passes are outside this budget.

With at most 64 original mesh batches, the renderer can reuse one successful plan when the candidate batch positions and mesh bounds resources, view-projection matrix, frustum planes and cap match exactly. Above 64 original batches the renderer plans each frame. The batch threshold governs plan reuse and is independent of the configured draw cap.

Eligible meshes have static usage and at least 1,024 indexed triangles in a triangle list. They use the standard vertex layout or, with the built-in Unlit shader, one of the compact layouts produced by `StaticUnlitMesh`. Those compact layouts have position alone or position with UV0, colour, or both, at strides of 12, 20, 28 and 36 bytes respectively. The node must have frustum culling enabled, an identity transform, and no instancing or LOD. Its batch must use a built-in public shader with colour writes enabled, with no blending, immediate parameters or Unlit table batching. The frame must have a camera frustum and use the direct path without a depth prepass, GPU occlusion culling, order-independent transparency, directional or local shadow passes, visibility-buffer passes or an attached streaming session.

Enable the control before the first upload when using CPU resource release. Meshes whose CPU data was already released without chunk bounds use their original draws.

In one offscreen Metal test on a Mac with M5 Pro at 1208 × 2624 with 4× MSAA, the standard-layout scene produced byte-identical images with culling off and with a cap of 128. At a fixed view the submitted triangles fell from 1,727,394 to 1,033,947 as draws rose from 21 to 128. Median GPU main-pass time fell from 793 to 574 µs while CPU encode time rose from 20 to 30 µs. On a moving camera path, GPU main-pass time fell from 786 to 569 µs and CPU encode rose from 20 to 84 µs. CPU frame wall time, including encoding and submission, rose from 37 to 46 µs in the fixed view and from 36 to 100 µs during motion. GPU timestamps cover the main pass only.

## Measured results

### Unlit material bindings on Metal

A built-in Unlit draw needs its parameters, the base texture and a sampler in the fragment stage. The renderer uses a private layout with those three bindings when the material uses the regular Unlit module without a storage or raw binding group. This includes a filtered streaming preview that uses that module. The public material layout still has four texture and sampler pairs. Custom shaders, raw groups, storage buffers and other cooked shader variants keep their existing layouts.

Sampling the CPU on Apple M5 Pro showed both the baseline and the earlier rendering build spending most of their encoding time in command finalization. Binding work accounted for about two thirds of the samples there. This identifies a cost shared by both builds. The samples could not isolate the cause of the earlier 22 µs increase.

The target workload changes all 1,000 visible Unlit colors before each frame. Every measured frame still issues 1,000 draws, 1,002 buffer writes and 114,896 upload bytes at 96 × 96 with one sample per pixel. Each comparison uses ten same-build pairs and ten alternating version pairs with 192 warm-up frames and 128 measured frames per process. The table gives medians of per-process p95 times for setters and CPU encoding in microseconds. The paired differences and percentages are calculated separately. The last column is the 90th percentile of the absolute paired differences between two runs of the reference build.

These CPU results compare the first rendering build (`df2e66de782d`) with the private layout (`7644851a3f5b`) on Apple M5 Pro using Rust 1.100.1. The six workloads matched the final image, the next image where applicable and the work counters across 240 launches and 30,720 measured frames.

| Unlit scene | Previous p95 | Smaller layout p95 | Paired change | Change | Same-build spread |
|---|---:|---:|---:|---:|---:|
| 1,000 colors changed every frame | 549.3 | 431.0 | −117.9 | −21.5% | 55.5 |
| Same edits with camera motion | 563.5 | 433.2 | −125.9 | −22.6% | 33.6 |
| Same edits with 4× MSAA | 569.4 | 439.4 | −133.4 | −23.5% | 389.6 |
| Replace 10% of visible materials each frame | 916.7 | 759.5 | −152.5 | −16.7% | 97.7 |
| 127 colors changed every frame | 82.5 | 63.0 | −18.7 | −22.8% | 4.4 |
| Steady frames after revealing 976 more materials | 524.6 | 387.4 | −143.4 | −27.2% | 78.7 |

The 4× MSAA improvement stayed within same-build variation. For the 1,000 color updates at one sample per pixel, the GPU main pass and the time from flushing uploads through waiting for completion also stayed within variation. The first frame that expanded the visible set from 24 to 1,000 at 192 × 192 matched its reference image and took 117.3 µs less CPU time in the paired median (same-build spread 112.4 µs).

Separate runs with allocation counting enabled covered 80 launches and 10,240 frames. Both builds averaged 33 allocations, 17 reallocations and 262,056 requested bytes per frame on the encoding thread in both the visible and post-reveal workloads. The setters made no allocation requests. These counts include wgpu and exclude driver memory.

The first comparison of the private layout against the previous rendering build saved 115.6 µs in the visible-material workload, but the same-build spread was 374.4 µs. Against `947d70a` it saved 119.8 µs (21.8%) with a spread of 75.3 µs. Both comparisons ran faster in all ten pairs.

A separate experiment cached a render bundle for stable draws. Adding it to the smaller layout saved another 59.0 µs in the visible-material workload, within 404.6 µs of same-build variation. When the visible set grew from 24 to 1,000, the next frame spent 72.1 µs more on the CPU in the paired median (19.8%, higher in all ten pairs, same-build spread 18.0 µs). The renderer keeps the smaller layout and records fresh commands each frame.

#### Integrated build against the main branch

The [verified build](verification.md#unlit-material-bindings-on-metal-2026-12-20) (`f14b4e340c70`) includes the regression tests and API documentation for the layout measured above. In seven fixed scenes against `947d70a`, streaming and visibility rendering stayed disabled. None of the 21 comparisons crossed both slowdown thresholds of 3% and the same-build spread. The table shows the 1,000 visible color updates, in microseconds.

| Metric | Main p95 | Integrated p95 | Paired change | Change | Same-build spread |
|---|---:|---:|---:|---:|---:|
| Setters and encoding | 540.9 | 435.2 | −102.6 | −19.0% | 79.6 |
| Encoding alone | 535.1 | 427.5 | −103.0 | −19.3% | 75.7 |
| GPU main pass | 245.6 | 245.7 | +0.3 | +0.1% | 35.6 |
| Flush, submit and wait | 5,844.0 | 5,866.3 | −93.5 | −1.6% | 559.8 |

The two CPU rows overlap. Both were faster in all ten pairs. With the same 1,000 draws and no color edits, setter and encode p95 fell by 121.2 µs (24.2%, same-build spread 26.6 µs). The evidence supports a CPU encoding improvement. GPU time, completion time and battery use require separate evidence.

### Visibility shading on Metal

**Start with forward shading.** With one layer, visibility shading added GPU work on both draw paths. Even with 64 layers and GPU culling at 640 × 480, a shorter GPU color pass came with higher CPU cost and a longer batch. GPU color p95 fell by 24.6% in paired runs. CPU render p95 rose by 72.2% and elapsed time per frame rose by 68.9%.

The [visibility example](../README.md#try-the-visibility-buffer) draws two opaque PBR pages with a shared base-color texture. The one-layer test uses six draw slots. The 64-layer test uses 258. Two slots are offscreen in each case. The forward and visibility runs kept the same view, mesh detail, mip zero and single sample per pixel. The indirect comparisons used GPU selection on both sides.

The Apple M5 Pro runs used ten pairs of forward launches to estimate variation, followed by ten forward and visibility pairs in alternating order. Each process warmed up for 192 frames and timed 128. Changes are medians of the paired differences or percentages. Noise is the 90th percentile of the absolute difference in percent between two forward runs. Times are in microseconds. Forward and visibility times are medians across launches. Because the changes are paired, subtracting two time columns can give a different number.

#### CPU time per render call

Only successful render calls contribute to these samples. CPU p95 increased in all eight cases. Six increases exceeded same-build variation.

| Size | Layers | Draw | Forward p95 | Visibility p95 | p50 Δ | p95 Δ | p95 Δ % | Noise |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 96 × 72 | 1 | Direct | 145.1 | 148.9 | +48.8 | +13.3 | +10.4% | 25.0% |
| 96 × 72 | 1 | Indirect | 215.4 | 252.8 | +48.8 | +36.1 | +17.1% | 29.5% |
| 96 × 72 | 64 | Direct | 156.8 | 231.1 | +110.8 | +73.3 | +46.7% | 25.2% |
| 96 × 72 | 64 | Indirect | 171.9 | 296.6 | +120.9 | +123.8 | +72.2% | 14.0% |
| 640 × 480 | 1 | Direct | 137.5 | 256.1 | +42.2 | +122.2 | +84.3% | 11.9% |
| 640 × 480 | 1 | Indirect | 227.6 | 311.2 | +35.1 | +77.9 | +32.8% | 16.9% |
| 640 × 480 | 64 | Direct | 167.6 | 231.5 | +97.5 | +68.1 | +38.9% | 28.6% |
| 640 × 480 | 64 | Indirect | 163.8 | 284.8 | +102.2 | +118.5 | +72.2% | 14.3% |

#### Encoding, submission and batch completion

Encoding and submission are parts of the same render call. Their p95 values can come from different frames. The two completion columns give median wall time per frame through the final GPU wait, including retries, host waits and checks on each accepted frame. The noise column applies to completion. Encoding p95 rose beyond its own same-build variation in all eight cases.

| Size | Layers | Draw | Encode p95 Δ | Submit p95 Δ | Forward completion | Visibility completion | Completion Δ % | Noise |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 96 × 72 | 1 | Direct | +41.9 | −0.9 | 407.4 | 227.6 | −41.9% | 12.1% |
| 96 × 72 | 1 | Indirect | +31.0 | +20.1 | 395.6 | 291.1 | −24.2% | 26.1% |
| 96 × 72 | 64 | Direct | +93.8 | +27.0 | 307.4 | 205.0 | −23.7% | 56.4% |
| 96 × 72 | 64 | Indirect | +94.1 | +38.2 | 142.1 | 263.0 | +89.3% | 20.5% |
| 640 × 480 | 1 | Direct | +46.7 | +14.2 | 398.4 | 396.0 | +0.9% | 18.2% |
| 640 × 480 | 1 | Indirect | +38.4 | +8.9 | 406.0 | 383.9 | −5.6% | 11.9% |
| 640 × 480 | 64 | Direct | +81.2 | +27.5 | 409.5 | 205.7 | −41.0% | 39.7% |
| 640 × 480 | 64 | Indirect | +70.0 | +43.6 | 145.2 | 246.8 | +68.9% | 19.7% |

#### GPU color pass and CPU preparation

A separate instrumented release build measured 640 × 480. It used the same warmup, batch length and pairing, with one timestamp pair per accepted frame. Each pair was matched to its frame, attempt and output generation. The batch resolved the queries once after completion. The forward interval spans the main color pass. The visibility interval runs from the start of the ID pass through the end of shading. Both exclude selection compute, setup, upload and presentation. CPU preparation includes the projection checks and resources for the selected path. Preparation is part of encoding. The CPU columns below cover this preparation step only.

| Layers | Draw | Visibility CPU p50 | Forward CPU p95 | Visibility CPU p95 | GPU p50 Δ | Forward GPU p95 | Visibility GPU p95 | GPU p95 Δ % | GPU noise |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Direct | 36.6 | 0.1 | 46.1 | +51.1 | 107.8 | 205.9 | +90.7% | 37.3% |
| 1 | Indirect | 30.2 | 0.1 | 37.2 | +43.2 | 74.2 | 199.3 | +167.7% | 75.4% |
| 64 | Direct | 71.8 | 0.1 | 85.0 | −74.0 | 175.7 | 88.0 | −47.3% | 58.6% |
| 64 | Indirect | 66.6 | 0.1 | 83.0 | −35.3 | 89.8 | 70.9 | −24.6% | 6.1% |

For 64 layers with indirect draws, the median elapsed time for 128 frames rose from 18.59 to 31.59 ms. The final GPU wait rose from 0.24 to 0.34 ms. Most of the increase occurred before the final wait. Profile CPU preparation and command recording first.

The 64-layer direct comparison had high same-build variation. The color p95 reduction of 47.3% was smaller than the 58.6% noise estimate. For indirect drawing the reduction of 24.6% exceeded the 6.1% noise estimate. The forward preparation step was so short that 682 of 15,360 host samples rounded to zero. Those samples remain in the results. None of the GPU intervals used the rolling timer's previous value.

#### Memory and traffic

At 640 × 480, one set of ID and depth attachments used 3,686,400 logical bytes. Writing and reading both once accounts for 7,372,800 bytes per frame. The per-frame table and sequential index uploads together grew from 1,080 to 46,440 bytes as the layer count increased. These counts do not measure external memory bandwidth or device energy. Each triangle also needs three separate vertex invocations to preserve its identity. The CPU checks projected triangles before it knows which slots will be culled.

For 64 layers at 640 × 480 the median peak GPU reservation was 29,869,856 bytes for direct visibility and 18,719,136 bytes for indirect visibility. The respective forward peaks were 7,136 and 137,496 bytes. These are streaming budget totals across work in flight. They exclude the rest of the renderer and driver. After completion, the two shading paths held the same GPU bytes for a given draw mode. The visibility run retained 536 extra CPU bytes for projection checks. See the [control results](verification.md#visibility-measurements-and-ordinary-controls) for idle behavior and the cost of the default path.

### GPU-driven drawing on Metal

**Keep direct drawing as the starting point.** The benefit of GPU culling depended on how much work it could reject. In two full-detail views with 1,179,648 triangles, the GPU path took longer even with cached draw tables. In the changing-camera and changing-identity tests, the batch completed sooner while the CPU spent more time encoding commands.

These measurements used an Apple M5 Pro at 640 × 480 with the [cluster example](gpu-driven-rendering.md#compare-the-costs). Both arms used CPU requests for missing detail. Each row covers ten pairs of direct runs for noise and ten alternating direct/indirect pairs for comparison. Each process warmed up for 192 frames and timed 128. CPU time covers a successful render call. Completion time is elapsed time for the entire measured batch through the final GPU wait, divided by 128. It includes workload updates, any skipped attempts and host waits. It is a throughput measure. It cannot isolate time spent executing GPU commands.

Times are in microseconds. Changes are medians of paired differences or percentages. Noise is the 90th percentile of the absolute paired percentage difference between two direct runs. The two completion columns give medians of the run averages.

| View | CPU p50 Δ | CPU p95 Δ | CPU p95 Δ % | CPU noise | Direct completion | Indirect completion | Completion Δ % | Completion noise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Small mixed scene | +38.6 | +89.9 | +64.1% | 25.5% | 420.7 | 417.1 | −2.7% | 12.0% |
| 128 pages | +680.2 | +670.0 | +443.9% | 21.1% | 768.5 | 901.0 | +16.5% | 3.4% |
| 1,024 pages | +750.3 | +774.7 | +143.7% | 6.4% | 796.1 | 1,238.8 | +55.1% | 7.1% |
| Moving camera | +41.9 | −5.0 | −3.2% | 14.5% | 438.8 | 211.3 | −52.3% | 7.5% |
| Changing placement IDs | +42.3 | +4.4 | +3.1% | 20.7% | 397.7 | 196.1 | −50.3% | 26.4% |
| 75% culled | +117.7 | +75.8 | +53.3% | 33.5% | 400.8 | 183.8 | −52.3% | 40.4% |
| 95% culled | +112.8 | +76.9 | +54.8% | 25.6% | 342.8 | 184.7 | −45.1% | 52.0% |
| 99% culled | +116.0 | +67.8 | +45.0% | 17.9% | 378.7 | 191.5 | −49.5% | 12.7% |

Encoding p95 increased beyond same-build variation in all eight tests. For the two large models, the extra encoding time was 636 and 737 µs. At full detail the renderer issued 5,504 and 6,144 indirect commands plus the remaining direct draws. Even a rejected slot still needs an indirect command. Check [the actual draw and argument counts](verification.md#cluster-commands-and-rejection) before choosing this mode.

The moving camera and changing placement tests each used 16 placements per node, with 75% offscreen. Changing the last placement's key each frame invalidated the cached table. The three fixed rejection controls used 400 resident slots. At 95% rejection, same-build variation was larger than the observed completion improvement. None of these runs measured device energy.

### Geometry residency and draw cost on Metal

For the [three-level stress fixture](geometry-streaming.md#build-and-check-an-example), a view of the roots needed 5,144,576 bytes of vertex and index buffers. At full detail the active pages used 29,491,200 bytes. Retaining their coarser ancestors brought total geometry residency to 45,973,504 bytes. These figures exclude textures and other renderer resources.

The [matched full-detail images](verification.md#geometry-image-and-depth-controls) illustrate the draw cost. Ordinary instancing took two main-pass draws. Splitting the same triangles into 128 pages took 256 draws. With authored subdivisions, the finest selection spanned 1,024 active pages and took 2,048 draws. The geometry and placement counts were the same. Choose the paged path when loading a smaller starting level or controlling which parts arrive matters enough to justify that cost.

#### When paging costs more

In a separate two-level test on Apple M5 Pro, the ordinary pack contained just the level needed for each view. The paged pack contained both levels. The final images matched byte for byte at 640 × 480. A close view drew coarse pages first and kept the ancestors resident after refinement. The ordinary pack could draw the final mesh immediately after loading it.

| View | Pack | Final triangles | Main draws | First draw (ms) | View settled (ms) | CPU p50 / p95 (µs) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| Far | Ordinary | 131,072 | 2 | 10.18 | 20.66 | 41 / 112 | 46.96 |
| Far | Paged | 131,072 | 512 | 32.74 | 40.45 | 166 / 205 | 54.53 |
| Close | Ordinary | 393,216 | 2 | 20.85 | 34.24 | 34 / 75 | 60.72 |
| Close | Paged | 393,216 | 1,024 | 32.53 | 142.64 | 264 / 320 | 73.59 |

These are medians over ten independent runs per side, in alternating order. The clock starts when the example opens its source after device setup. First draw means the first nonempty submission. The CPU columns cover 128 frames after 192 warmup frames. Peak RSS covers the whole process. See the [paired checks](verification.md#geometry-playback-comparisons) for methodology and variation.

Use an ordinary pack when the full asset fits and most placements need the same detail. In the close view, the ordinary pack read 8,736,105 bytes in 24 requests. The paged pack read 21,328,255 bytes in 792 requests. Paging lets the application defer that additional detail when the camera stays far away. The far view read 7,479,679 bytes from the same paged pack.

### Texture streaming on Metal

The [cooked playback example](texture-streaming.md#play-the-pack) rendered the compiler’s large two-panel fixture at 1280 × 960 on an Apple M5 Pro. It used five texture bindings with 480 × 240 source images. These are cumulative bytes requested from the pack through the first distant and close views, including the index, metadata and geometry. The upload column counts texture payloads sent across all replacements. A replacement uploads a complete chain, even when some of the pages are already cached.

| Requested family | Read through distant view | Read through close view | Texture upload | Final chain bytes | Close-view SSIM vs raw |
|---|---:|---:|---:|---:|---:|
| Raw | 210,964 | 3,090,964 | 4,030,800 | 3,071,600 | 1.000000 |
| ASTC | 53,840 | 562,000 | 713,760 | 542,816 | 0.998961 |
| BC | 68,320 | 788,320 | 1,011,360 | 769,120 | 0.999544 |
| ETC2/EAC | 87,028 | 1,095,028 | 1,412,976 | 1,075,792 | 0.998244 |

Each run issued 44 reads through the distant view and 54 in total. ASTC reduced requested bytes by 81.8% relative to raw. The ETC2/EAC selection retained an uncompressed surface map. Final chain bytes count the logical payload at full detail. The retained coarse chain adds 191,600 bytes for raw, 34,656 for ASTC, 49,120 for BC or 67,792 for ETC2/EAC. Actual driver allocations can include padding and transient overlap. Foreground coverage matched the raw image in all three comparisons. The file, memory and delayed-memory ASTC runs produced identical pixels. The settled on-demand probe observed zero additional reads, submissions or wakes. These comparisons do not measure device power.

#### Time to reach the close view

On 2026-12-18 the same Apple M5 Pro ran ten raw/raw control pairs and ten raw/ASTC pairs in alternating order. Each process opened the large local pack, rendered the far view, moved to the near view and waited for the requested detail to settle. The near phase excludes the initial load. Steady frame timings use 192 warm-up frames and 128 measured frames per process. Each format reproduced its own reference image.

| Metric | Raw median | ASTC median | Median paired change | Raw/raw absolute change, p90 |
|---|---:|---:|---:|---:|
| Time to settle after moving near | 9.50 ms | 8.32 ms | −1.20 ms | 0.56 ms |

ASTC reached the requested detail sooner in all ten pairs. The median paired reduction was 12.5%. Steady CPU and GPU timing differences stayed within control variation. The test measures when the renderer reports a settled selection. Display latency, physical device power and total driver memory were outside this measurement.

To repeat it, [build and play the large fixture](texture-streaming.md#play-the-pack) with `fixture --size large` at compilation. Keep the same file, asset and revision, and use `--source file --path camera --first-near --frames 128`. Compare `--mode raw` with `--mode astc --require-format 166` on a compatible device. Read `phase_ns` on the `first-near` row. Use the same mode on both sides for the control.

#### Default renderer with streaming disabled

Seven fixed scenes covered an empty frame, 24 and 1,000 batches, 10,000 resident materials with zero or one edit, 1,000 visible materials and a node with 10,000 instances. Each scene ran ten same-build control pairs and ten before/after pairs against the previous buffer-streaming build. The 280 processes contributed 35,840 measured frames. Every scene retained its image checksum. No p95 increase in setter and encode time, Metal main pass time or blocking submission time exceeded both 3% and the corresponding control p90.

### Repeated placements

On the same Mac, a separate scene with the example’s built-in blocks placed a mesh at a fixed distance. One, nine, 1,000 and 10,000 placements read the same 24 raw mip intervals totaling 76,544 bytes. With ASTC, one and 10,000 placements each needed 12,576 bytes. The 10,000-placement offscreen control read zero mip bytes. With a warm binding, an unchanged 10,000-placement view took three traversal calls at the default sample budget and two confirmation calls. The owner thread recorded no new allocations during those service calls. No additional reads, uploads or submissions were needed.

At the deliberately low budget of one sample per call, the 1,000-placement desktop on-demand test needed 1,002 service calls. It submitted one requested repaint for the changed scene. The 50 ms window after settling recorded no extra reads, wakeups or submissions.

### Warm frames and material updates

On an Apple M5 Pro with Metal, the fixed-scene benchmark compared two isolated changes to a common control. Each cell used ten alternating process pairs, 192 warm-up frames and 128 measured frames per process at 96 × 96 with one sample per pixel. The benchmark checked the replayed image across runs. No hardware GPU timestamps were requested in this series.

| Change | Control | Candidate |
|---|---:|---:|
| 1,000 batches, median bytes requested on the encode thread | 343,904 | 262,056 |
| 64 stationary lights with the light grid enabled, median bytes requested | 16,556 | 6,132 |
| Update 10% of 1,000 materials, median CPU p95 for setters and encode | 753 µs | 566 µs |
| Update all 1,000 materials, median CPU p95 for setters and encode | 1,700 µs | 656 µs |

The allocation runs include wgpu's Rust allocations and count requested bytes, including reallocations. They do not measure peak memory. The change in CPU p95 for scratch reuse stayed inside the A/A noise band. For material updates the median paired p95 reductions were 25.3% and 61.5%, respectively. At 1% dirty the paired reduction of 4.3% was within the 26.4% A/A band. The band is the 90th percentile of absolute paired percentage differences between executions of the control.

### Material upload experiments

The renderer keeps direct uniform writes for material updates. Two experiments reduced the number of writes for dense edits to previously undrawn materials, but both introduced a frame-time spike. For the comparison, 24 of 10,000 resident materials started on screen. The last two warm-up frames changed every material. The next frame brought all 10,000 into view. Then 128 frames drew the static scene. The test used a 192 × 192 Metal target, Rust 1.87 release builds on the M5 Pro and ten alternating process pairs per comparison. Upload bytes and image checksums matched.

| Experimental path | Cost that prevented adoption | Median paired increase | Absolute A/A p90 |
|---|---|---:|---:|
| Copy one packed record into each visible uniform | Static frames after reveal, p95 | 6.03 ms (26.1%) | 0.33 ms |
| Expand each visible page with a compute dispatch | First update, including replacement bind groups | 19.10 ms (47.1%) | 6.08 ms |

These times add the host intervals for setters, encoding, flush, submission and a blocking wait. The compute experiment reduced the second update from 43.87 to 0.91 ms and the static p95 from 23.21 to 7.99 ms. A steady-state-only test would have missed the initial cost. To include those transitions in future comparisons, use `--scene materials --count 10000 --visible 24 --reveal --size 192x192 --warmup 192 --samples 128`.

### Reusing instance records

The M5 Pro Metal comparison used Rust 1.87 release binaries, ten alternating pairs per case, a 96 × 96 target, 192 warm-up frames and 128 measured frames. The change saved one write and exactly 800,000 bytes on each eligible frame, reducing total uploads from 802,896 to 2,896 bytes. Image checksums, draw counts and resource counts matched the control. A separate GPU readback test compared all pixels against a fresh renderer.

| 10,000 instances in one node | Setter and encode p95 before | After | Paired change | Absolute A/A p90 |
|---|---:|---:|---:|---:|
| Static camera | 40.77 µs | 15.17 µs | −62.9% | 5.8% |
| Moving camera | 40.27 µs | 14.58 µs | −63.8% | 4.3% |

The table reports the median of each process's p95 and the median within-pair percentage change. For 1%, 10% and 100% edits, shadows, and two controls with 9,976 of 10,000 nodes outside the frustum, upload bytes stayed identical and paired CPU changes were within A/A noise. The blocking sum of setter, encode, flush, submit and wait fell by 28.2% for the static camera and 40.0% for the moving camera, with A/A bands of 25.0% and 22.1%. These are host-side intervals. GPU execution time and device energy were not measured.

### Material bindings and streaming

On the 64-bit Apple M5 Pro with Rust 1.87, a renderer material slot takes 192 bytes, the same as `a042f0f`. An intermediate version with parameter reuse used 208 bytes. Adding an unconditional vector for leases made that 232 bytes. Keeping ordinary bind groups inline and storing the validated parameter length and shader presence separately recovered all 40 bytes. A material with streamed bindings also allocates a separate owner. That payload was 88 bytes with buffer leases alone and reached 232 bytes with cooked textures and shader state.

| Material count | Slot capacity | Table size | Saved over the 208-byte layout | Saved over the 232-byte layout |
|---|---:|---:|---:|---:|
| 1,000 | 1,024 | 192 KiB | 16 KiB | 40 KiB |
| 10,000 | 16,384 | 3 MiB | 256 KiB | 640 KiB |

A separate ordinary-scene probe created 10,000 unlit materials and drew one quad at 64 × 64, 1× MSAA. Two development builds each ran twice with 64 warm-up and 64 measured frames per run. The calling thread requested 44 allocations, one reallocation and 127,181 bytes per `Renderer::encode` at `a042f0f`. In the texture streaming build, with streaming disabled, it requested 41 allocations, one reallocation and 126,933 bytes. Both produced identical pixels. These counts exclude driver memory and the cost of retaining the material table.

The optional streaming state moves to the heap on attachment. In the texture streaming build, this reduced the inline size of `Renderer` from 6,064 to 5,232 bytes and of the desktop `Engine` that contains it from 7,984 to 6,832 bytes. These two savings overlap. At `a042f0f` the sizes were 4,864 and 6,368 bytes. The desktop attach probe went from five allocations totalling 248 bytes to seven totalling 1,408 bytes. The 64 warmed frames of a separate attached scene still requested 71 allocations and three reallocations totalling 12,506 bytes per frame. These are build-specific object sizes and allocation requests.

These are host table sizes. The accounting for resident GPU resources, staging and in-flight submissions is separate. A pass records the first use of each streamed buffer in draw order and validates the allocation identity at every material switch. A later pass records its own uses. A material with no streamed bindings bypasses this work.

Two windows with identical release binaries gave different results for the original per-slot implementation. With streaming off, the paired change in CPU p95 for 1,000 batches was +21.4% in the first window and +2.4% in the second. The second change was within same-binary variation. The timings do not establish the cause of the first slowdown. The measured reduction above concerns memory.

In the original buffer-streaming comparison with ordinary groups back inline, seven workloads with streaming disabled ran for 280 trials and 35,840 measured frames on the M5 Pro. Each scene produced the same image checksum across versions. In the 1,000-batch scene, the median paired difference in setter plus encode p95 was +0.19 µs. The 90th percentile of absolute differences between repeated runs of the same binary was 31.21 µs. Across the seven workloads, no increase in CPU, main-pass GPU or submission time exceeded both 3% and that workload's repeat-run variation.

### Scene queue diagnostics

A Rust 1.87 release probe on the M5 Pro compared the original queue with the new counters disabled, then compared disabled and enabled tracking. Each of ten alternating process pairs used 32 warm-up batches and 128 measured batches. The two threads sent and consumed 512 or 8,192 requests, with either zero or a quarter already queued. Times cover the whole batch divided by its command count.

With tracking off, median paired changes in total p50 and p95 stayed within the same-executable A/A variation in all six workloads, including two sequential controls. Enabling tracking raised the concurrent median by 36–65% and the concurrent p95 by 23–67%. The extra allocation space was 272 bytes once per channel on this build. The queued envelope stayed at 208 bytes. In a follow-up with 20 pairs and 2,048 of 8,192 commands already queued, the producer's p95 with tracking disabled rose 4.7% against 14.3% A/A variation. End-to-end p95 rose 4.0% against 12.8% variation. These results cannot exclude a small slowdown. Use `SceneClient::enable_queue_pressure` for short diagnostic sessions and measure normal throughput with a fresh channel.

### Local light selection

The same offscreen benchmark compared the partitioned light selection and reusable mask storage with the previous full sort on an Apple M5 Pro. It checked nine workloads at 96 × 96, using 192 warm-up and 128 measured frames per process, with ten pairs for A/A and another ten for A/B. The replayed images matched. Only the two static 4,096-candidate cases exceeded both the 5% threshold and the corresponding A/A noise band.

| Candidates and camera | Light cap | Control CPU p95 | Candidate CPU p95 | Median paired change | A/A absolute p90 |
|---|---:|---:|---:|---:|---:|
| 4,096 static | 16 | 88.35 µs | 56.46 µs | −35.1% | 5.1% |
| 4,096 static | 256 | 91.08 µs | 62.48 µs | −31.8% | 9.6% |
| 4,096 moving | 256 | 245.62 µs | 218.92 µs | −11.1% | 11.8% |

The CPU span includes setters and encoding. Movement can reorder the selected lights and require an upload even with reusable mask storage. The 16-, 64- and 256-candidate controls remained inside their A/A bands.

### CPU mip generation

The CPU filter converts sRGB colour to linear values using a 256-entry table and keeps alpha linear. It uses a direct 2 × 2 filter for even levels and fixed-size fractional weights at odd sizes. It writes half-float results directly to the output buffer. Across ten release probe fixtures, 31,800,905 generated pixel bytes matched the previous filter byte for byte. These included odd dimensions, single-column and 4,096 × 4,096 images.

| 1,024 × 1,024 source | Allocations and reallocations before | After | Peak live bytes before | After |
|---|---:|---:|---:|---:|
| sRGB RGBA8 | 2,077 + 3 | 11 + 0 | 1,400,640 | 1,398,540 |
| Linear RGBA16F | 2,087 + 3 | 11 + 0 | 6,348,840 | 2,796,640 |

The probe counts requested allocation sizes while building the full mip chain on one thread. It excludes the source allocation and GPU work. For RGBA8 the output itself dominates the peak. The larger peak reduction for RGBA16F comes from eliminating a full intermediate array of 32-bit floats.

A separate release run on an Apple M5 Pro used ten A/A and ten A/B pairs per image, alternating the order of the processes. Each process warmed up four times and measured 128 full chains. The table shows the median of process p95 times and the median of paired changes. A/A noise is the 90th percentile of absolute paired differences. The interval excludes source setup, checksums, destruction and upload. Each level had the same checksum across all runs.

| Source | Before (ms) | After (ms) | Paired change (ms) | Paired change | A/A noise (ms) |
|---|---:|---:|---:|---:|---:|
| sRGB RGBA8, 256 × 256 | 1.552 | 0.274 | -1.279 | -82.4% | 0.019 |
| sRGB RGBA8, 1,024 × 1,024 | 24.576 | 4.202 | -20.376 | -82.9% | 0.116 |
| sRGB RGBA8, 1,023 × 769 | 32.442 | 4.514 | -27.904 | -86.1% | 0.653 |
| sRGB RGBA8, 1 × 1,025 | 0.073 | 0.017 | -0.055 | -76.4% | 0.003 |
| Linear RGBA8, 1,024 × 1,024 | 5.193 | 1.058 | -4.135 | -79.6% | 0.176 |
| Linear RGBA16F, 1,024 × 1,024 | 12.689 | 9.899 | -2.814 | -22.2% | 0.279 |
| Linear RGBA16F, 1,023 × 769 | 15.090 | 12.854 | -2.180 | -14.6% | 0.112 |
| R8, 1,024 × 1,024 | 1.436 | 0.465 | -0.969 | -67.6% | 0.031 |
| R8, 1,023 × 769 | 1.636 | 1.451 | -0.189 | -11.5% | 0.011 |

### Initial benchmark setup

The initial renderer benchmarks used `examples/benchmark` with this configuration.

| | |
|---|---|
| Machine | Apple M5 Pro (integrated GPU), 1 machine |
| OS | macOS 27.0.1 (aarch64) |
| Backend | Metal |
| Render target | 1920x1080, offscreen (no window, no display, no vsync) |
| MSAA | 4 samples |
| Build profile | release |
| Method | Median of 150 samples after 20 warm-up frames. Cold-start rows (initialisation, first frame) use 10 samples. Throughput rows are the median of 3 runs of 600 frames. |

### macOS

This run was made after the renderer API changes recorded in [CHANGELOG.md](../CHANGELOG.md), with the same machine and method as the earlier run. Only medians were recorded for it; minimum and maximum values are not available, so the table has no range column.

| Measurement | Median | Samples | Note |
|---|---:|---:|---|
| Engine initialisation, first in process | 23.95 ms | 1 | `Engine::new_headless`: instance, adapter, device, renderer, offscreen target |
| Engine initialisation, repeated | 0.606 ms | 10 | `Engine::new_headless` again in the same process. This row used to time `GpuContext::new_headless` + `Renderer::new`; it now also creates the offscreen target and probes the sample count, so it is not comparable with earlier runs |
| First frame, 1 000 nodes | 7.62 ms | 10 | encode + flush + submit + wait; includes uploads and 1 pipeline creation |
| Frame encode, 1 000 static nodes | 0.041 ms | 150 | `RenderStats::encode_time` (CPU); 24 draw calls, 1 000 instances, 435 576 triangles |
| Submit and wait (wall time), 1 000 static nodes | 0.397 ms | 150 | `RenderStats::submit_time` (flush + submit) + a blocking `poll(Wait)` |
| Frame encode, 1 000 moving nodes | 0.041 ms | 150 | as above, every node transform updated each frame |
| Submit and wait (wall time), 1 000 moving nodes | 0.353 ms | 150 | |
| Frame encode, 10 000 instances | 0.037 ms | 150 | 1 draw call, 10 000 instances, 120 000 triangles |
| Submit and wait (wall time), 10 000 instances | 0.329 ms | 150 | |
| Upload: 100k-vertex mesh to first frame using it | 1.30 ms | 150 | `add_mesh` + encode + flush + submit + wait |
| Upload: 1024x1024 texture, CPU mip chain | 17.99 ms | 150 | `add_texture` with 11 mip levels generated on the CPU |
| Upload: 1024x1024 texture to first frame using it | 1.58 ms | 150 | texture and mips staged, encode + flush + submit + wait |
| Offscreen target resize | 0.010 ms | 150 | `OffscreenTarget::resize`, alternating 1920x1080 and 1440x810 |
| Offscreen resize and next frame | 0.403 ms | 150 | includes MSAA and depth re-allocation, 1 node |
| Continuous throughput, 1 000 nodes | 5 020 frames/s | 3 runs | `Engine::render_frame` in continuous mode, 600 frames per run, every node transform updated each frame |
| Continuous throughput, 10 000 instances | 7 839 frames/s | 3 runs | 600 frames per run, static scene |
| On-demand idle ticks, 1 000 nodes | 57.2 million ticks/s | 3 runs | `render_frame` on an unchanged scene; 0 submissions |

The scene-creation row (1 000 nodes added to a `Scene`, CPU) of the earlier run was not recorded again and is not shown.

Memory, as resident set size of the benchmark process:

| Point | RSS |
|---|---:|
| Process start | 7.3 MiB |
| After engine initialisation | 19.6 MiB |
| After scene creation (1 000 nodes, 10 000 instances, 100k-vertex mesh, 1024x1024 texture) | 37.4 MiB |
| After the first frame (GPU resources realised) | 54.6 MiB |

#### GPU time of the main pass

Later, with GPU timing added, the steady-state rows were measured again, with the GPU time of the main pass from timestamp queries (`EngineConfig::gpu_timing`, `RenderStats::gpu_main_pass_time`). Same machine on macOS 27.3, same resolution, MSAA and backend, release build; median of 200 samples after 30 warm-up frames, two runs. The fourth scene is new: 4 096 nodes (a 16x16x16 grid) with 8 meshes and 512 lit materials.

| Scene | Frame encode (CPU) | Submit and wait (wall time) | Main pass GPU time | Draw calls, instances, triangles |
|---|---:|---:|---:|---|
| 1 000 static nodes | 0.093 / 0.055 ms | 0.558 / 0.464 ms | 0.191 / 0.188 ms | 24, 1 000, 435 576 |
| 1 000 moving nodes | 0.082 / 0.057 ms | 0.544 / 0.473 ms | 0.190 / 0.188 ms | 24, 1 000, 435 576 |
| 10 000 instances | 0.062 / 0.042 ms | 0.543 / 0.470 ms | 0.119 / 0.109 ms | 1, 10 000, 120 000 |
| 4 096 nodes, 512 materials | 0.373 / 0.355 ms | 0.826 / 0.797 ms | 0.395 / 0.394 ms | 512, 4 096, 989 184 |

Each cell gives the first run, then the second. Encode times varied more between the runs than the GPU times did. They are also higher than in the table above (0.041 ms there), but these rows have GPU timing on and differ in OS version and sample count, so the two tables must not be compared row by row; the cost of timing itself was not measured separately. The main-pass time is the GPU's time between the start and the end of the main render pass: draws, MSAA resolve, clears. It excludes uploads, frame hooks, frame stages and everything wgpu adds around the pass, which is why it is well below "Submit and wait (wall time)".

#### Frustum culling

The benchmark's field scene has 8 192 nodes (3 meshes, 8 lit materials) on a 128x64 ground grid, with the camera standing in the grid and looking along it, so most nodes are outside the view. It was rendered with culling on and off, under the same conditions as the GPU-time table above (macOS 27.3, release, 1920x1080, MSAA 4, median of 200 samples after 30 warm-up frames, two runs):

| Field scene | Frame encode (CPU) | Submit and wait (wall time) | Main pass GPU time | Drawn |
|---|---:|---:|---:|---|
| Culling off | 0.258 / 0.258 ms | 0.919 / 0.927 ms | 0.568 / 0.566 ms | 8 192 nodes, 3 571 380 triangles |
| Culling on | 0.124 / 0.127 ms | 0.530 / 0.526 ms | 0.327 / 0.328 ms | 2 687 nodes (5 505 culled), 1 173 744 triangles |

The encode time includes the culling test for every node; the remaining GPU time is mostly the visible geometry and the fixed cost of the pass at this resolution. In the scenes whose nodes are all in view, culling changes little: in the same runs the 1 000-node grid encoded in 0.046 / 0.042 ms with no node culled, and the 512-material scene culled one node (4 095 drawn) and encoded in 0.329 / 0.332 ms.

#### HDR and tone mapping

The 1 000-static-node scene was also rendered with `ToneMapping::Aces` (an `Rgba16Float` scene colour, 4x MSAA resolved into it, then the tone-mapping pass into the `Rgba8UnormSrgb` output), under the same conditions as above (two runs):

| 1 000 static nodes | Frame encode (CPU) | Submit and wait (wall time) | Main pass GPU time |
|---|---:|---:|---:|
| No tone mapping | 0.042 / 0.042 ms | 0.417 / 0.427 ms | 0.186 / 0.186 ms |
| HDR + ACES | 0.047 / 0.047 ms | 0.449 / 0.445 ms | 0.187 / 0.187 ms |

The main pass itself costs the same at this resolution; the tone-mapping pass, which the main-pass timestamps do not include, shows in the submission time, about 0.02 to 0.03 ms more per frame. These are desktop numbers: on a phone the extra full-screen read and write weigh more, which has not been measured.

Example windows, run with `--frames 120` in a 1920x1280 window on a 120 Hz display, showed about 8.1-8.3 ms between presents. That is the display refresh interval: those runs are display-bound, and say nothing about the renderer's own cost.

#### Performance work, December 2026

Before (`main` at 0b772a0) against after, both rebuilt and run on the same day, the two builds alternated run by run, the first processes discarded: on the same M5 Pro (macOS 27.3) with the machine otherwise idle (1-minute load 1.0 to 2.4, the desktop's floor), and on an iPhone 18 Pro (iOS 27.2.1; thermal state and battery not controlled). Times are medians over runs; byte and frame counts are exact.

Encode and submit CPU per frame, `probe_instances` (scenes of the `benchmark` family, headless, MSAA 4; 15 processes per cell, each the median of 60 frames), before → after the shadow and sort changes:

| Scene | Encode + submit | Sort | Bytes staged per frame |
|---|---:|---:|---:|
| 1 000 nodes | 88 → 77 µs (−13%) | 16 → 4 µs | 80 768 (unchanged) |
| 10 000 nodes | 506 → 366 µs (−28%) | 176 → 49 µs | 773 488 (unchanged) |
| 1 000 nodes, 3 shadow cascades | 208 → 167 µs (−20%) | 16 → 4 µs | 320 560 → 160 960 |
| 10 000 nodes, 3 shadow cascades | 1 155 → 844 µs (−27%) | 183 → 48 µs | 2 469 200 → 1 573 680 |
| 10 000 nodes, shadows and occlusion culling | 1 290 → 987 µs (−24%) | 184 → 50 µs | 2 511 000 → 1 615 524 |
| 1 node, 10 000 instances | 123 → 123 µs | 0 | 802 848 (unchanged) |
| 1 node, 10 000 instances, shadows | 407 → 248 µs (−39%) | 0 | 3 203 040 → 1 603 040 |

Directional shadow draw calls were unchanged in every scene (9 and 3). With a moving camera (1% of nodes per frame) the numbers are the same within 1%.

First frame after start, through the C ABI (`b3_start`, 1170 × 2532), release profile; "source missed" salts the generated MSL so Metal compiles every shader from source, "fully missed" also misses the compiled GPU binaries; medians of 17 runs (12 fully missed):

| Scene | First encode, before → after | Start to first present, before → after |
|---|---:|---:|
| Lit (2 material pipelines), source missed | 323 → 224 ms | 438 → 338 ms |
| Lit, fully missed | 379 → 267 ms | 506 → 393 ms |
| Every pass (tone mapping, bloom, ambient occlusion, occlusion culling, tiled lighting, depth prepass), source missed | 1 054 → 308 ms | 1 172 → 425 ms |
| Every pass, fully missed | 1 229 → 345 ms | 1 359 → 475 ms |
| Lit, warm (caches hit) | 4.4 → 4.0 ms | 72 → 72 ms |
| Every pass, warm | 12.0 → 7.2 ms | 82 → 78 ms |

The lit scene's floor is its slowest pipeline, about 220 ms here, whose vertex and fragment stages wgpu-hal compiles one after the other. On the iPhone (Release app, first launch after install, 6 runs) the time from process start to the first present went from 1 118 to 861 ms (847 ms with the shipping `dist-naga-z` library), −23%; the part from activation to the first present that is not the settle interval or opening the device, 586 → 317 ms. Warm launches are unchanged (381 ms).

Static library and app size (arm64 iOS; an app linking every C function with `-dead_strip`, then stripped; the minimal client of the link matrix), and encode + submit CPU against `release` on the four gate scenes (1 000 and 10 000 nodes, 10 000 nodes with shadows, 10 000 instances with shadows; worst scene, over three batches of 9, 21 and 21 runs):

| Profile | `ios-arm64` archive | App, all functions | Minimal client | Encode + submit, worst scene |
|---|---:|---:|---:|---:|
| `release` (no LTO; the archives before this work) | 37.8 MiB | 5.85 MB | 4.11 MB | (reference) |
| `dist-o3`: fat LTO, opt-level 3 | 12.9 MiB | 4.57 MB | 3.34 MB | +4.1 to +4.4% |
| **`dist-naga-z`**: as `dist-o3`, naga at `"z"` (shipping) | 12.7 MiB | 4.07 MB | 2.95 MB | +3.6 to +4.8% |
| `dist-hybrid`: dependencies `"z"`, engine and glam 3 | 12.3 MiB | 3.34 MB | 2.43 MB | +10.6 to +11.2% |
| `dist-s`: `"s"` everywhere | 11.5 MiB | 3.64 MB | 2.67 MB | +12.4 to +12.8% |
| `dist-z`: `"z"` everywhere | 11.4 MiB | about 2.70 MB | | +45 to +185% |

(0.1.1's app with every function was 5.75 MB; this work adds about 0.1 MB of code. The table was measured before the last review fixes, which add a few kB: the final `ios-arm64` slice is 12.8 MiB.) The rule was "the smallest profile whose encode + submit stays within 5% of `release`", which picks `dist-naga-z`: 30% smaller than `release`, 11% smaller than `dist-o3`. Its margin is thin (0.2 to 1.4 points on the 10 000-node scene, where LTO itself costs about 4%), and naga at `"z"` makes the first frame of a warm start 2 to 3 ms slower (shader translation runs at size-optimised speed; cold starts are dominated by Metal's compiler and unchanged). `dist-o3` is the alternative if either matters more than 0.5 MB: the same CPU time, no warm-start cost. With `dist-naga-z` the XCFramework's slices are 12.8 MiB (`ios-arm64`), 24.8 MiB (simulator, two architectures) and 12.7 MiB (`macos-arm64`), 51 MiB in all, about a third of the `release` archives (37.5 to 37.8 MiB per architecture, about 149 MiB in all); a four-slice build takes about 1.5 to 2.5 minutes instead of about 1.

Continuous rendering on the Apple host (`host_wake`, a windowless layer; another engine edited every 1 to 15 ms; 5 runs): presented frames per tick went from 1.30 to 2.14 to 1.00 (1.01 with edits of the attached engine, the one frame the 50 ms fallback draws after the last tick of a phase), with 8 command buffers per frame before and after; on-demand counts are unchanged. On the iPhone, continuous mode at a 30 Hz tick with edits every 1 to 8 ms went from 1.85 to 2.03 frames per tick to 1.00; at 120 Hz it was 1.00 before and after.

Encode CPU of the C ABI grid scenes on the iPhone (12 runs per build): 1 000 nodes 849 → 802 µs and one node with 10 000 instances 1 013 → 1 004 µs, both within the noise. For 10 000 nodes the median over launches is higher after (about 1 250 → 1 550 µs in three interleaved batches), but that comes from core placement, not from the change: the device runs the render thread mostly on efficiency or mostly on performance cores, chosen per launch, and that moves every section of the frame, including code the change does not touch, by about 60%; more of the after launches ran in the slow placement. At equal placement after is as fast or faster: windows in the fast state 1 224 → 1 096 µs (−10%, sort 398 → 272 µs), and under System Trace, with the thread mostly on performance cores, 1 300 µs before against 1 293 to 1 344 µs after. Whether the cheaper frame makes the scheduler pick the efficiency cores more often is not proven; on the Mac the governor clocks the thread lower (about 2.9 → 2.5 GHz) when the sort got cheaper. Method, numbers and what is open: [verification.md](verification.md#device-b1-at-10-000-nodes-core-placement); how to measure on the phone: [below](#measuring-on-the-iphone).

#### Ray intersections

The release-mode `perf_report` test in `engine-core` reports the median, minimum and maximum nanoseconds per call over nine timed runs after one warm-up. Each run calls the intersection routine 1 048 576 times per case with seeded inputs.

```sh
cargo test --release --locked --offline -p engine-core ray::tests::perf_report -- --ignored --nocapture
```

Before the extreme-input sphere fallback, three matched rounds on a loaded Apple M5 Pro used the same harness on the original review baseline (`876bb70`), the first review fix (`79f89ac`) and the initial single-precision implementation. Each cell gives the three round medians in ns/call, in run order.

| Case | `876bb70` | `79f89ac` | Single precision before sphere fallback |
|---|---:|---:|---:|
| Sphere hit | 4.02, 4.03, 3.54 | 4.42, 4.51, 4.36 | 3.46, 3.13, 3.05 |
| Sphere miss | 3.05, 3.08, 2.74 | 3.76, 3.62, 3.69 | 2.81, 2.51, 2.47 |
| Triangle hit | 7.50, 7.50, 6.66 | 10.41, 10.37, 10.55 | 7.69, 6.88, 7.06 |
| Triangle miss | 6.94, 6.44, 5.93 | 9.77, 9.40, 8.77 | 5.39, 4.99, 5.03 |

All four cases improved over `79f89ac` in each round. Against `876bb70`, the sphere hit, sphere miss and triangle miss medians were lower in all three rounds. Triangle hit ranged from 8% faster to 6% slower by round. Machine load limits these results to within-round comparisons.

Three warmed release-mode trials on the M5 Pro using Rust 1.98.1 measured the sphere fallback with overflow and underflow checks, before the guard for rounding in the closest approach was added. Each median comes from nine timed runs with typical inputs. These trials were collected separately from the matched rounds above.

| Case | Range of medians, ns/call |
|---|---:|
| Sphere hit | 1.92–1.97 |
| Sphere miss | 1.62–1.65 |
| Triangle hit | 3.47–3.49 |
| Triangle miss | 2.41–2.44 |

Targets without hardware fused multiply-add still need timing measurements.

The extreme-input checks in the current triangle test cost additional CPU time. A separate Rust 1.87 release comparison on an Apple M5 Pro used ten A/A and ten A/B pairs of fresh processes per workload against the triangle code in `a042f0f`. Each process warmed each workload for at least 100 ms, then measured 256 batches of 262,144 calls. The p95 below is taken over batch averages in each process. The two times are medians of those process p95s. The changes are medians of within-pair differences. A/A noise is the 90th percentile of absolute paired percentage changes.

| Workload | Before (ns/call) | After (ns/call) | Paired change (ns/call) | Paired change | A/A noise |
|---|---:|---:|---:|---:|---:|
| Hit | 3.81 | 5.29 | +1.48 | +38.8% | 13.0% |
| Miss | 3.01 | 3.85 | +0.86 | +28.7% | 10.7% |
| Hits with 11 extreme cases per 1,024 | 3.99 | 5.45 | +1.48 | +37.3% | 5.1% |
| Extreme hits | 2.89 | 8.08 | +5.19 | +179.8% | 2.6% |
| Oblique hit | 3.86 | 5.29 | +1.43 | +37.1% | 11.5% |
| First barycentric rejection | 2.78 | 3.56 | +0.74 | +26.4% | 2.3% |
| Second barycentric rejection | 3.03 | 3.91 | +0.87 | +28.8% | 2.8% |
| Shuffled mix | 3.28 | 4.43 | +1.16 | +35.5% | 4.5% |

The old implementation missed all 262,144 intended hits per batch in the extreme-only workload. It also missed the extreme subset of the two mixed workloads. These rows include the cost of returning the corrected hits. Other workloads show the overhead of the range checks. These timings measure CPU picking in isolation.

#### glTF vertex packing

The following comparison isolates vertex packing. Both builds used the same flat-normal and mirrored-UV rules, before the separate shared-mesh validation change. Each fixture contained 100,000 triangles. On the M5 Pro, Rust 1.87 release binaries ran in ten alternating process pairs. Each process loaded the same in-memory input 32 times to warm up, then timed 128 loads. Vertex and index fingerprints matched in all six comparisons. The table gives the median of process p95s and the median paired percentage change. A/A used the same executable on both sides.

| Fixture | Control p95 | Packed p95 | Paired change | Absolute A/A p90 |
|---|---:|---:|---:|---:|
| Indexed, supplied tangents, 1 node | 6.29 ms | 4.11 ms | −34.4% | 2.0% |
| Same geometry, 100 nodes | 13.35 ms | 11.17 ms | −16.4% | 2.9% |
| Embedded data URI | 13.18 ms | 10.94 ms | −16.6% | 1.4% |
| Sparse accessor | 6.42 ms | 4.16 ms | −34.6% | 3.1% |
| Generated flat normals | 2.83 ms | 2.45 ms | −13.7% | 2.4% |
| Generated tangents at mirrored UVs | 10.72 ms | 8.94 ms | −16.4% | 2.5% |

The counting allocator ran separately. Peak live bytes requested on the loader thread fell in all six cases, from 42,004,855 to 28,005,351 for one indexed node and from 48,405,873 to 47,205,809 for generated tangents. Retained bytes at return were unchanged. For the point fixture described below, the 100-node peak fell to 13,257,863 bytes with 10,574,512 retained. These figures exclude the input already held by the caller.

#### Shared glTF geometry

A separate CPU probe on the same Mac isolated `ModelData::validate` and `ModelData::bounds` on an indexed 100,352-triangle plane. The control repeated the scan per instance. Each of ten alternating process pairs measured 128 calls per operation after eight warm-ups. For 100 instances sharing one mesh, the median validation p95 fell from 7.05 ms to 74 µs, and bounds from 12.14 ms to 129 µs. The one-instance and ten-distinct-mesh controls changed by at most 1.2% at p95. These are standalone CPU operations, so their savings overlap with the loader’s final validation.

In a separate Metal viewer test, 100 consecutive instances of one shared mesh and material used one material and draw instead of 100 of each. A mixed opaque, masked and blended scene went from nine draws to six. Each 64 × 64 result matched the reference with independent material copies, including separate coplanar ordering fixtures.

The macOS counting allocator tracked requested bytes on the loader thread during each synchronous load. Measurement began after constructing the GLB input and ended with the returned model still live. Each fixture used one mesh with 10 560 000 bytes of vertex data and either one or 100 nodes. The Phase 3 baseline used `GltfLimits::UNLIMITED` so the 100-node fixture could load under per-instance byte accounting. The shared-geometry build used `GltfLimits::DEFAULT`.

| Build | Nodes | Peak live bytes during load | Retained bytes at return |
|---|---:|---:|---:|
| Phase 3 baseline (`UNLIMITED`) | 1 | 29 043 627 | 10 560 896 |
| Phase 3 baseline (`UNLIMITED`) | 100 | 1 074 556 267 | 1 056 033 024 |
| Shared geometry (`DEFAULT`) | 1 | 29 043 735 | 10 560 624 |
| Shared geometry (`DEFAULT`) | 100 | 29 083 415 | 10 574 512 |

The allocator test requires the 100-node peak to be below twice the one-node whole-loader peak and the 100-node retained bytes to be below twice the mesh's vertex bytes. The one-node load itself peaks above twice the vertex bytes because of temporary decode allocations. With sharing, the 100-node peak was 1.00137× the one-node peak, and the 100-node model retained 1.00137× the mesh's vertex bytes.

The macOS release probe timed a valid 100 000-triangle model with 300 000 vertices and a 4.8 MB data URI. Each comparison used ten before/after pairs with seven loads per build in each pair. The before and after columns give the medians of the ten seven-load results. The paired change is the median of the ten after-minus-before differences. The integration run used alternating baseline/candidate and candidate/baseline order.

| Comparison | Before (ms) | After (ms) | Median paired change (ms) |
|---|---:|---:|---:|
| glTF work package | 5.565 | 5.570 | +0.010 |
| Phase 4 integration against `2983968` | 5.605 | 5.610 | −0.020 |

Both integration medians were within the historical range of 5.5–7.9 ms around the earlier 5.7 ms result.

### How to read the table

- **"Submit and wait (wall time)" includes a blocking wait.** It is `RenderStats::submit_time` (`flush` and `submit`) plus a blocking `poll(Wait)`, so it contains the CPU-GPU round trip as well as GPU execution. It is the latency of one frame in isolation, not the GPU's busy time; the GPU's own time is the "Main pass GPU time" column, from timestamps. (Named "GPU submission", field `submit`, before 0.2.0; the numbers are the same.)
- **Throughput rows overlap CPU and GPU work.** The frames/s rows do not wait per frame, so the CPU records the next frame while the GPU runs the previous one. Throughput therefore exceeds 1 / (encode + submission), and the two kinds of row must not be compared as if one derived from the other.
- **Headless numbers do not transfer.** There is no window system, compositor or display in these runs, and one machine was measured. Nothing here predicts the frame time on a phone or on another GPU.
- Encode times are CPU time on the calling thread (`RenderStats::encode_time`); they exclude the GPU work and the wait.
- **"Main pass GPU time" is GPU time, read back late.** It comes from timestamps the GPU writes at the start and end of the main pass, resolved once the frame has completed and read a few frames later; it adds no wait. Only devices with `wgpu::Features::TIMESTAMP_QUERY` have it, and the benchmark omits the rows elsewhere (its header says whether timestamps were available).

### Reproducing

```sh
cargo run --release -p engine-examples --bin benchmark
cargo run --release -p engine-examples --bin benchmark -- --json out/benchmark.json
cargo run --release -p engine-examples --bin benchmark -- --warmup 50 --samples 300 --size 1280x720
```

The steady-state rows run with GPU timing on (`GpuConfig::timestamp_queries`, `EngineConfig::gpu_timing`); every other row runs without it. Options: `--warmup N` (default 20), `--samples M` (150), `--cold-samples K` (10), `--frames F` (600 per throughput run), `--size WxH` (1920x1080), `--msaa S` (4), `--json PATH`. The tool prints the adapter, backend, device type, OS, resolution, MSAA sample count and build profile, labels every number "this machine", and warns in debug builds. Always use `--release`. It also reports resident memory and the renderer's resource counts.

### Apple host frame timings

`engine_ios::status().frame_times` reports the median (p50) and 95th percentile (p95) of up to 128 samples for each of CPU and GPU time in whole microseconds. Each window starts with the first sample available and has zero values until then. The host keeps the windows across surface changes in the process. GPU samples arrive after the command buffers complete. At startup and when idle the host publishes pending samples promptly. During steady rendering it publishes after eight new samples across the two windows.

- **CPU time** covers the painter's encode and the admitted frame section, including uploads, submit and present. It excludes waiting for a drawable.
- **GPU time** sums Metal's `GPUEndTime - GPUStartTime` for the command buffers committed in that section with valid timestamps. If Metal supplies no usable timestamps for the section, the host uses the span from the earliest scheduled handler to the latest completed handler when available. That fallback can include scheduling gaps and handler latency. The renderer's separate main-pass timestamp query measures the main pass only. Metal System Trace measurements below use GPU busy time.

`w3d_engine_render_stats` and Swift's `Engine.renderStats` expose the host timings for the engine that owns the current surface. They continue to report optional pass counters for each engine's most recent frame. See [Swift diagnostics](swift-integration.md#diagnostics) and [the simulator smoke record](verification.md#simulator-frame-timing-smoke-test).

For before-and-after comparisons, use the same device and scene with matching render settings. After warm-up, collect at least 128 presented frames and let the final command buffers complete so each window represents the measured scene. Repeat the run and report CPU and GPU p50 and p95 with their spread across runs.

### Apple host startup

The first activation can open a submission epoch on its first eligible tick. After the app first leaves the active phase, later activations wait for the configured settle interval, 50 ms by default. The settle setting controls resumes only. The first successful host configuration also schedules best-effort Metal compiler prewarming on a utility thread. The thread obtains the system's default Metal device reference, compiles one tiny vertex function into a temporary library, and releases the library and the reference. This can overlap compiler-service startup with app startup. It uses no command queue, command buffer or drawable. The host's wgpu device is opened separately inside an admitted section after activation. Set `W3D_PREWARM=0` in the process environment before launch to disable prewarm. If the thread or compilation fails, initialization proceeds as usual.

The startup marks are elapsed durations on the host's monotonic `CLOCK_UPTIME_RAW` clock, measured from entry to the first successful host configuration. Each appears as its milestone is reported and stays fixed for the life of the process, across resumes, reattachment and device rebuilds.

| Milestone | Rust `engine_ios::Status.startup` | C `W3DHostStatus` | Swift `HostStatus` |
|---|---|---|---|
| First tick that successfully opened a submission epoch for a view | `opened` | `startup_opened_ms` | `startupOpened` |
| First successful wgpu rendering device open | `device` | `startup_device_ms` | `startupDevice` |
| First host-reported frame present call on the CPU | `presented` | `startup_presented_ms` | `startupPresented` |

In Rust the `StartupMarks` fields are `Option<Nanos>`. The C fields report whole milliseconds, rounded down and clamped to 1–65,535 ms to reserve 0 for a milestone still to be reported. Swift exposes optional `TimeInterval` values in seconds with millisecond resolution and a maximum of 65.535 s. The present mark is published with the frame count and may precede GPU completion and display by the compositor.

The Rust iOS benchmark records the same marks as `startup_host_opened_since_configure_ms`, `startup_host_device_since_configure_ms` and `startup_host_presented_since_configure_ms`, omitting marks that are still unavailable. Its comparison metric `startup_first_presented_ms` remains relative to process start, taken from `sysctl(KERN_PROC_PID).kp_proc.p_starttime` on `CLOCK_REALTIME`. See [benchmark methodology](../benchmarks/unity-ios/METHODOLOGY.md) and [Phase 3 verification](verification.md#production-review-follow-up-phase-3).

#### Phase 3 simulator startup comparison

The iPhone 18 Pro simulator (iOS 27.2, Xcode 27.2) ran the Release S09 startup benchmark at 1× density, MSAA 4 and a 60 fps target. The two builds used `dist-naga-z` and identical benchmark assets. For this comparison only, the Phase 2 baseline (`73c2d49`) was instrumented to record and export the three startup marks, with the original settle behaviour and no compiler prewarm. The [lifecycle smoke tests](verification.md#production-review-follow-up-phase-3) used an unmodified Phase 2 baseline.

The warm comparison ran the Phase 2 baseline first and Phase 3 second with prewarm enabled. It installed each build once, discarded one priming launch, then recorded five relaunches per build. The fresh-install comparison used the same Phase 3 binary in four off/on pairs, uninstalling and reinstalling before each launch. Each reinstall replaced the app data container. Shared Metal caches remained in place, so these runs describe startup after an app reinstall on this simulator.

| Launch group | First epoch opened (ms) | Rendering device opened (ms) | First present (ms) |
|---|---:|---:|---:|
| Warm Phase 2 with startup marks (n=5) | 113 (98–115) | 123 (106–125) | 138 (120–139) |
| Warm Phase 3 (n=5) | 71 (56–77) | 79 (64–84) | 93 (78–97) |
| Fresh install, Phase 3 with prewarm off (n=4) | 79 (67–81) | 557 (526–729) | 847 (805–1,036) |
| Fresh install, Phase 3 with prewarm on (n=4) | 77 (69–83) | 473 (463–492) | 750 (736–782) |

Values are medians and ranges from host configuration. In the warm runs, the Phase 3 median first-open mark was 42 ms earlier and first present was 45 ms earlier. The median time from device open to present was 14 ms in both builds. After reinstall, prewarm moved median first present 97 ms earlier and reduced the median interval from epoch open to device open from 476.5 to 393.0 ms. First present was earlier with prewarm in all four pairs, by 44–254 ms, so prewarm remains enabled by default.

The process-start metric needs the benchmark to observe frame 1. A later observation supplies only a provisional upper bound. In the warm groups, the exact process-start medians were 369.43 ms (3 of 5 Phase 2 launches) and 328.61 ms (4 of 5 Phase 3 launches). After reinstall, 0 of 4 prewarm-off launches and 3 of 4 prewarm-on launches observed frame 1, so the prewarm comparison uses the configure-relative host marks, which captured first present in all eight launches.

#### Historical startup investigation

A scratch build based on `79f89ac` instrumented individual launch phases before the startup changes. It used the `dist-naga-z` static library for `aarch64-apple-ios-sim` with a Release benchmark app, scene S09 at 1× density with MSAA 4 in startup mode. The table shows simulator medians in milliseconds. Temporary `CLOCK_REALTIME` marks split the phases, and `startup_first_presented_ms` anchored the estimate of the process-start window. The table starts at Swift global initialization, excluding the simulator's 260–350 ms process spawn and dyld interval.

| Phase | Warm cache (n=5) | Cold compile, nonce (n=5) | Fresh install, cold (n=4) |
|---|---:|---:|---:|
| Swift globals to scene load done (engine init and scene queue) | 11.5 | 11.9 | 23.9 |
| Wait until app becomes active (SwiftUI/UIKit) | 58.5 | 63.6 | 73.0 |
| Activation to render-thread start (50 ms settle and display-tick rounding) | 60.1 | 59.3 | 55.4 |
| Render thread startup (spawn to first `create_surface`) | 4.8 | 5.0 | 6.4 |
| Instance, adapter and surface | 1.3 | 1.5 | 3.2 |
| Device open | 4.0 | 4.2 | 726.3 |
| Configure surface and acquire drawable | 2.3 | 2.5 | 3.0 |
| `ensure_core` (layouts and default resources) | 1.1 | 1.2 | 1.6 |
| Three built-in shader modules (naga parse and validate) | 5.8 | 6.4 | 8.5 |
| Two material pipelines (naga MSL output and Metal compile) | 2.4 | 626.6 | 489.3 |
| Rest of encode, upload, submit and present | 3.5 | 3.3 | 5.0 |
| Total after engine init | about 150 | about 790 | about 1,400 |

Warm runs relaunched with the Metal cache populated. The nonce changed a WGSL literal on each launch to make Metal compile new MSL on a warm device. For the fresh-install runs the app was uninstalled and reinstalled to clear its cache. A five-launch median from the uninstrumented build was within run-to-run variation of the instrumented build. A separate historical fresh-install experiment with a tiny prewarm shader shifted about 115 ms of compiler startup into the activation wait on the simulator.

A headless Mac probe used one 1206 × 2622 frame with MSAA 4 and the same scene content. The cold first-frame medians were 457 and 465 ms with naga at optimization levels 3 and `z`, respectively, over five runs per profile. Metal's runtime compile accounted for roughly 94% of the cold frame.

The simulator timings describe its host GPU compiler. In the historical iPhone 18 Pro records, process start to first present was about 586 ms for Rust and 160 ms for Unity. The available marks left about 505 ms between the Rust scene load and first present without a phase breakdown. The subsequent iPhone prewarm comparison recorded the new marks on a different build. Repeated cold-device measurements are still needed to determine how much time is spent in device open and first-frame compilation. See [Phase 3 iPhone prewarm comparison](#phase-3-iphone-prewarm-comparison).

### iOS simulator

The smoke test records the frame timing fields to verify that both CPU and GPU timings are available on the simulator. Simulator measurements describe the simulator run.

#### Phase 2 frame timing comparison

The iPhone 18 Pro simulator (iOS 27.2, Xcode 27.2) ran the 22-step demo self-test in three fixed pairs, in Phase 1/Phase 2, Phase 2/Phase 1, then Phase 1/Phase 2 order. Each run used the same prebuilt app for its phase. SHA-256 checks verified the installed binaries. The scene and render settings matched, and the upload budget was off. Timing comes from the self-test's final `snapshot.renderStats`.

| Metric | Historical Phase 1 range (µs) | Paired Phase 1 median (µs) | Paired Phase 2 median (µs) | Median paired change (µs) |
|---|---:|---:|---:|---:|
| CPU p50 | 928–1,196 | 1,420 | 1,384 | −57 |
| CPU p95 | 1,368–2,294 | 2,472 | 2,275 | −197 |
| GPU p50 | 264–276 | 380 | 366 | −14 |
| GPU p95 | 362–400 | 525 | 480 | −51 |

The Phase 2 medians for CPU p50, GPU p50 and GPU p95 exceeded the original historical ranges. The contemporary paired results were accepted for Phase 2. All four contemporary Phase 1 medians also exceeded their historical ranges, and all four median paired changes were lower on Phase 2. The cause of the difference from the historical runs remains undetermined.

#### Phase 3 frame timing comparison

The iPhone 18 Pro simulator (iOS 27.2, Xcode 27.2) ran the Debug demo in three matched pairs, in Phase 2/Phase 3, Phase 3/Phase 2, then Phase 2/Phase 3 order. Each run reused the prebuilt demo for its phase, with installed binary hashes checked, matching scene and render settings, and the upload budget off. All six runs passed the 22-step self-test with zero lifecycle violations, dropped frames and queued errors. The measurements come from each final `snapshot.renderStats`.

| Metric | Historical Phase 2 range (µs) | Matched Phase 2 median and range (µs) | Matched Phase 3 median and range (µs) | Median paired change (µs) |
|---|---:|---:|---:|---:|
| CPU p50 | 1,147–1,408 | 1,205 (1,041–1,417) | 1,292 (1,165–1,535) | +251 |
| CPU p95 | 2,049–2,388 | 2,347 (1,955–2,349) | 2,184 (2,079–2,540) | −165 |
| GPU p50 | 248–380 | 321 (295–376) | 341 (311–389) | +20 |
| GPU p95 | 376–480 | 488 (459–509) | 514 (507–544) | +48 |

The Phase 3 CPU p50, CPU p95 and GPU p50 medians fell within both Phase 2 ranges. GPU p95 exceeded both ranges and was higher in all three pairs, by 56, 5 and 48 µs. The unmodified Phase 2 baseline's own GPU p95 median also exceeded its historical range. The simulator GPU p95 result missed the acceptance criterion and was accepted as a Phase 3 deviation. Three pairs are insufficient to attribute the change to Phase 3.

In follow-up simulator diagnostics, the fixed-scene comparison showed a median paired GPU p95 increase of 47 µs, while repeated launches of the same binary varied by as much as 184 µs. In the instrumented fixed scene the full candidate's paired median increase was 10.5 µs, with two increases and two decreases. The median absolute difference between launches of the same binary was 23 µs. All 6,144 sampled GPU frames in the instrumented run used Metal timestamps. The prewarm and startup-mark switches produced mixed GPU p95 changes, leaving the cause of the original demo result unresolved.

#### Phase 4 frame timing comparison

The iPhone 18 Pro simulator (iOS 27.2, Xcode 27.2) ran three pairs of the prebuilt Debug demo in baseline/candidate, candidate/baseline, then baseline/candidate order. The baseline source fingerprint `9bd230b9a5dc` matched clean Phase 3 merge `2983968`. Its stamp recorded `73c2d49`, the original build's checkout before the Phase 3 merge. The Phase 4 candidate embedded the staged source fingerprint `41890d64a989`. Both builds used SDK 27.2, and paired launches used identical options with texture stress and upload budgeting disabled.

| Metric | Historical Phase 3 range (µs) | Phase 3 baseline median and range (µs) | Phase 4 median and range (µs) | Median paired change (µs) |
|---|---:|---:|---:|---:|
| CPU p50 | 1,165–1,535 | 1,476 (1,399–1,527) | 1,366 (1,328–1,424) | −52 |
| CPU p95 | 2,079–2,540 | 2,216 (2,203–2,443) | 2,391 (1,991–2,394) | −49 |
| GPU p50 | 311–389 | 413 (354–418) | 372 (368–412) | −1 |
| GPU p95 | 507–544 | 520 (509–529) | 541 (525–572) | +21 |

All candidate medians at the final self-test snapshot fell within the historical Phase 3 ranges. GPU p95 rose 4.0% and went up by 16, 43 and 21 µs in the three final pairs. The candidate median was 12 µs above the highest current baseline sample, and the second pair's 572 µs exceeded both ranges. This missed the Phase 4 criterion of unchanged frame timing. The project accepted the GPU p95 deviation for Phase 4.

At the earlier `present-128` checkpoint, GPU p95 also rose in all three pairs (+45, +12 and +22 µs). At the tiled-lighting-off checkpoint it fell in all three (−113, −60 and −15 µs). The final snapshot came roughly one second and 60 frames later, so its rolling window of up to 128 samples still included earlier feature tests. GPU completion can lag the CPU sample window. The logs contain aggregate percentiles and lack per-frame timing-source, host-load and thermal data. The simulator framework builds omit glTF. The Phase 4 change on the existing scene mesh path wraps the owned mesh in an `Arc` before validation. Renderer passes, submission and frame-time collection are the same in both builds. The mixed checkpoints and available telemetry leave the cause unresolved.

#### Swift image conversion

The iPhone 18 Pro simulator (iOS 27.2, Apple M5 Pro host) measured the standalone CPU conversion used by `makeTexture(cgImage:)` for 2048 × 2048 images. For each format, 32 interleaved measurements after four warm-up pairs produced the medians below. All paired outputs matched byte for byte.

| Source | Debug scalar (ms) | Debug Accelerate (ms) | Release scalar (ms) | Release Accelerate (ms) |
|---|---:|---:|---:|---:|
| Opaque | 22.059 | 3.366 | 4.357 | 3.109 |
| Straight alpha | 783.977 | 3.702 | 9.721 | 3.785 |
| Premultiplied alpha | 777.907 | 35.183 | 9.757 | 5.051 |

Both paths include the Core Graphics redraw. The new path uses vImage to un-premultiply the pixels. Premultiplied sources also need a scan to preserve colour stored under zero alpha.

A separate simulator probe timed the public `makeTexture(cgImage:)` call through successful enqueue for the same three 2048 × 2048 image formats. The timer covered conversion and queue admission without drawing a frame. Each timed call used a fresh engine that was created before the timer started. Debug and release Swift builds each linked the corresponding phase's release Rust archive. Within each format and build configuration, the probe alternated which phase ran first and recorded 32 calls per phase after four warm-up pairs. Separate untimed capture runs compared all 16 MiB of RGBA8 data passed to the C API for each format. Every comparison was byte-identical.

| Source | Debug Phase 1 (ms) | Debug Phase 2 (ms) | Release Phase 1 (ms) | Release Phase 2 (ms) |
|---|---:|---:|---:|---:|
| Opaque | 21.523 | 3.915 | 4.901 | 4.124 |
| Straight alpha | 788.188 | 4.345 | 9.787 | 4.239 |
| Premultiplied alpha | 785.547 | 35.422 | 9.210 | 4.667 |

#### Apple host upload stress

Six iPhone 18 Pro simulator runs loaded three 4096 × 4096 RGBA8 textures (64 MiB each at the base level). The Phase 1 baseline used a scratch build of `62eddb9`, instrumented to count bytes at the scene painter's upload flush and equipped with the same no-mipmap control. Phase 2 reports the peak through `renderStats.uploadPeakKiB`. All runs recorded zero dropped frames, setup errors and render errors. See [how to run the demo stress workload](../examples/ios-demo/README.md#upload-stress).

| Stress texture layout | Phase 1, budget off (KiB) | Phase 2, budget off (KiB) | Phase 2, 16 MiB budget (KiB) | Workload threshold with budget (KiB) |
|---|---:|---:|---:|---:|
| Default mipmaps | 262,746 | 262,746 | 87,983 | ≤ 104,790 |
| `--stress-no-mipmaps` | 197,210 | 197,210 | 66,137 | ≤ 81,920 |

The default-mipmap threshold adds the 16,384 KiB target, a 65,536 KiB command that crosses the target, 21,846 KiB for the generated mip levels of that texture (rounded up), and a fixed 1,024 KiB allowance for other demo and renderer writes. That 1 MiB allowance rounds up the 602 KiB residual from the unbudgeted no-mipmap run (197,210 KiB minus three 65,536 KiB base levels). The independent no-mipmap control keeps the target plus crossing command threshold of 81,920 KiB. Both budgeted peaks met the thresholds for this workload. With the budget off, the Phase 2 peaks matched the Phase 1 peaks in whole KiB.

#### Peak footprint of refused payloads

An arm64 iOS simulator probe called the C API with approximately 464 MiB already queued against the 512 MiB limit. With no surface attached, the queue stayed full enough to refuse the roughly 64 MiB test payload. The probe used the same prepared input on both builds and verified the refusal status and both byte counts. Each operation ran in a fresh process three times per build with alternating build order. The memory result is the kernel's lifetime physical footprint peak after the call minus its current physical footprint just before the call. The probe checked that the pre-call peak was within 0.5 MiB of that baseline. A separate 80 MiB allocation touched page by page verified that the kernel recorded a transient peak even after the pages were unmapped.

| Refused call | Payload (bytes) | Phase 1 peak increase (bytes) | Phase 2 peak increase (bytes) |
|---|---:|---:|---:|
| Buffer creation | 67,108,864 | 67,158,064 | 0 |
| Buffer update | 67,108,864 | 67,158,064 | 0 |
| Vertex update | 67,108,864 | 67,158,064 | 0 |
| Instance update | 67,108,800 | 134,316,128 | 0 |

Every repetition gave the same peak increase for its operation and build. The Phase 1 instance update held both a copy of the C payload and a converted instance array before checking the queue. Its peak was about 128 MiB, or two payloads, outside the probe's predeclared one-copy expectation. Every Phase 2 refusal met the zero-growth check.

### iOS device

The following demo observations are from one iPhone 18 Pro (iOS 27.2.1, Debug build). Later sections give Metal traces for [the optional passes](#gpu-time-of-the-optional-passes-iphone-18-pro) and the [light grid benchmark](#light-grid-on-iphone-18-pro).

- In continuous mode, the demo scene (8 draw calls, 79 instances, 9 786 triangles, MSAA 4) was presented at 120 frames per second (ProMotion), which is the display's refresh rate.
- In on-demand mode an idle scene committed no command buffers.
- In a session of about 4.3 minutes (recorded on `wgpu` 30.0.2, 7 command buffers per frame) that included app switches, a lock and unlock and a rotation, 26 018 frames were presented and 182 126 command buffers were committed, with none ending in an error.

> **8 command buffers per presented frame.** The Apple host commits 8 Metal command buffers for every presented frame on `wgpu` 31.0.1 (measured on the physical device; `wgpu` 30.0.2 committed 7). All eight are created by wgpu 31.0.1 for one render pass, one set of uploads, one submit and one present: the render pass itself, wgpu-core's barrier buffer inserted before a pass, one buffer for all of the frame's queue writes (however many there are), wgpu-core's hoisted-barrier buffer (`(wgpu internal) PendingWrites Transit`) placed ahead of pending writes, a transition buffer per submitted command buffer, a signal buffer that ends the submit, a second empty submit made at present time for the surface texture's transition, and the buffer that presents the drawable. None is created by this engine beyond the single render pass and the single upload step, so the count cannot be reduced without changing wgpu. Its cost was not measured.

#### Phase 3 iPhone prewarm comparison

One iPhone 18 Pro (iOS 27.2.1) ran a single signed Release probe build linked with the `dist-naga-z` engine. The probe rendered a fixed S09 pose at 1× density and 1,206 × 2,622, with a 60 fps target, 4× MSAA, seven draws, 87 instances and 3,646 triangles. The six process launches used one installation and three prewarm off/on pairs in off/on, on/off, then off/on order. Each launch warmed for 193–195 frames and drained after 256–258 measured steady frames. All six passed, with eight completed command buffers per measured frame, no frames in flight at readout, zero lifecycle violations and nominal thermal readings.

| Metric | Pair 1 | Pair 2 | Pair 3 | Median paired change |
|---|---:|---:|---:|---:|
| Process start to first present (ms) | Provisional | −4.05 | −18.80 | −11.42 |
| Configure to epoch open (ms) | −163 | −1 | −17 | −17 |
| Configure to device open (ms) | −475 | −1 | −20 | −20 |
| Configure to first present (ms) | −775 | −5 | −17 | −17 |
| Steady CPU p50 (µs) | −62 | −22 | −4 | −22 |
| Steady CPU p95 (µs) | −17 | −34 | +16 | −17 |
| Steady GPU p50 (µs) | −1 | +4 | 0 | 0 |
| Steady GPU p95 (µs) | 0 | +7 | +5 | +5 |

Each difference is prewarm on minus off. The first off launch was the only launch immediately after install. It observed frame 2, yielding a 1,146.52 ms process-start upper bound. All other launches observed frame 1. The first pair's host first-present marks were 1,064 ms off and 289 ms on. The first-after-install launch position was confounded with the switch setting, and the Metal cache state was unobserved. With that pair excluded, the median paired first-present changes were −11 ms from configuration and −11.42 ms from process start. Process-relative time estimates submission for presentation using the real-time conversion described in [Apple host startup](#apple-host-startup).

Prewarm remains on by default. The two later pairs reached first present earlier with prewarm on. The median paired increase in steady GPU p95 was 5 µs across all pairs, about 0.39% of the 1,287 µs off median. The production ABI reports no prewarm completion or per-sample GPU timing source. Its GPU percentiles can include Metal durations or handler spans. Ring depth and GPU frequency were unobserved. These measurements cover one phone and one fixed scene.

#### Measuring on the iPhone

The render thread's CPU time on an iPhone depends on where the system runs it, and that is decided per launch. On the iPhone 18 Pro the same build ran the 10 000-node grid's frame in about 1.3 ms when mostly on performance cores and about 2.1 ms when mostly on efficiency cores (render thread time per frame under System Trace), and every section of the frame moved together ([verification.md](verification.md#device-b1-at-10-000-nodes-core-placement)). A median of raw CPU µs across launches therefore measures that lottery as much as the code.

- Interleave the builds launch by launch in rotating order, with pauses between launches and an idle phone before the first; use many launches per build.
- Classify every window by its placement before comparing: either by a section the change does not touch (in the grid, `select_lods` below 35 µs is the fast state), or by the core type of the render thread in Instruments' System Trace. Compare builds only within the same state, and report how often each build reached it.
- Alternatively measure what the user sees: frame pacing (presents per display tick, missed deadlines) and wall time per frame, rather than CPU µs.
- Tracing changes the scheduling: a pattern seen untraced may not reproduce under System Trace, and the reverse.

#### GPU time of the optional passes (iPhone 18 Pro)

Measured on one iPhone 18 Pro (A20 Pro GPU, iOS 27.2.1) with a Release build of the demo (`feat/ios-render-features`, after the level-of-detail bias commit), each configuration in a separate launch with `--bench-phase NAME`. The demo renders continuously at the display's 120 Hz with its own scene (14 draw calls per frame in the device self-test's final snapshot, one more with the translucent pane; MSAA 4; the native-Metal ring and tile kernel included in every row). Instruments recorded a Metal System Trace of each launch from the command line (`xcrun xctrace record --template 'Metal System Trace' --instrument os_signpost --time-limit 16s --launch -- <bundle id> --bench-phase NAME`). The demo marks a 5 s window, starting 3 s after the host runs and 2 s after the configuration is applied, with an `os_signpost` interval named `bench-phase`; the figures are the demo's GPU intervals (all channels, nesting level 0) inside that window: their union divided by the number of GPU frames in it, and the part on the compute channel. Each configuration ran twice (run 1 / run 2), in the order of the table, with the baseline also run at the end of each run.

| Configuration | GPU busy per frame | Compute per frame | Frames per second |
|---|---:|---:|---:|
| Baseline (no optional pass) | 1.228 / 1.228 ms | 0.007 / 0.005 ms | 120 / 120 |
| Depth prepass | 1.746 / 1.752 ms | 0.005 / 0.005 ms | 120 / 120 |
| Ambient occlusion (runs the prepass) | 1.483 / 1.354 ms | 0.003 / 0.002 ms | 120 / 120 |
| Coarser level of detail for one sphere | 1.213 / 1.212 ms | 0.007 / 0.005 ms | 120 / 120 |
| Occlusion culling | 4.988 / 5.105 ms | 3.465 / 3.544 ms | 120 / 120 |
| Tiled lighting (no local lights) | 4.330 / 4.992 ms | 2.549 / 2.516 ms | 120 / 120 |
| Translucent pane, sorted | 1.250 ms / no data | 0.005 ms / no data | 120 / no data |
| Translucent pane, order-independent | 1.556 / 1.604 ms | 0.005 / 0.009 ms | 120 / 120 |
| All of them | 8.033 / 7.883 ms | 6.691 / 6.563 ms | 120 / 120 |
| Baseline, at the end of the run | 1.230 / 1.267 ms | 0.007 / 0.008 ms | 120 / 120 |

How to read it:

- **This is one device, one scene and two runs.** The baseline repeated within 0.04 ms, but no other variance was measured. Nothing here predicts another device or a larger scene.
- **GPU busy time is not the frame time.** It is the time the GPU spent on the demo's work in a frame. Every configuration still presented 120 frames per second. With everything on, the GPU was busy for 96.5% (run 1) of the 8.33 ms a frame lasts at 120 Hz, so a heavier scene would miss frames.
- **The GPU's performance state was not the same in every row.** A later run found the rows with ambient occlusion measured at the Maximum state and the others at the Minimum state ([below](#ambient-occlusion-below-the-depth-prepass)). Other processes also used the GPU at the same time: about 1% of the window in most rows, but 7.8% in run 1 of ambient occlusion and 15% in run 2 of tiled lighting, the row whose two runs differ most. Ambient occlusion measured less than the depth prepass alone in both runs; see [below](#ambient-occlusion-below-the-depth-prepass) for what the traces show.
- **Occlusion culling and tiled lighting cost most, on the compute channel.** For this scene of about 14 draw calls they added about 3.5 ms and 2.5 ms of compute per frame, more than the whole baseline frame. They only pay with many more draws or local lights; tiled lighting had no local light to cull here. These figures predate the changes described [below](#compute-of-occlusion-culling-and-tiled-lighting-macos); see [after the compute changes](#after-the-compute-changes-iphone-18-pro) for the device figures since.
- **The second `glass-sorted` launch produced no data**: the analysis found no `bench-phase` interval in its trace, which was much smaller than the others. That row has one run.
- **The trace itself has a cost**, which was not measured. Instruments keeps only the last few tens of seconds of signposts in such a trace, which is why each configuration runs in its own launch.

#### Ambient occlusion below the depth prepass

Ambient occlusion runs the same depth prepass and adds two full-screen passes, yet both runs measured less GPU time for it (1.48 and 1.35 ms) than for the prepass alone (1.75 ms). The GPU did not run at the same speed in the two configurations. The later run [below](#after-the-compute-changes-iphone-18-pro) also exported Instruments' GPU performance-state table: in every window with ambient occlusion on (alone, and in "all") the GPU was in the *Maximum* performance state throughout, and in every other window in the *Minimum* state. Instruments marks both states as induced. What chose them was not established: neither the demo nor the engine sets a performance state, and occlusion culling kept the GPU busy for 60% of the window at the Minimum state. So the rows with ambient occlusion were measured at a higher GPU clock than the others, and they are not comparable with them; only rows measured in the same state are, and even within one state the speed can change ([see below](#tiled-lighting-with-local-lights-iphone-18-pro)). The ambient-occlusion configuration did draw the prepass (7 prepass draws and 2 occlusion passes in the simulator's bench log), and on a Mac (whose traces showed the Minimum state throughout) it cost more than the prepass alone.

#### Compute of occlusion culling and tiled lighting (macOS)

To find where the compute time of these two passes goes, a scratch program (not in the repository) rendered a scene of 13 draw calls (a ground slab and 12 objects, PBR, `Engine::new_headless`) at the iPhone 18 Pro's 1206 × 2622 (12 464 light tiles) with MSAA 4, waiting for each frame, on an Apple M5 Pro (macOS 27.3, Release build). Each configuration ran about 800 frames under a Metal System Trace; the compute figures are medians per frame over the last three quarters of them. The span is the median, over 300 frames, of GPU timestamps from the start of the depth prepass to the end of the main pass (`RenderStats::gpu_main_pass_time`), which includes every compute pass except the first culling pass. One machine, one scene; the before and after runs were made one after the other on an otherwise idle GPU.

| Configuration | Compute per frame, before → after | Largest compute pass, before → after | Prepass to main pass, before → after |
|---|---:|---:|---:|
| Occlusion culling | 495 → 245 µs | 462 → 212 µs (Hi-Z build) | 0.790 → 0.530 ms |
| Tiled lighting, 4 local lights | 303 → 203 µs | 297 → 198 µs (light culling) | 0.694 → 0.591 ms |
| Tiled lighting, no local light | 289 → 6 µs | 283 µs → none | 0.565 → 0.280 ms |
| Depth prepass alone (for reference) | | | 0.281 → 0.280 ms |

Where the time went, read from single frames of traces (with each pyramid level in a pass of its own); the table has the medians:

- **Occlusion culling: the first pyramid level.** Building level 0 (half the target size) from the multisampled depth buffer took 414-418 µs of about 490 µs. The ten smaller levels took about 5 µs each (24 and 10 µs for the first two), the first culling pass about 6 µs and the second about 13 µs for 13 instances; the second prepass phase, which loads and stores the depth buffer, about 6 µs. With one sample instead of four, level 0 took 48 µs: four times the data, eight and a half times the time. Unrolling its loops over pixels and samples changed nothing (414 µs), so the cost is in how the samples are read. With one thread per pixel instead of one per level-0 texel, so that neighbouring threads read neighbouring pixels, it took 171 µs. That is the change: `build_halves` makes level 0 when the target's width and height are even (each texel then covers exactly 2 × 2 pixels), and the per-texel build stays for odd sizes and the other levels. A test renders a different depth into every sample and checks that both builds give the same level 0, bit for bit.
- **Tiled lighting: the tile planes.** Every one of the 256 threads of every tile worked out the tile's four planes and depth bounds (13 unprojections), although only the threads that test a light use them. Doing that only in those threads took the pass from 281 to 174 µs with no light and from 295 to 197 µs with 4. Replacing the two shared atomics per thread for the tile's depth range with a two-stage reduction in workgroup memory made it slower (545 µs) and was not kept.
- **Tiled lighting without local lights is skipped.** The shaders read the tiles only when `frame.local_light_count.y` is above 0, so a frame without local lights now skips the culling pass; the tile texture keeps whatever an earlier frame left in it, and `RenderStats::light_tiles` still counts the target's tiles. The prepass still runs, so switching lights on and off does not reallocate the depth buffer. This was the case of the iPhone table's tiled-lighting row (the host has no local lights yet).
- **What is left** is mostly reading every sample of the multisampled depth buffer, which both passes need for exact results (about 200 µs each here). Not changed: one dispatch per pyramid level, the culling passes and the second prepass phase, a few microseconds each here.

The pixels are unchanged: the workspace tests compare every culled and tiled frame with an unculled, untiled one. Instruments reported the Mac's GPU in the Minimum performance state (induced) throughout these traces; the timestamp spans, taken without a trace, agree with the traced figures.

#### After the compute changes (iPhone 18 Pro)

The same iPhone 18 Pro (iOS 27.2.1) and method as the table above, with Release builds of the demo before (`feat/ios-render-features`) and after the changes, both installed under the same bundle identifier. The two builds were alternated phase by phase (before, then after), in two rounds; each launch recorded its own trace. The traces' GPU performance state is shown for each row: it was the same for both builds of a phase, and differs between phases, so compare before with after within a row, not rows with each other.

| Configuration | GPU state | GPU busy per frame, before → after (round 1 / round 2) | Compute per frame, before → after | Frames per second |
|---|---|---:|---:|---:|
| Baseline (no optional pass) | Minimum | 1.224 / 1.222 → 1.225 / 1.230 ms | 0.007 / 0.006 → 0.007 / 0.007 ms | 120 |
| Depth prepass | Minimum | 1.774 / 1.783 → 1.773 / 1.923 ms | 0.007 / 0.009 → 0.006 / 0.030 ms | 120 (111 in round 2 after) |
| Ambient occlusion | Maximum | 1.364 / 1.361 → 1.375 / 1.398 ms | 0.002 / 0.003 → 0.003 / 0.003 ms | 120 |
| Occlusion culling | Minimum | 5.035 / 4.941 → 3.297 / 3.310 ms | 3.453 / 3.422 → 1.486 / 1.493 ms | 120 |
| Tiled lighting (no local lights) | Minimum | 4.108 / 4.244 → 1.790 / 1.784 ms | 2.342 / 2.504 → 0.009 / 0.007 ms | 120 |
| All of them | Maximum | 7.981 / 7.947 → 1.948 / 1.932 ms | 6.651 / 6.636 → 0.442 / 0.444 ms | 120 |

- **Occlusion culling** spends 57% less compute per frame (3.44 → 1.49 ms) and the GPU is busy a third less (about 5.0 → 3.3 ms). The fragment channel's share grew from about 1.5 to 1.73 ms, the same as with the prepass alone: the fragment work is unchanged, and how the channels' intervals overlap is not a measure of work.
- **Tiled lighting without local lights** no longer runs its culling pass: the frame costs what the prepass alone costs (about 1.78 ms).
- **All of them** went from 96% of the 8.33 ms frame to 23% (at the Maximum state of that row). Its compute fell from 6.6 to 0.44 ms: the light culling is skipped (no local lights), and the culling passes take much less at the Maximum state than the 1.49 ms they take at the Minimum one. Before the change, this row's 6.6 ms of compute at the Maximum state was more than its two passes took alone at the Minimum state (3.4 + 2.4 ms), so the old builds did not speed up with the clock; why was not investigated (reading the multisampled depth buffer one texel per thread may have been limited by memory rather than by the GPU's clock).
- **Round 2 of the prepass after the change** had other processes on the GPU for 6.5% of the window and presented 111 frames per second; its 1.923 ms is not comparable with the rest.
- Not measured: any configuration without a trace running.

#### Tiled lighting with local lights (iPhone 18 Pro)

The host gains local lights on `feat/ios-local-lights` (`2623008`), so for this measurement that branch was merged into both builds above (the merges were clean, and the `engine-render` tests passed on the merged tree), and two bench phases were added to the demo for it: `local-lights` adds the self-test's five local lights (four ranged point lights and a ranged spot light) with no optional pass, and `tiled-local-lights` adds them with tiled lighting on. Both phases are now part of the demo's bench (`--bench-phase local-lights` and `--bench-phase tiled-local-lights`); the `tiled-lighting` and `all` phases still run without local lights, so they measure the prepass and no light culling. Same device, method and alternation as above, two rounds; every window was in the Minimum performance state, and the simulator showed `local_lights` 5 in both phases and 12 464 tiles in the tiled one.

| Configuration | GPU busy per frame, before → after (round 1 / round 2) | Compute per frame, before → after |
|---|---:|---:|
| Baseline (no optional pass) | 1.227 / 1.226 → 1.225 / 1.226 ms | 0.006 / 0.006 → 0.006 / 0.006 ms |
| Five local lights, forward loop | 2.890 / 2.896 → 2.893 / 2.894 ms | 0.006 / 0.008 → 0.007 / 0.006 ms |
| Five local lights, tiled lighting | 4.916 / 4.944 → 4.833 / 4.777 ms | 2.205 / 2.211 → 1.628 / 1.590 ms |

The busy time fell less than the compute did, and the fragment channel grew (2.68 → 3.15 ms). One more launch of each build, whose GPU intervals were kept, shows why, frame by frame (each frame runs the prepass, the light-culling pass and the main pass one after the other):

- **Before the change, the launch ran at two speeds.** In 369 of its 609 frames the culling pass and the main pass were both about a quarter faster (median 1.98 and 1.95 ms) than in the other 240 (2.60 and 2.60 ms); the two durations correlate (0.71). After the change, 588 of 599 frames ran at the slower speed. Instruments reported the Minimum state throughout both launches, so the state table does not capture every change of the GPU's speed.
- **At the same speed, the culling pass takes 40% less and the main pass is unchanged:** in the slower frames, the culling pass went from 2.60 to 1.56 ms (median) and the main pass stayed at 2.60 ms (2.60 before). The prepass was 0.49 → 0.50 ms.
- **Tiled lighting does not pay in this scene.** With five ranged lights the forward loop costs about 1.7 ms of GPU time per frame over the baseline; tiled lighting costs about 3.6 ms, as its culling pass alone (about 1.6 ms) costs nearly as much as the lights' whole forward loop, and the prepass it needs adds about 0.5 ms. It is meant for many more lights per frame than the forward loop's 16.

Because of the speed change within the Minimum state, figures from different launches agree only as far as their frames ran at the same speed; the alternation of the builds and the two rounds are what the comparisons above rely on.

#### Light culling grid

Tiled lighting used to cull per 16 × 16 pixel tile in a compute pass over the depth prepass, and on the iPhone 18 Pro it was slower than the plain loop: in the S07 scene of the Unity comparison (24 × 24 ground, 25 pillars, 16 point lights of range 6.5, 1206 × 2622, MSAA 4) forcing it on took S07-16 from 4.73 to 6.82 ms of GPU time per frame. On the M5 Pro, in an S07-like headless scene (Lambert, main-pass GPU time), the parts came apart like this:

| Configuration | 0 lights | 16 lights | 64 lights |
|---|---:|---:|---:|
| Plain loop (16 lights at most) | 0.127 ms | 0.471 ms | 0.510 ms (16 shaded) |
| Depth prepass only | 0.227 ms | 0.558 ms | |
| Tiled lighting (prepass, tile culling, tile loop) | | 0.766 ms | 1.715 ms |

The prepass alone added about 0.1 ms (storing and reloading the MSAA 4 depth on a tile-based GPU), the culling pass about 0.25 ms, and the tile loop shaded nearly as many lights per pixel as the plain loop: with 16 × 16 pixel tiles bounded by depth, a pixel of S07-16 was in the lists of about 8 lights against the 5.6 that reach it (64 lights: 31.6 against 22.4). Scanning with subgroup operations, reading the lights from the frame uniform, or leaving out the shadow call changed little (0.72 to 0.77 ms). On the iPhone the culling pass took about 1.6 ms and the prepass about 0.5 ms ([above](#tiled-lighting-with-local-lights-iphone-18-pro)).

The grid replaces both. The CPU builds it (64 × 64 columns over the two widest axes of the lights' bounds, 64 slabs over the narrowest, each light's sphere grown by 0.1% and an eighth of a cell, marked in double precision), so a fragment reads two texels and loops over the lights of its column that are also in its slab. Lights are still summed in index order and a light the grid leaves out is one whose contribution was exactly 0, so no pixel changes: `tests/gpu_light_loop.rs` (`light_grid_changes_no_pixel`) compares the image with and without the grid at MSAA 1 and 4, with and without tiled lighting and local shadows, for 3 to 150 lights, and checks that a grid shifted by 8 cells does change pixels; `tests/gpu_tiled_lighting.rs` checks at every pixel that every light that reaches it is listed. The grid is not used with fewer than 3 lights or when the average light covers more than 60% of the grid's area, where it would cull little. Main-pass GPU time on the M5 Pro, same scene:

| Configuration | Before | Grid |
|---|---:|---:|
| 0 lights | 0.127 ms | 0.130 ms |
| 16 lights, plain loop | 0.471 ms | 0.339 ms (−28%) |
| 64 lights, tiled lighting | 1.715 ms | 1.291 ms (−25%) |
| 16 lights of range 100 (grid not used) | 0.603 ms | 0.608 ms |

Reading the tiled lights from a storage buffer instead of the uniform took a further 18% off the 64-light case (1.064 ms); it is not done, because the default downlevel limits allow only 4 storage buffers per shader stage and custom materials may use all 4.

##### Light grid on iPhone 18 Pro

The Release Rust candidate `candidate-light-grid` (`22d4796`, `dist-naga-z`, app fingerprint `c0ab8908cda0`) was measured on 2026-12-17 with Metal System Trace. The three runs per density alternated 16 and 64 lights, with a 60 fps target, MSAA 4, 1 s warm-up, 1 s settle and 3 s measurement window. All six runs had nominal thermal state, valid benchmark window signposts, matching scene hashes, 4 096 light grid columns and the expected light counts. See [the iOS benchmark suite](../benchmarks/unity-ios/README.md).

| S07 scene | Historical colour-matched Rust | Grid median (range) | Change | Historical Unity Forward+ |
|---|---:|---:|---:|---:|
| 16 lights | 4.250 ms | 3.233 ms (3.232–3.240 ms) | −23.9% | 3.218 ms |
| 64 lights | 7.475 ms | 7.294 ms (7.223–7.540 ms) | −2.4% | 6.199 ms |

The table reports GPU busy time per frame. The colour-matched Rust and Unity controls were recorded in earlier sessions, so the comparison is provisional and lacks a same-session paired control. The S07-16 difference from Unity is 0.46%, too small to rank the engines. At 64 lights the grid median was 1.095 ms (17.7%) above the historical Unity median. The S07-64 Rust ranges overlap and this density has no image gate, so the Rust change is inconclusive and the Unity gap is provisional.

The in-app capture passed the S07-16 gate against the stored Unity cluster-loop reference (SSIM 0.999930, minimum tile SSIM 0.999957, coverage delta 0), along with all four S02 and all twelve S09 checkpoint comparisons. All 17 Rust PNGs were byte-identical to the stored colour-matched Rust captures.
