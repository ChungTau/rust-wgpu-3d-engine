# Performance

This document lists the design decisions in the renderer that matter for performance, then the measurements taken so far. Numbers exist for one machine only (macOS, below). Nothing here is a comparison with another engine, and headless numbers say nothing about a phone.

## Design decisions

**Transient MSAA and depth attachments.** The multisampled colour texture and the depth texture are created with `TRANSIENT_ATTACHMENT` usage and are never stored: the MSAA colour is resolved into the target and stored as `Discard`, and depth is cleared and discarded. On tile-based GPUs (Apple, mobile) such attachments can live in tile memory and cost no bandwidth. They are allocated once and reallocated only when the target size, formats or sample count change. The depth prepass and ambient occlusion are the exceptions: with either, depth is stored for the main pass (and, for ambient occlusion, sampled), so the depth texture is an ordinary one. If a device rejects a multisampled format, the sample count steps down (8, 4, 2, 1).

**One instance buffer, written once per frame.** All instance records of the frame (a 4x4 matrix and a tint, in the order of the sorted draw list) are written into a single vertex buffer through the upload queue. The buffer grows geometrically (at least doubling) when a frame needs more and is otherwise reused.

**Draw-list reuse and no per-frame allocation in the steady state.** The draw list, the upload arena and every other scratch vector keep their capacity across frames. Encoding an unchanged scene allocates nothing in this crate (wgpu itself allocates while recording commands). `Renderer::scratch_growth_events()` counts frames in which any scratch buffer had to grow, and tests assert it stays constant.

**Frustum culling.** Before a node becomes a draw item, its mesh's bounds, transformed by the node's transform, are tested against the six planes of the camera's view volume (`engine_core::Frustum`); a node entirely outside is skipped and counted in `RenderStats::nodes_culled`. The test is conservative (a box that only grazes the volume near an edge or corner is drawn), so culling never changes a pixel. It applies only where the bounds are known to be right: nodes drawn with a built-in shader, not instanced, whose mesh is `MeshUsage::Static`. Custom shaders can place vertices anywhere, instanced nodes would need the union of every instance, and dynamic meshes change vertices without updating their bounds, so those are always drawn. `RenderSettings::frustum_culling` (on by default) and `Node::cull` turn it off.

**Sorting and batching.** Visible nodes become draw items. Opaque items are sorted by pipeline, then material, then mesh, to minimise state changes. Blended items follow, sorted back to front by the distance to the centre of their bounds (the node's origin where the bounds are not used, as above). Neighbours with the same pipeline, material and mesh are merged into one instanced draw call, so the draw-call count depends on the number of distinct (pipeline, material, mesh) combinations, not on the number of nodes. In the benchmark below, 1 000 static nodes become 24 draw calls.

**Opaque pipelines carry no blend state.** `BlendMode::Opaque` creates pipelines without a blend state, because on tile-based GPUs any blend state, even "replace", disables hidden-surface removal. Blended modes are drawn after opaque draws with depth writes off.

**Depth prepass (optional).** With `RenderSettings::depth_prepass`, opaque nodes with built-in shaders and no alpha cutoff are drawn depth-only first, with depth-only variants of their pipelines and the main pass's batches; the main pass loads that depth and shades only the front surface of each pixel. Tile-based GPUs already remove hidden opaque fragments within a tile, so the gain there is smaller than on desktop GPUs, while the geometry is processed twice and the depth buffer is no longer memoryless. It is off by default; the benchmark measures it on the 16-light PBR scene, where shading is the cost.

**Screen-space ambient occlusion (optional).** Two full-resolution fullscreen passes between the prepass and the main pass: 21 depth loads per pixel for the occlusion and 16 texel loads for the blur, into two `Rg16Float` textures (8 bytes per pixel). The material shaders read one texel per fragment.

**Pipeline cache.** Pipelines are cached per shader, mesh layout, render state, bind-group-2 layout and target (formats and sample count). Each material also caches its pipeline per mesh layout and target, so the per-node lookup in the steady state is a short linear scan, not a hash. A pipeline that fails to build is cached as failed and reported once, not every frame.

**Deferred uploads without copies.** `Renderer::encode` stages writes. Mesh, texture and storage-buffer bytes are not copied: the upload queue holds reference-counted handles to the scene's CPU copies until the flush. Partial updates (`update_mesh_vertices`, `update_buffer`) write only the changed byte range. Per-frame data (frame globals, instance records, hook writes) goes into one arena whose capacity is reused. See [resource-lifecycle.md](resource-lifecycle.md).

**On-demand rendering.** In `RenderMode::OnDemand`, an unchanged scene with no pending request makes `Engine::render_frame` return before touching the GPU: no acquire, no encode, no submit. This is the largest saving for static or interaction-driven content, because the frame costs nothing instead of a few hundred microseconds. The Apple host has the same mode, where an idle scene acquires no drawable and commits nothing.

**Mipmaps are generated on the CPU, at texture creation.** `add_texture` builds the full chain on the calling thread (box filter, sRGB images filtered in linear space), so the first frame that uses a texture only uploads. The cost moves to creation time (see the 1024x1024 row below); create textures off the render path, and pass `mipmaps: false` if you do not need them.

**Shader guidance.** Avoid module-scope `var<private>` in WGSL: some backends copy it per invocation. The engine's source records it as a measured hazard on Metal; `engine_render::shader::contains_private_var` detects it, and lookup tables belong in `const` declarations. No numbers about this are published here.

**Tiled lighting (optional).** With `RenderSettings::tiled_lighting`, a compute pass after the depth prepass lists the lights that reach each 16 × 16 pixel tile (see [rust-api.md](rust-api.md#tiled-lighting)), and each fragment loops over its tile's lights instead of every light of the frame. The pass costs one workgroup per tile and a test per light and tile; the prepass it needs has its own cost and benefit. It pays with many ranged lights; unbounded lights are in every tile.

**Order-independent transparency (optional, Apple GPUs).** With `RenderSettings::order_independent_transparency`, blended draws of the built-in shaders no longer need sorting (see [rust-api.md](rust-api.md#order-independent-transparency-experimental-apple-gpus)). They are grouped by state and merged like opaque draws, which cuts their draw calls (983 to 25 for the benchmark's 1 000 translucent nodes) and the CPU time to encode them. On the GPU it adds two memoryless colour targets to the main pass, which cost tile memory and no bandwidth, and one full-screen composite. Each translucent fragment writes three targets instead of one. Measure both ways with the benchmark's rows.

**Occlusion culling (optional).** With `RenderSettings::occlusion_culling`, two compute passes test every eligible instance against the view and a depth pyramid of the prepass (see [rust-api.md](rust-api.md#occlusion-culling)). The cost is fixed per frame: two dispatches over the instances, a pyramid build of about a third of the target's pixels at half resolution, a second prepass phase and the CPU work of rewriting the batches' indirect arguments (and, when the batch layout changes, each instance's batch index). It pays when much of the geometry is hidden behind other opaque geometry; in an open scene it is overhead. Measure both ways with the benchmark's rows.

**Levels of detail.** Each frame, every node with a `Lod` gets a level from its distance to the camera (one bounds lookup and a few comparisons per node), shared by the main pass and the shadow passes, so a coarse level also makes its shadows cheaper and the cull distance removes the node from both. Different levels of one mesh are different meshes, so nodes at different levels do not batch together. Nodes without levels cost nothing extra.

**What the renderer does not do.** Frustum culling on the CPU covers only the nodes described above, and occlusion culling (optional, below) only nodes of the depth prepass with static meshes; for the rest, culling is the application's job (`Node::visible`, `Frustum`, `Aabb`, `BoundingSphere`, camera helpers). Materials are still bound per batch (no bindless resources) and each culled batch is its own indirect draw (no multi-draw). Level-of-detail selection is by distance, per node, on the CPU (below); there is no GPU-driven rendering. Draw submission is a single main pass (after the optional depth prepass) on a single thread.

## Measured results

All numbers below were measured with `examples/benchmark` on this machine and configuration:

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
| GPU submission, 1 000 static nodes | 0.397 ms | 150 | `RenderStats::submit_time` (flush + submit) + a blocking `poll(Wait)` |
| Frame encode, 1 000 moving nodes | 0.041 ms | 150 | as above, every node transform updated each frame |
| GPU submission, 1 000 moving nodes | 0.353 ms | 150 | |
| Frame encode, 10 000 instances | 0.037 ms | 150 | 1 draw call, 10 000 instances, 120 000 triangles |
| GPU submission, 10 000 instances | 0.329 ms | 150 | |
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

| Scene | Frame encode (CPU) | GPU submission | Main pass GPU time | Draw calls, instances, triangles |
|---|---:|---:|---:|---|
| 1 000 static nodes | 0.093 / 0.055 ms | 0.558 / 0.464 ms | 0.191 / 0.188 ms | 24, 1 000, 435 576 |
| 1 000 moving nodes | 0.082 / 0.057 ms | 0.544 / 0.473 ms | 0.190 / 0.188 ms | 24, 1 000, 435 576 |
| 10 000 instances | 0.062 / 0.042 ms | 0.543 / 0.470 ms | 0.119 / 0.109 ms | 1, 10 000, 120 000 |
| 4 096 nodes, 512 materials | 0.373 / 0.355 ms | 0.826 / 0.797 ms | 0.395 / 0.394 ms | 512, 4 096, 989 184 |

Each cell gives the first run, then the second. Encode times varied more between the runs than the GPU times did. They are also higher than in the table above (0.041 ms there), but these rows have GPU timing on and differ in OS version and sample count, so the two tables must not be compared row by row; the cost of timing itself was not measured separately. The main-pass time is the GPU's time between the start and the end of the main render pass: draws, MSAA resolve, clears. It excludes uploads, frame hooks, frame stages and everything wgpu adds around the pass, which is why it is well below "GPU submission".

#### Frustum culling

The benchmark's field scene has 8 192 nodes (3 meshes, 8 lit materials) on a 128x64 ground grid, with the camera standing in the grid and looking along it, so most nodes are outside the view. It was rendered with culling on and off, under the same conditions as the GPU-time table above (macOS 27.3, release, 1920x1080, MSAA 4, median of 200 samples after 30 warm-up frames, two runs):

| Field scene | Frame encode (CPU) | GPU submission | Main pass GPU time | Drawn |
|---|---:|---:|---:|---|
| Culling off | 0.258 / 0.258 ms | 0.919 / 0.927 ms | 0.568 / 0.566 ms | 8 192 nodes, 3 571 380 triangles |
| Culling on | 0.124 / 0.127 ms | 0.530 / 0.526 ms | 0.327 / 0.328 ms | 2 687 nodes (5 505 culled), 1 173 744 triangles |

The encode time includes the culling test for every node; the remaining GPU time is mostly the visible geometry and the fixed cost of the pass at this resolution. In the scenes whose nodes are all in view, culling changes little: in the same runs the 1 000-node grid encoded in 0.046 / 0.042 ms with no node culled, and the 512-material scene culled one node (4 095 drawn) and encoded in 0.329 / 0.332 ms.

#### HDR and tone mapping

The 1 000-static-node scene was also rendered with `ToneMapping::Aces` (an `Rgba16Float` scene colour, 4x MSAA resolved into it, then the tone-mapping pass into the `Rgba8UnormSrgb` output), under the same conditions as above (two runs):

| 1 000 static nodes | Frame encode (CPU) | GPU submission | Main pass GPU time |
|---|---:|---:|---:|
| No tone mapping | 0.042 / 0.042 ms | 0.417 / 0.427 ms | 0.186 / 0.186 ms |
| HDR + ACES | 0.047 / 0.047 ms | 0.449 / 0.445 ms | 0.187 / 0.187 ms |

The main pass itself costs the same at this resolution; the tone-mapping pass, which the main-pass timestamps do not include, shows in the submission time, about 0.02 to 0.03 ms more per frame. These are desktop numbers: on a phone the extra full-screen read and write weigh more, which has not been measured.

Example windows, run with `--frames 120` in a 1920x1280 window on a 120 Hz display, showed about 8.1-8.3 ms between presents. That is the display refresh interval: those runs are display-bound, and say nothing about the renderer's own cost.

### How to read the table

- **"GPU submission" includes a blocking wait.** It is `RenderStats::submit_time` (`flush` and `submit`) plus a blocking `poll(Wait)`, so it contains the CPU-GPU round trip as well as GPU execution. It is the latency of one frame in isolation, not the GPU's busy time.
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

### iOS simulator

The simulator was used for functional verification only. No timings were taken.

### iOS device

These are observations from the demo app's diagnostics log on one iPhone 18 Pro (iOS 27.2.1, Debug build), not benchmarks. The only GPU timing on a device is that of [the optional passes](#gpu-time-of-the-optional-passes-iphone-18-pro), below.

- In continuous mode, the demo scene (8 draw calls, 79 instances, 9 786 triangles, MSAA 4) was presented at 120 frames per second (ProMotion), which is the display's refresh rate.
- In on-demand mode an idle scene committed no command buffers.
- In a session of about 4.3 minutes (recorded on `wgpu` 30.0.2, 7 command buffers per frame) that included app switches, a lock and unlock and a rotation, 26 018 frames were presented and 182 126 command buffers were committed, with none ending in an error.

> **8 command buffers per presented frame.** The Apple host commits 8 Metal command buffers for every presented frame on `wgpu` 31.0.1 (measured on the physical device; `wgpu` 30.0.2 committed 7). All eight are created by wgpu 31.0.1 for one render pass, one set of uploads, one submit and one present: the render pass itself, wgpu-core's barrier buffer inserted before a pass, one buffer for all of the frame's queue writes (however many there are), wgpu-core's hoisted-barrier buffer (`(wgpu internal) PendingWrites Transit`) placed ahead of pending writes, a transition buffer per submitted command buffer, a signal buffer that ends the submit, a second empty submit made at present time for the surface texture's transition, and the buffer that presents the drawable. None is created by this engine beyond the single render pass and the single upload step, so the count cannot be reduced without changing wgpu. Its cost was not measured.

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
- **The clock was not fixed.** The GPU's frequency follows its load, and other processes used the GPU at the same time: about 1% of the window in most rows, but 7.8% in run 1 of ambient occlusion and 15% in run 2 of tiled lighting, the row whose two runs differ most. Ambient occlusion measured less than the depth prepass alone in both runs; why was not investigated.
- **Occlusion culling and tiled lighting cost most, on the compute channel.** For this scene of about 14 draw calls they added about 3.5 ms and 2.5 ms of compute per frame, more than the whole baseline frame. They only pay with many more draws or local lights; tiled lighting had no local light to cull here.
- **The second `glass-sorted` launch produced no data**: the analysis found no `bench-phase` interval in its trace, which was much smaller than the others. That row has one run.
- **The trace itself has a cost**, which was not measured. Instruments keeps only the last few tens of seconds of signposts in such a trace, which is why each configuration runs in its own launch.
