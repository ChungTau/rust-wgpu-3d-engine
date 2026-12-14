# Performance

This document lists the design decisions in the renderer that matter for performance, then the measurements taken so far. Numbers exist for one machine only (macOS, below). Nothing here is a comparison with another engine, and headless numbers say nothing about a phone.

## Design decisions

**Transient MSAA and depth attachments.** The multisampled colour texture and the depth texture are created with `TRANSIENT_ATTACHMENT` usage and are never stored: the MSAA colour is resolved into the target and stored as `Discard`, and depth is cleared and discarded. On tile-based GPUs (Apple, mobile) such attachments can live in tile memory and cost no bandwidth. They are allocated once and reallocated only when the target size, formats or sample count change. If a device rejects a multisampled format, the sample count steps down (8, 4, 2, 1).

**One instance buffer, written once per frame.** All instance records of the frame (a 4x4 matrix and a tint, in the order of the sorted draw list) are written into a single vertex buffer through the upload queue. The buffer grows geometrically (at least doubling) when a frame needs more and is otherwise reused.

**Draw-list reuse and no per-frame allocation in the steady state.** The draw list, the upload arena and every other scratch vector keep their capacity across frames. Encoding an unchanged scene allocates nothing in this crate (wgpu itself allocates while recording commands). `Renderer::scratch_growth_events()` counts frames in which any scratch buffer had to grow, and tests assert it stays constant.

**Sorting and batching.** Visible nodes become draw items. Opaque items are sorted by pipeline, then material, then mesh, to minimise state changes. Blended items follow, sorted back to front. Neighbours with the same pipeline, material and mesh are merged into one instanced draw call, so the draw-call count depends on the number of distinct (pipeline, material, mesh) combinations, not on the number of nodes. In the benchmark below, 1 000 static nodes become 24 draw calls.

**Opaque pipelines carry no blend state.** `BlendMode::Opaque` creates pipelines without a blend state, because on tile-based GPUs any blend state, even "replace", disables hidden-surface removal. Blended modes are drawn after opaque draws with depth writes off.

**Pipeline cache.** Pipelines are cached per shader, mesh layout, render state, bind-group-2 layout and target (formats and sample count). Each material also caches its pipeline per mesh layout and target, so the per-node lookup in the steady state is a short linear scan, not a hash. A pipeline that fails to build is cached as failed and reported once, not every frame.

**Deferred uploads without copies.** `Renderer::encode` stages writes. Mesh, texture and storage-buffer bytes are not copied: the upload queue holds reference-counted handles to the scene's CPU copies until the flush. Partial updates (`update_mesh_vertices`, `update_buffer`) write only the changed byte range. Per-frame data (frame globals, instance records, hook writes) goes into one arena whose capacity is reused. See [resource-lifecycle.md](resource-lifecycle.md).

**On-demand rendering.** In `RenderMode::OnDemand`, an unchanged scene with no pending request makes `Engine::render_frame` return before touching the GPU: no acquire, no encode, no submit. This is the largest saving for static or interaction-driven content, because the frame costs nothing instead of a few hundred microseconds. The Apple host has the same mode, where an idle scene acquires no drawable and commits nothing.

**Mipmaps are generated on the CPU, at texture creation.** `add_texture` builds the full chain on the calling thread (box filter, sRGB images filtered in linear space), so the first frame that uses a texture only uploads. The cost moves to creation time (see the 1024x1024 row below); create textures off the render path, and pass `mipmaps: false` if you do not need them.

**Shader guidance.** Avoid module-scope `var<private>` in WGSL: some backends copy it per invocation. The engine's source records it as a measured hazard on Metal; `engine_render::shader::contains_private_var` detects it, and lookup tables belong in `const` declarations. No numbers about this are published here.

**What the renderer does not do.** There is no frustum or occlusion culling: every visible node is drawn, so culling is the application's job (`Node::visible`, `Aabb`, `BoundingSphere`, camera helpers). There is no level-of-detail selection and no GPU-driven rendering. Draw submission is a single render pass on a single thread.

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
| Method | Median of 150 samples after 20 warm-up frames. Cold-start rows (initialisation, scene creation, first frame) use 10 samples. Throughput rows are the median of 3 runs of 600 frames. Ranges are minimum-maximum. |

### macOS

| Measurement | Median | Min-max | Samples | Note |
|---|---:|---:|---:|---|
| Engine initialisation, first in process | 23.30 ms | n/a | 1 | `Engine::new_headless`: instance, adapter, device, renderer, offscreen target |
| Engine initialisation, repeated | 0.504 ms | 0.409-0.714 ms | 10 | `GpuContext::new_headless` + `Renderer::new` |
| Scene creation, 1 000 nodes (CPU) | 0.021 ms | 0.020-0.027 ms | 10 | meshes, materials and nodes added to a `Scene` |
| First frame, 1 000 nodes | 7.42 ms | 6.72-7.89 ms | 10 | encode + flush + submit + wait; includes uploads and 1 pipeline creation |
| Frame encode, 1 000 static nodes | 0.043 ms | 0.035-0.050 ms | 150 | `Renderer::encode` (CPU); 24 draw calls, 1 000 instances, 435 576 triangles |
| GPU submission, 1 000 static nodes | 0.363 ms | 0.331-1.274 ms | 150 | `flush` + `submit` + `poll(Wait)` |
| Frame encode, 1 000 moving nodes | 0.042 ms | 0.035-0.059 ms | 150 | as above, every node transform updated each frame |
| GPU submission, 1 000 moving nodes | 0.352 ms | 0.320-0.421 ms | 150 | |
| Frame encode, 10 000 instances | 0.037 ms | 0.029-0.044 ms | 150 | 1 draw call, 10 000 instances, 120 000 triangles |
| GPU submission, 10 000 instances | 0.325 ms | 0.297-0.405 ms | 150 | |
| Upload: 100k-vertex mesh to first frame using it | 1.31 ms | 1.22-1.94 ms | 150 | `add_mesh` + encode + flush + submit + wait |
| Upload: 1024x1024 texture, CPU mip chain | 17.77 ms | 17.57-18.13 ms | 150 | `add_texture` with 11 mip levels generated on the CPU |
| Upload: 1024x1024 texture to first frame using it | 1.55 ms | 1.12-2.48 ms | 150 | texture and mips staged, encode + flush + submit + wait |
| Offscreen target resize | 0.009 ms | 0.008-0.036 ms | 150 | `OffscreenTarget::resize`, alternating 1920x1080 and 1440x810 |
| Offscreen resize and next frame | 0.402 ms | 0.298-0.731 ms | 150 | includes MSAA and depth re-allocation, 1 node |
| Continuous throughput, 1 000 nodes | 5 003 frames/s | 4 965-5 037 | 3 runs | `Engine::render_frame` in continuous mode, 600 frames per run, every node transform updated each frame |
| Continuous throughput, 10 000 instances | 7 452 frames/s | 7 427-7 627 | 3 runs | 600 frames per run, static scene |
| On-demand idle ticks, 1 000 nodes | 57.6 million ticks/s | 56.7-58.0 million | 3 runs | `render_frame` on an unchanged scene; 0 submissions |

Memory, as resident set size of the benchmark process:

| Point | RSS |
|---|---:|
| Process start | 7.3 MiB |
| After engine initialisation | 19.5 MiB |
| After scene creation (1 000 nodes, 10 000 instances, 100k-vertex mesh, 1024x1024 texture) | 37.2 MiB |
| After the first frame (GPU resources realised) | 54.4 MiB |

Example windows, run with `--frames 120` in a 1920x1280 window on a 120 Hz display, showed about 8.1-8.3 ms between presents. That is the display refresh interval: those runs are display-bound, and say nothing about the renderer's own cost.

### How to read the table

- **"GPU submission" includes a blocking wait.** It measures `flush`, `submit` and a blocking `poll(Wait)`, so it contains the CPU-GPU round trip as well as GPU execution. It is the latency of one frame in isolation, not the GPU's busy time.
- **Throughput rows overlap CPU and GPU work.** The frames/s rows do not wait per frame, so the CPU records the next frame while the GPU runs the previous one. Throughput therefore exceeds 1 / (encode + submission), and the two kinds of row must not be compared as if one derived from the other.
- **Headless numbers do not transfer.** There is no window system, compositor or display in these runs, and one machine was measured. Nothing here predicts the frame time on a phone or on another GPU.
- Encode times are CPU time on the calling thread; they exclude the GPU work and the wait.

### Reproducing

```sh
cargo run --release -p engine-examples --bin benchmark
cargo run --release -p engine-examples --bin benchmark -- --json out/benchmark.json
cargo run --release -p engine-examples --bin benchmark -- --warmup 50 --samples 300 --size 1280x720
```

Options: `--warmup N` (default 20), `--samples M` (150), `--cold-samples K` (10), `--frames F` (600 per throughput run), `--size WxH` (1920x1080), `--msaa S` (4), `--json PATH`. The tool prints the adapter, backend, device type, OS, resolution, MSAA sample count and build profile, labels every number "this machine", and warns in debug builds. Always use `--release`. It also reports resident memory and the renderer's resource counts.

### iOS simulator

The simulator was used for functional verification only. No timings were taken.

### iOS device

These are observations from the demo app's diagnostics log on one iPhone 18 Pro (iOS 27.2.1, Debug build), not benchmarks. No benchmark was run on a device.

- In continuous mode, the demo scene (8 draw calls, 79 instances, 9 786 triangles, MSAA 4) was presented at 120 frames per second (ProMotion), which is the display's refresh rate.
- In on-demand mode an idle scene committed no command buffers.
- In a session of about 4.3 minutes that included app switches, a lock and unlock and a rotation, 26 018 frames were presented and 182 126 command buffers were committed, with none ending in an error.

> **7 command buffers per presented frame.** The Apple host commits 7 Metal command buffers for every presented frame, on macOS, in the simulator and on the device. All seven are created by wgpu 30.0.2 for one render pass, one set of uploads, one submit and one present: the render pass itself, wgpu-core's barrier buffer inserted before a pass, one buffer for all of the frame's queue writes (however many there are), a transition buffer per submitted command buffer, a signal buffer that ends the submit, a second, empty submit made at present time for the surface texture's transition, and the buffer that presents the drawable. None is created by this engine beyond the single render pass and the single upload step, so the count cannot be reduced without changing wgpu. Its cost was not measured.
