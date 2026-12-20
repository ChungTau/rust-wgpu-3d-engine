# benchmark

Headless measurements of the engine on the local GPU. Nothing is
hard-coded: every number is measured when the tool runs and labelled
"this machine". Frame metrics are the median of M samples after N warm-up
frames.

```sh
cargo run --release -p engine-examples --bin benchmark
cargo run --release -p engine-examples --bin benchmark -- --json out/benchmark.json
cargo run --release -p engine-examples --bin benchmark -- --warmup 50 --samples 300 --size 1280x720
```

| Option | Default | |
|---|---|---|
| `--warmup N` | 20 | warm-up frames before sampling |
| `--samples M` | 150 | samples per frame metric |
| `--cold-samples K` | 10 | samples of initialisation / first frame |
| `--frames F` | 600 | frames per continuous-throughput run |
| `--size WxH` | 1920x1080 | render target size |
| `--msaa S` | 4 | requested MSAA sample count |
| `--json PATH` | | also write JSON |

Every measurement drives a headless `Engine`. Measured: engine
initialisation (first in process, and repeated), scene creation, first
frame (including pipeline creation), steady-state encode time
(`RenderStats::encode_time`) and GPU submission (`RenderStats::submit_time`,
i.e. `flush` + `submit`, plus the blocking wait for the GPU) for 1 000 static
nodes, 1 000 moving nodes, 10 000 instances, 4 096 nodes with 512
materials and an 8 192-node field mostly outside the view (with frustum
culling on, then off). The same figures are taken for 1 000 nodes with HDR
tone mapping, bloom, PBR, 16 and 256 point lights, tiled lighting, the depth
prepass, sorted and order-independent transparency (the latter needs
`--features experimental-metal` and an Apple GPU), ambient occlusion, levels of
detail, occlusion culling, directional and local shadows, and image-based
lighting with a skybox. Every steady-state scene also reports the main pass's
GPU time (`RenderStats::gpu_main_pass_time`, from timestamp queries, where the
device has `TIMESTAMP_QUERY`). Also measured: resource uploads (100k-vertex
mesh, 1024² texture: CPU mip chain and first frame using it), offscreen
target resize, continuous-rendering throughput, on-demand idle ticks per
second (asserting zero submissions), and process resident set size plus the
renderer's `resource_counts()`.

The tool prints the adapter, backend, device type, OS, resolution, MSAA
sample count and build profile, and warns loudly in debug builds.

Notes on reading the numbers: "GPU submission" includes the CPU ↔ GPU
round trip of a blocking wait, while the throughput rows let the CPU and the
GPU overlap (no wait per frame), so throughput can exceed
1 / (encode + submission).
