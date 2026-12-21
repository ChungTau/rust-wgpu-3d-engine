# GPU-driven drawing of paged geometry

Use this path to test whether rejecting small regions of a model on the GPU pays for the extra commands. Start with a [paged pack](geometry-streaming.md#build-and-check-an-example). A conventional mesh still uses ordinary draws. The default is direct rendering with CPU streaming demand.

## Choose a mode

| `ClusterMode` | What it does | When to use it |
|---|---|---|
| `Direct` | Draws the selected pages. | Start here to measure the cost of your scene. |
| `CpuOracle` | Tests individual meshlets on the CPU and draws the survivors. | Check the selection, transforms and material order. |
| `Indirect` | Requests compute culling and indexed indirect draws for eligible opaque batches. | Test the GPU path even on a small pack. |
| `Auto` | Also checks a minimum slot count, initially 256. | Skip small jobs. Tune the threshold from actual measurements. |

After attaching a streaming session and enabling cooked assets on a native `Engine`, configure it between frames.

```rust
use engine_render::streaming::cluster::{ClusterFeedback, ClusterMode, ClusterOptions};

let options = ClusterOptions::new(ClusterMode::Indirect)
    .with_feedback(ClusterFeedback::Desktop)
    .with_limits(8_192, 1_024, 8 * 1024 * 1024)?;
engine.set_cluster_options(options)?;
```

The limits count candidate slots, distinct refinement requests and additional bytes per recording. Their maximum values are 65,536, 4,096 and 16 MiB. A smaller allowance on the device, host or streaming session still applies. The renderer needs room for the ordinary frame and its texture and geometry uploads before it can reserve optional work.

For a standalone `Renderer`, pass `Some(ClusterCapabilities::query(adapter, device))` as the second argument to `set_cluster_options`. Query the same adapter and device that will draw the frame. Recreate the snapshot after device replacement. The native engine handles this step internally.

Configuration can succeed even when a particular frame needs direct draws. After a submitted frame, inspect `engine.cluster_stats()`. Compare `requested`, `effective` and `reason` for drawing. Read `feedback_requested`, `feedback_effective` and `feedback_reason` separately. For a GPU draw check, require an accepted frame with indirect work, positive `workgroups` and `indirect_calls`, and a visible reference image. A scene can include both direct and indirect batches. The default `Direct` mode has no cluster state, so `cluster_stats()` can return `None`. It can also be empty before the first accepted frame.

## Check eligibility

The optional path targets opaque, depth-writing paged batches with built-in materials in the main pass. The depth prepass and shadow passes keep their own draws. A camera frustum must never remove a caster from a light's view. Conventional meshes, custom materials and blended surfaces keep their direct path.

Use the standard frame without custom hooks. Active occlusion culling, order-independent transparency, a pending environment bake or the reference draw stream also prevents cluster recording. Look for `IncompatibleFrame` before changing the slot limits. If the device lacks a required feature or the frame cannot fit the extra resource uses, the renderer keeps the selected pages and draws them directly. A failed recording or presentation cannot replace the last accepted statistics.

## Follow a placement through the frame

A page can be shared by several placements. Each candidate for drawing identifies one placement, page and meshlet. The renderer preserves the draw order and material while the GPU writes a five-word indexed command for each slot. A rejected resident slot has zero instances. A request for absent data has five zero words. This preserves the association between a command and the meshlet even when nothing survives. The number of recorded commands therefore counts slots. Check the originating frame of any asynchronous observation before comparing it to a visible triangle count.

Use `Scene::set_node_keyed_instances` with a vector of `(u64, InstanceTransform)` pairs when the application reorders instances. IDs must be unique within the node. Keeping an ID through a reorder preserves its identity even if another instance has the same transform. Removing an ID and adding it later starts a new lifetime. `Scene::placement_key` takes a node and its current ordinal and returns the placement identity. For ordinary instance lists, a population change can invalidate an ordinal.

An eligible resident indirect table can be reused while the camera moves. Reuse requires matching ordered clustered draw identities, placements, materials, sampled textures and resident page ranges. The current view still drives the frustum compute pass and indirect arguments each frame. Direct entries remain live. This motion reuse is scoped to the CPU-demand indirect path without visibility rendering, diagnostics or slab compaction.

## Follow a request

Distinguish the draw commands from the space reserved for arguments. In one [controlled run](verification.md#cluster-commands-and-rejection), the GPU processed 400 resident slots and 400 requests for missing data. The renderer allocated 800 records of 20 bytes each, then issued 400 indirect calls. The request records did not add draws.

A request for detail carries no draw command for absent data. The parent stays drawable until its replacement group is ready. The native engine can read a bounded set of GPU hints asynchronously. The streaming service checks the view, binding, page or mip and available budget again. A hint can become stale, be satisfied before it arrives, or wait for capacity. Keep servicing streaming notifications even when drawing on demand.

Compare `observation.frame` with the frame you intend to study. The number of set request bits can exceed the number of worker reads because the CPU may have scheduled some of the same work already. With desktop feedback enabled, `feedback` exposes copy volume, busy slots and stale reports. A missing observation supplies no GPU timing or visibility count.

## Use the Apple host

On Apple’s restricted `ScenePainter` host, use CPU demand for refinement. GPU culling and GPU readback are separate choices. An application can use indirect drawing while the CPU continues to schedule page and mip reads. Set the options on `ScenePainter` between frames and read `ScenePainter::cluster_stats()` after an accepted presentation. Asking this host for desktop feedback keeps CPU demand and reports `RestrictedHost`. No Swift or C API change is required.

## Compare the costs

In the [Metal comparisons](performance.md#gpu-driven-drawing-on-metal), GPU culling reduced batch completion time for some scenes with many offscreen placements. It increased CPU encoding p95 in every scene. Measure both stages on a representative workload before opting in. To test a different shading path with the same selected slots, see the [visibility buffer](visibility-buffer.md).

Run the [README comparison](../README.md#try-gpu-driven-drawing) first. For the CPU reference, replace both occurrences of `indirect` in the mode options with `oracle` and choose a new output directory. To check the automatic cutoff, use `--mode auto --expect-fallback threshold` on the small example in place of those two options. On a larger model, try `--trace move` and `--warmup 192 --frames 128`. The example keeps PNG capture outside the timed batch.

To exercise asynchronous hints, select `--feedback desktop --require-feedback desktop` with `--trace near-far` and `--source slow`. A successful observation means a GPU report was accepted. Check the matching read and publication counters separately. A fast source can finish work before a hint arrives.

First compare the final image, selected pages and mip levels with direct drawing. Record `resident_slots`, `indirect_calls`, `argument_bytes` and `triangle_upper_bound` at the same camera. Each indirect call still costs CPU recording time. A compute dispatch that rejects little work can add time even when the table cache hits. Compare `table_bytes_uploaded` on the first and subsequent frames, then move the camera or edit a placement. Account for the extra table, output and readback allocations in the [session budget](resource-lifecycle.md#streamed-pages).
