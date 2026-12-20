# Visibility buffer

A visibility buffer postpones material shading until the GPU knows which triangle covers each pixel. Use it when testing opaque geometry with overlapping surfaces. Run the [standalone example](../README.md#try-the-visibility-buffer) before trying a [paged model](geometry-streaming.md) of your own. For an ordinary scene the default forward renderer remains the starting point.

## Choose how to draw

The Rust host controls visibility separately from [cluster selection](gpu-driven-rendering.md). Use the same scene, texture selection, camera, render size and sample count for each comparison.

| Visibility mode | What to compare |
|---|---|
| `Disabled` | Existing forward rendering with no visibility attachments. |
| `Forward` | The forward reference with frame information enabled. |
| `Visibility` | An integer ID pass followed by a full-screen material pass, when the complete frame qualifies. |

Configure the engine before loading the pack. A visibility request during upload lets the renderer keep the position data needed to check projection. A page already resident without that data stays drawable through forward shading. The renderer avoids a second read. Switching to `Forward` or `Disabled` releases the retained positions. Switching back to `Visibility` can return `MissingProof` until the next page upload.

The position cache is limited to eight pages and 256 KiB per renderer. Each global or device budget can track up to eight of these caches. If either budget cannot track a new cache, that renderer skips the optional capture. When a required allocation needs CPU space, the streaming service can drop retained positions from another session sharing the budget, even if its view is idle. A projection check already reading a page keeps its bytes charged until it finishes. The GPU page remains drawable.

```rust
use engine_render::visibility::VisibilityMode;
use engine_render::streaming::cluster::{ClusterMode, ClusterOptions};

engine.set_visibility_mode(VisibilityMode::Visibility)?;
engine.set_cluster_options(ClusterOptions::new(ClusterMode::Direct))?;
```

Start with `Direct` to check the material reconstruction. Then try `CpuOracle` and `Indirect` on the same model. Check the actual mode after an accepted frame with `visibility_stats()` and, for indirect rendering, `cluster_stats()`. A successful setter only means that the host accepted a configuration. With visibility disabled, the engine reports no visibility statistics.

## What the two passes share

The ID pass stores a pair of unsigned integers per pixel and keeps the depth buffer. A zero first word identifies the background. Otherwise, subtract one to recover the slot for this draw and placement. The second word is the triangle number within the slot, starting at zero. A slot that the GPU culls leaves the remaining identities unchanged. These numbers are local to the frame. Keep application identities separately with [keyed instances](gpu-driven-rendering.md#follow-a-placement-through-the-frame).

The fragment shader follows the slot back to the same page, indices, transform and material that the first pass used. It reconstructs the three vertices at the pixel center and corrects interpolation for perspective. It computes texture gradients from that triangle alone, so the neighboring pixel can belong to a different material. The base-color image and sampler come from the current [texture selection](texture-streaming.md).

## Check whether a frame qualifies

Use `visibility_stats()` on the accepted frame. A request for `Visibility` can produce `Forward` with a reason. Start with the relevant row.

| What to check | Conditions for the visibility pass |
|---|---|
| Target | One sample, full viewport, RGBA8 or BGRA8 output with linear or sRGB encoding and `Depth32Float` depth. |
| Device | Vertex and fragment storage buffers, enough binding slots, and both `Rg32Uint` and `Depth32Float` usable for rendering and texture reads. |
| Selection | Every draw belongs to the same complete selection of paged, opaque geometry with stable instance keys. At most three physical pages, 4,096 draw slots and 16,384 input triangles including repeated placements. |
| Geometry | Standard 48-byte vertices with normals, UVs and colors. A triangle crossing a clip plane can force a fallback. Extremely small projections and reciprocal clip W close to the shader's cutoff can trigger `Degenerate` before the renderer allocates visibility attachments. |
| Material | Single-sided PBR. All draws share a directly sampled sRGB base-color image and a filtering sampler. Materials can vary their base-color, metallic, roughness and emissive factors. |
| Lighting and effects | Ambient light and one unshadowed directional light. Use the built-in path without hooks, prepass, environment lighting, local lights, occlusion, transparency, tone mapping or bloom. |

The renderer keeps the negotiated sample count, selected geometry and texture detail. If it lacks position data, cannot validate the projected triangles or cannot reserve the resources, it keeps the entire frame on the forward path. A forward fallback may still use GPU culling. If an error occurs after optional commands have been registered, the host discards the recording.

A large asset can exhaust a limit even if only a few triangles reach the screen. The CPU checks the inputs before it knows the result of GPU culling. When diagnosing a fallback, compare `pages`, `slots` and `triangles` on a successful smaller selection and check `reason` on the declined one.

## Read an accepted frame

Both `engine_render::Engine` and the Apple host's `engine_ios::ScenePainter` support `set_visibility_mode`, `visibility_stats`, `frame_plan` and `reset_frame_history`. Set the mode between frames. The Apple host uses CPU requests for missing details and checks the active device before choosing the path. Existing Swift and C apps keep their original rendering behavior and ABI 1.

Each accepted `FramePlan` identifies one frame and recording attempt. A retry can reuse the frame number. Compare the attempt and output ID as well when joining records. The allocation covers the input texture, the content rectangle identifies the active pixels, and the output extent describes the destination. The current path uses native resolution and zero jitter.

```rust
use engine_render::visibility::FrameProductKind;

if let Some(plan) = engine.frame_plan() {
    if let Some(ids) = plan.product(FrameProductKind::Id) {
        assert_eq!((ids.frame, ids.attempt), (plan.frame, plan.attempt));
        assert_eq!(ids.version, plan.output_id);
        assert!(plan.product(FrameProductKind::Depth).is_some());
    }
}
```

A product description records its checked format, extent, valid rectangle, aspect, use and producing frame. A streamed allocation has its own identity. The external color attachment belongs to the host. A description grants no access to a device, queue or texture and cannot extend a resource's lifetime. The resolve pass borrows the actual images within the recording. Submission receipts keep each image and page alive until the work that uses it completes.

Call `reset_frame_history()` on a camera cut. Check `reset` before using the previous view-projection matrix. View, surface, device, scene, projection, timing and output changes can all break continuity. Motion vectors, reactive masks and temporal history images have no current producer, so their descriptions return `None`.

History follows the pages and texture views the accepted frame actually sampled. An asset can publish a new selection before a draw uses it. The first draw with the new selection discards the old projection. The renderer compares up to eight streamed texture identities without retaining the corresponding GPU allocations. A forward frame that samples more than eight, or reads a baked environment cube from a cooked asset, has no previous projection. Treat `HistoryReset::Unavailable` as a request to start fresh.

A timing field is present only when its source reported the observation for that recording. Read the plan again after completion for late observations. Compare timestamps within a single clock domain. CPU observations of submission and completion do not measure GPU execution time.

## Estimate the extra memory

A single `Rg32Uint` image and `Depth32Float` image cost 12 bytes per pixel before padding. At 1920 × 1080 the pair occupies 23.73 MiB. Storing both and reading them once represents 47.46 MiB of logical traffic per frame. Actual memory traffic depends on the device. Allow room for any overlapping forward attachments, 176 bytes per slot, a sequential index buffer, upload staging and frames still in flight. A diagnostic capture in the desktop tests also needs its own padded copy.

Measure CPU eligibility checks, recording, submission and completion. Extra vertex invocations and the attachment round trip can outweigh the shading saved by rejecting hidden surfaces. See the [verification record](verification.md) for image comparisons and the [paired Metal measurements](performance.md#visibility-shading-on-metal) for CPU, GPU and memory costs.
