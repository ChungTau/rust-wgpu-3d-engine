# Resource lifecycle

This document covers who owns what in the engine, when resources reach the GPU, what happens when the GPU or the surface goes away, and, for Apple platforms, what the host guarantees and what an application must do in return.

## Scene resources and handles

A `Scene` owns its resources: meshes, textures, shaders, storage buffers, materials and nodes. You refer to them with handles (`MeshHandle`, `TextureHandle`, `ShaderHandle`, `BufferHandle`, `MaterialHandle`, `NodeHandle`).

A handle is an `(index, generation)` pair. Removing a resource bumps the generation of its slot, so every outstanding handle to it becomes stale. Stale handles are rejected everywhere:

- lookups (`mesh`, `mesh_info`, `texture`, `material`, `node`, `buffer_data`, ...) return `None`;
- mutations (`remove_*`, `update_*`, `replace_*`, `set_*`) return `SceneError::StaleHandle`;
- nothing panics, and a stale handle never refers to a different resource that reused the slot.

Slot indices are reused last-in-first-out, so a workload that keeps a bounded number of live resources keeps a bounded number of slots, and so do the renderer's GPU tables. A handle that never came from the scene (`from_raw_parts`, `from_bits` with arbitrary data) is simply stale. Handles are only meaningful for the scene that issued them.

### What removal does to dependents

Removal does not cascade. References are resolved when a frame is encoded:

| Removed | Effect on what refers to it |
|---|---|
| mesh | Nodes using it are skipped (counted in `RenderStats::nodes_skipped`). |
| material | Nodes using it are skipped. |
| shader | Materials using it are skipped. The two built-in shaders cannot be removed (`SceneError::BuiltinShader`). |
| texture | Materials bind the default 1x1 white texture instead. |
| buffer | The material's group-2 binding is unavailable; the material is skipped and the problem is reported through `Renderer::take_errors`. |
| node | It is no longer drawn. |

Skipped nodes still exist in the scene; re-adding a resource does not revive an old handle, so replace the node's references (`Scene::set_node_mesh`, `Scene::set_node_material`) or add a new node.

### Threads

A `Scene` is `Send`, device-free and not shared: build and edit it on any one thread at a time. Hosts that edit a scene from a UI thread while a render thread draws it do so through commands (`SceneClient`, below) rather than sharing the `Scene`.

## CPU copies and GPU realisation

The scene keeps the CPU copy of every mesh, texture and storage buffer. The renderer realises them on a device lazily, the first time a frame that needs them is encoded, and keeps a GPU mirror per resource keyed by slot and generation. Each mirror tracks the revision it has received.

With `KeepCpuCopies`, multiple renderers can take turns encoding the same scene. `update_buffer` and `update_mesh_vertices` combine pending edits into one byte range per resource. A renderer can upload just that range if its mirror matches the revision immediately before the first edit. If another renderer has already consumed an earlier edit, a renderer that missed it uploads the full storage buffer or vertex data from the CPU copy. This catch-up leaves an unchanged index buffer in place.

Mirrors of removed resources are dropped when the scene reports a removal. The mirror tables are bounded by the scene's slot high-water marks and do not grow under create/destroy churn (`Renderer::resource_counts().mirror_slots`).

Removing a custom shader also drops cached pipelines and failed pipeline entries for that shader generation at the next encode. Surviving pipelines are reused, and command buffers recorded before removal retain the GPU objects they reference.

A renderer mirrors one scene at a time. Revisions, slots and generations are per scene, so encoding a different `Scene` (for example after `*engine.scene_mut() = other`) drops every mirror and cached pipeline and re-creates them from the new scene's CPU copies; switching back does the same. A scene whose CPU copies were released (`ResourceRetention::ReleaseAfterUpload`) cannot be re-created this way: its resources are reported as `RenderError::ResourceUnavailable` and skipped.

Textures generate their mip chain on the CPU inside `Scene::add_texture`, on the calling thread. Shaders are validated and reflected inside `Scene::add_shader`, also on the calling thread, so errors surface at the call and the validated result can be moved to another thread (`ValidatedShader`, `Scene::add_validated_shader`).

### Retention

`ResourceRetention` decides whether the CPU copies survive the upload:

| Policy | Memory | Device-loss recovery |
|---|---|---|
| `KeepCpuCopies` (default) | CPU and GPU copies | Everything is re-uploaded automatically. |
| `ReleaseAfterUpload` | CPU bytes of mesh and texture freed after their first upload (except the texture of an equirectangular environment, whose image each bake reads) | Released resources cannot be re-realised. They are skipped and reported (`RenderError::ResourceUnavailable`) until you replace them with `replace_mesh` or `update_texture`. |

`Scene::set_retention` affects resources uploaded from then on. After a release, `mesh_info` and `texture_info` still answer; `mesh` and `texture` return `None`. Storage buffers are always kept.

After a mesh's CPU copy is released, use one renderer for its vertex updates. Each patch can be consumed only once. A renderer that missed a patch cannot reconstruct the vertices. It skips the mesh and reports `RenderError::ResourceUnavailable`. Use `replace_mesh` to supply the complete mesh again. For multiple renderers, keep the CPU copies from the start.

## Streamed pages

A [streaming hub](streaming.md) deduplicates reads for an immutable, versioned source. Each page pin keeps the shared CPU reservation alive until the last lease and cache reference are released. A GPU resource has its own lifetime on each device. Track each ledger separately when checking peaks.

Streamed storage buffers use the exact scene slot, handle generation, write revision and device generation. Each lease keeps the physical allocation charged while a renderer or GPU receipt can still reference it. Flushed writes with uncertain submission stay in quarantine until verified completion or teardown. A trusted host can retain an [application-owned recovery domain](streaming.md#track-submitted-work) across detachment.

The Apple host validates the stream receipt inside the admitted section before flushing either upload batch. A present buffer alone cannot identify the submitted work. The host retains submitted resources until the original Metal ledger confirms that the section has completed, including after painter removal. After a device replacement, attach a new device budget and bind the desired buffers again.

For [paged geometry](geometry-streaming.md), an installed mesh handle identifies metadata. Its pages can arrive, be evicted and arrive again without replacing the handle. A recorded read pins the vertex and index ranges of the selected allocation. Moving to another detail level or unloading a model can remove logical residency while older submissions still hold that allocation. Use the session ledger when checking how much budget has actually returned. Keep the source registration alive to serve later detail requests and rebuilds.

The renderer keeps the previously drawn parent until all required child pages have been validated and successfully submitted. One submission can advance several independent groups. If a page loses its authorization, that group keeps its parent. Other complete groups can still advance. A deferred recording that loses an upload before submission must discard its pending writes together.

An abandoned upload can still occupy GPU memory. If that allocation is the reason a new group cannot fit, the runtime waits for the relevant outstanding work and checks the budget again on release. A newer, unrelated frame cannot extend that wait. A page with no completion proof stays charged until the host supplies that proof or tears down the device.

### GPU draw arguments and feedback

When [GPU-driven drawing](gpu-driven-rendering.md) is enabled, the streaming session also tracks the immutable candidate table, compute outputs and any readback allocation. Compute reads the table after upload. The main pass reads the resulting indexed arguments after compute. The renderer can reuse an accepted table only while its page leases, placements and material bindings still match. A cache hit does not make the output of an earlier frame valid for this one.

The desktop engine has three asynchronous feedback slots. If all are busy, it skips a sample and CPU demand continues. A report can only schedule work after the engine accepts the originating frame and checks it against the current scene, view, texture selection and geometry pages. An absent or stale bit cannot evict a page. The Apple painter uses CPU demand and never maps a feedback buffer.

### Visibility attachments

The [visibility pass](visibility-buffer.md) reserves the ID image, depth image, draw table and sequential indices before registering optional commands. While recording, the first pass reads the page buffers and writes both images. The shading pass reads them and the same pages, then samples the selected texture. A diagnostic copy in the desktop tests also reserves a padded readback buffer. The submission tracks these uses and their ordering until completion.

An accepted frame can describe its products after the host has released them. Keep the description for correlation only. It cannot extend a lease, read the texture or synchronize GPU work.

## Deferred uploads

`Renderer::encode` never writes to the GPU. Every write is staged in an `UploadQueue`, and the caller flushes it right before submitting the frame ([architecture.md](architecture.md#the-encodeupload-split)). Consequences:

- The queue holds reference-counted handles to the scene's CPU bytes rather than copies, so staging a large mesh costs no memcpy; small per-frame data (frame globals, instance records, hook writes) goes into one byte arena whose capacity is reused.
- Each frame's writes are a batch that must be completed before the next encode, with the same queue or another: flushed, deferred (below) or discarded. Encoding again first returns `RenderError::PendingUploads`.
- **Abandoned frames.** If encoding fails or the host decides not to submit, call `UploadQueue::discard` (dropping the queue does the same). The renderer reads the batch's ticket before its next frame and re-creates only the GPU resources whose writes were discarded (what they created or updated, plus its own per-device state such as material bind groups and the environment); resources uploaded by earlier, committed frames stay. A discarded batch keeps the CPU copies the scene released after that upload (`ResourceRetention::ReleaseAfterUpload`) and gives them back to the scene, which uploads them again and then releases them again, so a discard loses nothing. The one exception is a partial vertex update of a mesh whose CPU copy was released before the update: the update cannot be staged again. The renderer drops that mirror, skips the mesh and reports `RenderError::ResourceUnavailable` until the mesh is replaced.
- **Keeping the writes instead.** `UploadQueue::defer_into(&mut later)` hands the staged writes of a dropped frame, and their batch, to a later queue, which is flushed before the next frame's own writes. Writes keep their order, so a newer write wins. Should the later queue be discarded or dropped instead, the rule above applies to every batch it carries; to give back a queue's memory without that, use `UploadQueue::shrink_to_fit` rather than replacing the queue (the scene painter's `trim` does so). The Apple scene painter uses this, with a limit of 256 MiB of deferred bytes by default (`ScenePainter::set_deferred_limit`). Beyond it, a scene that keeps its CPU copies gives the writes up and the renderer realises the scene again from them. A scene with `ResourceRetention::ReleaseAfterUpload` has nothing to realise them from, so it keeps the writes whatever their size until the next admitted frame and reports the excess once. This stays bounded: after a dropped frame the GPU objects exist, so later frames stage only changes and per-frame data; at most one encoded frame is dropped per close; and the next admitted frame writes everything kept.

## Upload budget

To measure pressure in Rust, call `SceneClient::enable_queue_pressure` with an empty queue. It returns `false` if commands are waiting and tracking has not started. Once enabled, `SceneClient::queue_pressure` reports current and peak envelope counts and retained bytes for this channel. Each envelope contributes its inline size and the allocations it holds directly, including spare capacity. Shared shader strings count once per referencing envelope. Channel internals, allocator overhead and indirect allocations inside custom hooks are excluded. Counters can change between reads. This estimate is separate from the logical byte counts used for admission and upload budgets. Commands still run in FIFO order. Leave tracking disabled outside diagnostic sessions. On a concurrent producer and consumer, the extra counters can change queue throughput.

The Apple host can spread a large scene load over several frames. The optional budget counts the payload bytes of queued scene commands applied in order. The painter includes the command that reaches the target, so a single large payload can exceed it. Deferred writes reduce the next frame's allowance. Once the allowance runs out, the remaining commands wait until a frame can upload again. In on-demand mode the painter requests further frames as needed while it can draw, without another client call.

An admitted frame writes all its deferred and newly staged data before it submits. That frame can show the scene after only the commands applied so far. Mip levels, coalesced dirty ranges, renderer-generated data and recovery uploads can increase the actual bytes written. Upload telemetry measures those writes. A budget can reduce the bytes kept when a frame drops, and a large payload or extra writes can still take a scene using `ReleaseAfterUpload` past the deferred limit. The 512 MiB admission budget applies independently to payloads still waiting in the command queue.

In Rust, set the target in bytes with `ScenePainter::set_upload_budget` at construction or queue a change with `SceneClient::set_upload_budget`. Both take `Option<u64>` and default to `None`. C and Swift configure the budget when creating the engine. See [Swift configuration](swift-integration.md#scene-api-tour) and [C configuration](swift-integration.md#the-c-abi).

## Device loss

wgpu reports a lost device through a callback. `GpuContext` installs a collector on every device it creates (replacing wgpu's default panicking handler); `Engine::render_frame` then returns `RenderError::DeviceLost`, and keeps returning it until you recover.

```rust
match engine.render_frame(now) {
    Err(RenderError::DeviceLost) => engine.recover_device()?,
    other => { /* ... */ }
}
```

`Engine::recover_device` creates a new adapter and device from the same instance, calls `Renderer::invalidate_device` (dropping all GPU mirrors, pipelines, samplers and attachments), discards staged uploads, recreates the surface configuration or the headless target, frees the target kept by `render_to_image`, and requests a frame. The next frame rebuilds everything from the scene's CPU copies. What recovery does not cover:

- GPU objects that you own: those created in `FrameHooks` and `RawBindGroup`s must be created again. `Engine::set_hooks` accepts a new hooks object, or the hook can detect the change: compare `ctx.gpu.generation()` with the generation its objects were made in (every `ext` handle, `FullscreenPass` and `ComputeTask` has a `generation()`). A handle of the old device is refused (`RenderError::Extension`, nothing recorded), not used. For raw bind groups, compare `Engine::device_generation()`, which counts recoveries.
- Resources released with `ReleaseAfterUpload` (see above).

If you own the loop, the pieces are `GpuContext::recreate_device`, `Renderer::invalidate_device` and `UploadQueue::discard`.

On a surface, `RenderError::SurfaceLost` means reconfiguring did not help (two consecutive `Lost` results). Create a new surface with `GpuContext::create_surface` and pass it to `Engine::replace_surface`. Outdated, timed-out and occluded surfaces are handled inside `render_frame` (reconfigure and retry, or skip the frame and keep the request).

Errors that do not stop a frame are collected: `Engine::take_errors` returns the renderer's recorded errors (at most 64 are kept; `Renderer::dropped_errors` counts the rest) plus the device's uncaptured validation errors.

## Memory trimming

`Renderer::trim()` drops everything that is rebuilt on demand: cached pipelines and pipeline layouts, samplers, the transient attachments and the draw-list scratch capacity. Scene resources and their GPU mirrors are untouched. Call it on memory pressure; the next frame pays for re-creating what it needs (the first-frame cost in [performance.md](performance.md) includes pipeline creation). `Engine::trim()` does this and also frees the offscreen target that `render_to_image` keeps for reuse (`Engine::release_image_target()` frees only that target). A hook's engine-owned intermediate texture is among the transient attachments, so a trim changes `FrameContext::scene_color_generation`.

To reduce resident memory further, use `ResourceRetention::ReleaseAfterUpload` and remove resources you no longer draw. On the Apple host, `memory_warning()` makes every painter trim on the render thread and draws one frame afterwards.

### Scoped resource inventory and pressure

`Engine::sample_resource_inventory` samples logical resource ownership, streaming ledgers and observed peaks. Check coverage gaps and keep the global and device streaming scopes separate. These figures exclude Metal driver storage and process physical footprint. `ResourceBudget` can limit specific ordinary and streamed admission costs. `Renderer::relieve_resource_pressure` drops optional retention and unpinned entries. Retirement of submitted resources depends on queue completion, and commands owned by a caller can delay reuse. See [resource controls](mobile-rendering.md#control-renderer-owned-resources).

## Apple surface lifecycle

This section describes `engine-ios`. The host is a process-wide singleton: one render thread and, at any time, one attached surface (a *generation*) per process. It exists to make two things safe on iOS: not submitting GPU work once the app is no longer allowed to, and not freeing a surface or its `CAMetalLayer` while the GPU may still use them.

### What the host guarantees

1. **All GPU work is admitted through one word.** Every commit-capable call (submit, present, staged writes, device creation) runs inside a section admitted by a gate. When the UI thread calls `close`, a single atomic operation closes admission. A section admitted just before may still finish its submit and the paired present; nothing else is committed afterwards. So a close is followed by at most the rest of one admitted section: the frame's staged writes, one submit and its present (or one device creation). That rest may commit after the close in time, and is not counted in `commits_after_close`, which counts buffers first seen committed after the render thread acknowledged the close. To see it on a device, compare `last_commit_ns` with `last_closed_at_ns`, and watch `last_scheduled_after_background`, the fact Apple's rule on background GPU work is about.
2. **No stale work.** Work begun before a close (for example, a drawable acquired before the app resigned) can never be admitted after a later reopening.
3. **Closing out.** The render thread acknowledges a closed epoch only when no section is running, and closes it out only after every command buffer in flight at that moment has finished. No new epoch opens before that. The first activation can open on its first eligible tick. After the app first leaves the active phase, it must stay continuously active for the configured interval (`HostConfig::settle_ns`, 50 ms by default) before another epoch can open. The interval outlasts the brief spurious activations that locking a device can produce.
4. **Release only on proof.** An observed Metal command queue records every command buffer and its completion. A detached generation's surface is dropped, and its layer released, only after every buffer it committed has completed or ended with an error. If any buffer may exist without a record, or a record can never learn its buffer's end (a buffer the observer did not see, a forwarded selector, a failed completion handler), the host halts with `Retained` as soon as it finds that, whether or not a detach was requested: no frame is admitted, no epoch closes out and none opens, the known buffers still drain, and a later detach keeps the surface and layer for the rest of the process. A missing record never counts as proof, so it never lets an epoch close out (guarantee 3) or a surface be released. `Diagnostics::retained_reason` names the first missing record found, also while no generation is retained yet (from C and Swift, `W3DDiagnostics::missing_reason` and `Diagnostics.missingReason` give the ledger's current one). A timeout is never permission to free.
5. **Bounded work.** At most a fixed number of frames are in flight. When the records are nearly full, admission is refused and frames are dropped rather than records of unfinished buffers given up.
6. **Failures stop.** A lost device is rebuilt once per process; a second loss is a failure. A lost surface is recreated at most twice per activation, with backoff. A missing drawable is retried three times 100 ms apart, then reported, then retried once a second for as long as submission stays open (a new view size is tried at once), with `W3DHostStatus::drawable_unavailable` set from the report until a drawable is acquired; a missing drawable while submission is closed waits for the next epoch, which starts the count afresh. The halt level only gets worse, except for a quarantine that ends when its late buffers finish.
7. **Panics are contained.** A panic on the UI side or in a painter does not unwind through GPU state: the host reports a halt and stops. The crate refuses to build with `panic = "abort"`.

The configure-time Metal compiler prewarm uses a temporary library on the system Metal device and creates no command queue, command buffer or drawable. Opening the rendering device stays inside an admitted section. See [Apple host startup](performance.md#apple-host-startup).

These are properties of the code and its tests with injected time and with a window-less `CAMetalLayer` on macOS. Those tests are not evidence of how iOS behaves when a real app resigns or enters the background; the runs on the iOS simulator and on a physical iPhone (background/foreground, lock/unlock, rotation) are recorded in [verification.md](verification.md), together with what has not been run.

### States and halts

A generation reports a `State`:

| State | Meaning |
|---|---|
| `Opening` | Created by a tick; the render thread has not drawn yet. |
| `Running` | Drawing. |
| `ResizePending` | The view's size changed; the surface is reconfigured once the generation's GPU work has finished. |
| `SurfaceLost` | The surface was lost. The host detaches the generation and attaches the view again, with backoff, at most twice per activation. |
| `DeviceLost` | The device was lost. The host detaches the generation; the next one opens a new device, once per process. |
| `Detaching` | A detach was requested; the surface is dropped once its GPU work is proven finished. |
| `Dropped`, `DroppedWithError` | The render thread will not touch the layer again; `destroy` may release it. The second means some GPU work ended with an error. |
| `Retained` | The end of some GPU work cannot be proven: surface and layer are kept to the end of the process. |

The host's overall `Halt` level:

| Halt | Meaning |
|---|---|
| `None` | Normal. Only this level renders. |
| `Quarantined` | A section's buffers are unfinished past the configured finish timeout. Nothing new is admitted; ends by itself when they finish. |
| `Retained` | The completion of some GPU work can never be proven (a record is missing), found before or at a detach. Nothing more is admitted and no new epoch or generation starts; a detached generation keeps its surface and layer. |
| `Failed` | Unrecoverable: a GPU error, a second device loss, a failed creation, or a panic on the UI thread. |
| `Poisoned` | The render thread panicked. Everything it held stays as it was, on purpose: unwinding through GPU state could free what the GPU still uses. |

`tick` returns a `Ticked` (the epoch it opened, a `Refusal` if none opened, the generation's handle and state, the halt level, and `wants_tick`); `status()` returns a `Status` with `live` ("keep ticking"). `diagnostics()` returns a snapshot of the render thread's counters. A refusal is one of: gate already open, halted, a generation detaching, the last epoch not closed out, the app not active long enough, no view or one that shows nothing, a surface waiting for its retry backoff.

A `Failed` halt stops rendering. A detached generation may still reach `DroppedWithError` after its GPU work finishes. Keep retrying destruction until the host confirms release or permanent retention. A reentrant destruction attempt during a UI borrow or layer release can return the retry result.

### What the application must do

The host relies on these and cannot check most of them:

1. **The view's layer is a `CAMetalLayer`**, passed to every tick (`layerClass` returns `CAMetalLayer.self`). A tick with another object opens nothing.
2. **No implicit animation of the layer.** The layer's delegate (normally the view) returns `NSNull()` from `action(for:forKey:)`, because the render thread changes the layer's properties.
3. **Sizes are in pixels** (bounds times content scale). The host passes the size to the render thread, which sets the layer's `drawableSize` through wgpu. **Never set or read `drawableSize` from the UI side.**
4. **`close` first.** Call `close` as the first statement of the will-resign-active, did-enter-background and view-left-window handlers, before anything that could take time or fail. Nothing in `close` before the gate's closing can panic. Also report phases with `app_phase` at launch and on every change.
5. **Keep the view alive** until `destroy` returns `Retired` or `RetiredWithError` for its generation. After `detach(handle)`, keep ticking and call `destroy(handle)` until it answers one of those. A generation that is `Retained` keeps its layer to the end of the process.
6. **UI-thread rule.** Every host function is called on the UI thread (on iOS, the main thread; elsewhere, the first thread that called the host). Calls from other threads are refused and change nothing. Only `register_painter`, `unregister_painter` and `now` may be called from any thread.
7. **Unwinding panics.** Build the process with `panic = "unwind"`.
8. **Tick while asked.** Call `tick` on every display-link tick while `Ticked::wants_tick` or `Status::live` says so; they say when the host is waiting for time to pass or for the GPU.
9. **One surface per process.** The host has one render thread and at most one attached generation. A second view cannot be attached at the same time.
10. **Call `configure` once**, before the first tick (a second call is refused and the first configuration stays).

### Rules for painters

A `Painter` is registered once from any thread and then lives on the render thread; every call to it is made there. `unregister_painter` drops it there, waking the render thread if it sleeps; if the render thread has not started yet, the painter is dropped on the calling thread before `unregister_painter` returns (its destructor may call back into the host, so the host holds no state of its own while it runs). The same painter continues across surface losses, re-attachments of a view and device rebuilds; it is told when a device becomes ready and when one is lost, and creates its GPU resources again.

- **It is restricted by default.** `device_ready(gpu, format)` gives it an `engine_render::ext::Gpu` to create resources with, and `encode(frame)` a `PaintFrame`, which hands out the `Gpu` and the drawable (`frame.target`, whose `view` is an `ext::TextureViewRef`) but no wgpu object: neither the device nor anything that leads back to it and its queue. A painter written in safe Rust therefore cannot reach the host's device or queue, and cannot submit, present, write the queue, poll or wait on them outside the host's admitted sections; restricted is not a sandbox, though (an invalid resource is a device error, which halts the host, and nothing stops a painter from making a Metal queue or wgpu device of its own, which the host does not police). The built-in `ClearPainter` and `TrianglePainter` are restricted.
- It records **the frame's command buffers with `PaintFrame::record`**: `frame.record("label", |recorder| { .. })` opens an encoder the host owns, lets the closure record into it through an `ext::Recorder`, finishes it and appends the command buffer to the frame, so a frame may have several, in order. The render thread submits them with one submit inside an admitted section, or drops them all unsubmitted if the app resigned meanwhile; a frame with none is not drawn. An operation the recorder refused (a handle of an earlier device, a range out of bounds) records nothing, and `record` returns the first refusal as an error, which `?` turns into a `PaintError` that drops the frame.
- Its writes go through the `UploadSink` it receives in `upload`, which exists only inside the admitted section: `write_buffer` and `write_texture` of `ext` resources, which refuse a resource of an earlier device or a write the queue would reject, and `flush` for a whole `UploadQueue`. It never sees submit, present or poll.
- **Raw wgpu is trusted, and takes `unsafe`.** `unsafe { frame.trusted() }` returns a `TrustedPaint` with the device, the drawable's view and the frame's command-buffer list. Such a painter must **not call anything on a queue, wait for the GPU, or map buffers**, through the device or anything reached from it, and may keep the device (a clone, as `ScenePainter`'s renderer does) or its resources past a call only to create resources and encode in later calls, never after `device_lost` (in particular, no buffer may be created with `mapped_at_creation: true`; a source-scan test checks the host's own code): the render thread owns submission, and waiting would stall the lifecycle barrier. The host cannot check this, and work a trusted painter (or trusted frame hooks, or a native Metal stage) submits by itself is outside the guarantees above; see [extension tiers](architecture.md#extension-tiers). `ScenePainter` is trusted host code (it calls `Renderer::encode_frame` with the device).
- It should not panic: a panic in a painter halts the render thread for good.
- `frame_dropped` is called when the last encoded frame was not submitted; `trim` on memory pressure; `device_lost` must forget all GPU objects (dropping commits nothing). `service` is called on every pass of the render thread, for every registered painter, attached or not, to apply what the application sent (CPU work only, no device); `device_error` tells every registered painter (the attached one first) what a device error said, right before the host fails.

`ScenePainter` is the standard painter. A UI thread edits its scene through a `SceneClient`, which allocates ids locally and returns at once, validates meshes, images, materials and WGSL on the calling thread, and sends one command per change. The render thread applies commands in order, at most 4096 per call, on every pass and whether or not the painter's view is attached, so a burst delays a frame by a bounded amount of work and commands for a hidden view do not pile up. A change that carries data is refused with `ClientError::Busy` when the bytes waiting would pass the client's queue limit (512 MiB by default, `SceneClient::set_queue_limit`); nothing is sent, and the call can be made again later. The render thread starts with the first attached view, so a scene loaded before that which is larger than the limit needs a larger limit. Failures that can only be found on the render thread are queued (at most 64) and read with `SceneClient::poll_error`. When a frame is dropped, `ScenePainter` keeps its writes for the next admitted frame, as described under [deferred uploads](#deferred-uploads). Resources of a lost device are rebuilt from the scene's CPU copies on the next device.
