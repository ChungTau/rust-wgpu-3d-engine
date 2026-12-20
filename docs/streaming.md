# Streaming local assets

Use `engine_render::streaming` to prepare assets offline and fetch pages as needed. A source can be a local file, immutable bytes in memory or an implementation of `Source`. The ordinary scene and upload APIs work without setting up streaming.

For a glTF, GLB or standalone texture, start with the [offline texture compiler](texture-streaming.md). It writes the same pack format with a scene manifest, geometry when present, and independently readable native mip levels.

For independently readable meshlets and authored levels of detail, use [paged geometry](geometry-streaming.md). The compiler writes an index that can be checked before reading any mesh bodies.

## Write a pack

Keep the source assets and write a separate output file. `PackWriter::push_blob` borrows one byte slice and a list of ranges in it. A page has a key, a byte range, a payload description, an optional parent and dependency keys. Use `PageSpec::whole` for a single byte page. Multiple disjoint ranges can share a backing blob so the pack can expose headers and individual levels without duplicating them.

```rust
use engine_render::streaming::{Key, PackError, PackLimits, PackWriter, PageSpec};
use std::path::Path;

fn build(output: &Path, bytes: &[u8]) -> Result<Key, PackError> {
    let key = Key { asset: 1, revision: 1, variant: 0, kind: 1, part: 0 };
    let pages = [PageSpec::whole(key, bytes.len() as u64)];
    let mut writer = PackWriter::new(PackLimits::default());
    writer.push_blob(bytes, &pages)?;
    writer.finish(output)?;
    Ok(key)
}
```

`finish` verifies a temporary file alongside the destination and replaces the destination atomically. A failure leaves the old file in place. The reader checks directory bounds, arithmetic, page overlaps, dependency cycles and depth. Each page has its own CRC32 for detecting accidental corruption. Treat the bytes as untrusted until the consumer has also checked the layout, dimensions and contents.

## Read a page off the render thread

`Pack::open` reads the header and directory. `Pack::read_into` reads just the requested page into an exact-length destination and checks its checksum. Discard the destination on failure. Both functions perform synchronous I/O and belong in offline code or a worker.

`ResourceKey` pairs a `Key` with a `SourceId`. Give each immutable source a namespace and version. Publish changes as a new version and reopen the file. Avoid in-place edits. The file reader serialises seek and read on the same open handle, so an atomic replacement can leave the old version readable until its users finish. A custom source must keep its identity and length stable, return cached metadata quickly and let every read finish, even after cancellation.

The default pack limits allow 65,536 entries, 262,144 dependency indices, 8 MiB of directory data, 64 MiB per page, 16 GiB of aggregate decoded data and a maximum dependency depth of 128. Reduce the limits for smaller inputs. Reserve `PackLimits::open_peak_bytes()` before opening and use `Pack::metadata_bytes()` for retained metadata. Keep source-owned bytes separate. For example, `MemorySource` pins its entire backing slice even when only a single page is requested.

## Share a worker and control memory

1. Construct a `Budget` with limits for CPU bytes, staging bytes, GPU bytes and slots. Give a clone to one `StreamHub` shared by all consumers of a pack. Keep the hub alive while they run. Each renderer also has a separate device budget. Passing the same device ledger to several sessions bounds their combined charge.
2. Call `subscribe` with a short, thread-safe wake callback before `open`. Opening is asynchronous. The worker reserves the peak metadata cost before accepting an open. Consumers joining later can check `source_status`. A stream session that binds a page while the source is opening arranges a service wake on success or failure. Only consumers present at `open` receive its `Open` event. Request pages after `SourceStatus::Ready`.
3. Request by `ResourceKey` and the complete `TargetStamp`. In order of preference, use `Priority::ROOT`, `VISIBLE_MISSING`, `DETAIL` and `PREFETCH`. Every eighth dispatch favours the oldest eligible request. Duplicate demand shares the read. Cancelling one consumer leaves other subscribers intact.
4. Use `Consumer::drain` with a count limit and a byte limit. Check the request ID, key and target stamp again before publishing. A byte allowance too small for the next page leaves it in place and reports `next_required`. Increase the allowance or cancel that request. A failed read must leave the existing picture intact.
5. Release each `PageLease` when finished. An unpinned page can stay in the CPU cache for reuse. Mark accesses through a long-lived lease with `mark_used` to keep eviction order current. `trim` targets unpinned cache bytes. `forget_source` releases a source registration after its opens, requests, pending events and pins have cleared.

The default limits allow four sources, eight consumers, 64 jobs, 128 subscriptions and 32 deliveries. One consumer can hold up to 32 subscriptions and four deliveries. The default root page limit is 8 MiB. Non-root work leaves headroom for a root. If any global delivery, subscription, job or budget slot limit is one, new non-root requests return `StreamError::TooLarge`. A per-consumer limit of one still permits non-root work when the shared limits are high enough. Size both the limits and the ledger for the asset set, including index data and old pages that may still be in flight. `Budget::peak` reports the high-water mark of each category separately. Categories can peak at different times. Managed GPU bytes describe logical resource sizes. Driver overhead, source-owned memory and I/O traffic are separate measurements.

## Wake only for useful work

A callback on the worker should wake the owning event loop and return. Avoid a strong reference cycle with the hub. If an admission request can fail with `Backpressure`, read `capacity_epoch()` before the attempt and call `wake_on_capacity_change(epoch)` on refusal. This covers both an immediate capacity release and a later one. Use `wake_on_budget_available` for a request waiting on two ledgers. Each consumer can register one capacity waiter and one general budget waiter. Stream sessions track page admission and frame availability separately. Releasing enough capacity for a page can wake the renderer even when a larger allocation is still blocked. A notification is a chance to reserve again. Another caller may have taken capacity in the meantime.

Closing the hub revokes undelivered work without joining its worker. A callback already claimed may finish. Reads in progress keep their reservations until they return. A custom source must provide this eventual return even after cancellation.

## Bind a streamed buffer

A binding selects a whole, padded storage buffer in an engine-owned material bind group. The byte page must match the buffer's size. Keep the scene's CPU copy as the fallback. A new page for the same buffer can load while the old version remains visible. A CPU write invalidates just that binding. Multiple buffers can be bound at the same time. Together their newly staged writes must fit the remaining upload allowance.

A dropped frame can defer valid writes. If one of them becomes stale, the renderer cancels the writes in that receipt. Other published buffers stay valid, and unaffected ready pages can be staged again. Trimming releases idle residents. Commands waiting for completion keep their physical allocations charged. Raw bind groups and hook lookups continue to see the scene's fallback buffer, keeping streamed allocations within the tracked lifetime.

`Renderer::set_stream_upload_allowance(Some(bytes))` limits new streaming writes in each recording until you change it. The desktop host also tracks what remains after geometry installation. The renderer uses the lower of the two limits for both readiness and staging. Set zero to admit no new writes, or `None` to clear the caller’s limit. Session and host limits still apply. Reopening an already staged write does not consume the grant twice.

## Run the storage-buffer example

```sh
cargo run --locked --offline -p engine-render --example streaming -- all
```

The [example](../crates/engine-render/examples/streaming/main.rs) creates a small pack. It plays the same scene from memory, a local file and a delayed custom reader. Run an individual case with `memory`, `file` or `custom`. Each run checks the centre pixel through five steps, starting with red, loading blue, upgrading to green, trimming back to red and reloading blue. Its two directory reads total 224 bytes. Three page reads and three extra uploads each total 48 bytes. The last eight calls to the on-demand renderer must produce no extra submission.

### Desktop event loop

Pass the session to `Engine::attach_streaming` and bind a scoped buffer with `Engine::bind_stream_buffer`. Use a consumer callback that wakes the event loop. On wake, call `render_frame` or `service_streaming` even when `needs_frame()` was false before the wake. Schedule the next service independently of redraws using `streaming_service_delay()`. A zero delay requests another bounded drain. A 2 ms delay allows nonblocking polling while submissions on the current device await completion. Old device generations have separate accounting. When it returns `None`, wait for new work.

Each render entry point services at most eight events and 16 MiB per call. The desktop binding limit is 16 MiB per padded buffer, subject to the source and device limits. The browser WebGPU backend lacks the submission evidence required for this opt-in path.

With a session attached, `begin_render_to_image` reserves the padded `COPY_DST | MAP_READ` allocation before the render. The draw and final copy share one native submission and one receipt, so a session with `max_frames = 1` can capture streamed content. The shared lease lasts until the copy and the readback ticket have both finished. A refused reservation leaves the submission count unchanged. Retry the image request explicitly. It does not displace a page's budget notification. The renderer continues to own the offscreen colour target.

The [one-frame image test](../crates/engine-render/tests/gpu_stream_engine.rs) captures a 65 × 17 RGBA8 image with 512 bytes per padded row. Its copy uses 8,704 bytes. The first 16-byte streamed buffer brings the managed GPU peak to 8,720 bytes and three slots. Replacing it while retaining the previous buffer raises that peak to 8,736 bytes and four slots. The staging peak is 32 bytes in both cases. These figures exclude the render target, driver overhead and source storage.

### Apple host

On the Rust side, use `ScenePainter::attach_streaming` with a hub, a separate device budget and session limits before opening the source. Retain CPU copies. Call `bind_stream_buffer` with the client's `BufferId`. The painter first applies the next permitted prefix of scene commands. An ID behind that prefix is still unavailable. On `StaleTarget`, check that the buffer exists and retry when `painter.inbox().buffer_handle(id)` resolves. The buffer must fit the per-frame upload target.

The [Metal host test](../crates/engine-ios/tests/metal_streaming.rs) shows how to forward painter operations after registration. After sending a request to a forwarding painter, call `engine_ios::wake()` on the UI thread. In `service`, process a bounded number of control messages and forward service to the scene painter. Page and capacity notifications wake the render thread directly. GPU writes share the existing upload allowance and only flush inside an admitted section. The host tracks submitted work through its completion ledger even if the painter is detached. The Swift and C entry points retain their existing behaviour.

On both hosts, inspect `streaming_stats()` and call `trim_streaming(target_bytes)` to release idle GPU resources. Trim the hub separately to release unpinned CPU pages. Rebind a page to request it again. After device recovery, supply a separate budget to `replace_streaming_device` and rebind desired buffers. The old generation keeps its own charges until actual completion or confirmed teardown.

## Track submitted work

Native desktop submission failure returns an error even without a stream attached. This prevents a failed frame from advancing the submission count or presenting a surface. An ordinary browser WebGPU submission does not require a native submission index.

A `StreamSession` takes a consumer and a device budget. For storage buffers the renderer validates the scene ID, handle slot and generation, buffer write revision, device generation and request epoch. An ordinary scene write takes precedence over an older streamed result. Each renderer chooses its own resident allocations even when several share one cached CPU page.

Hosts using the low-level `Renderer` API must keep the `Retirement` returned by `attach_streaming` inside the trusted backend. A session can be claimed only once. The typical sequence is as follows.

1. Service completed reads before deciding whether the scene needs a frame. Reserve the global and device budgets for new work. Keep the old binding or scene fallback if a request is pending.
2. Encode normally. A frame receipt tracks the resource ranges and pass dependencies referenced by the commands. If admission fails, defer the matching writes or discard the writes and the commands together.
3. After admission, call `take_stream_receipt` and mark the receipt flushed immediately before flushing writes. Reject stale targets before the first write. On successful submission record each actual completion source and publish only candidates that still match the scene.
4. Supply the exact completion token for every participating source. Duplicates, tokens from another owner and out-of-order notifications cannot release another frame's references. Trimming or detaching a renderer leaves pending work charged. Missing evidence after a flush puts that work in quarantine.

A confirmed device teardown can release completed or quarantined backend work. CPU-owned upload bytes remain charged until their final owner releases them, including writes deferred before a submit.

Retain a trusted `Retirement::recovery_domain()` at the application or device root if the primary host handle might disappear before the backend finishes. A domain tracks only the sessions attached to it. A second domain created with the same budget has no authority over the first. Inspect `orphaned_stats()` and apply late evidence with `complete_orphaned` or `retire_orphaned_device`. The latter requires proof of quiescence or teardown. A timeout, a background transition or a device reset alone cannot prove completion. Losing every recovery handle while unresolved work remains leaves its reservations held.

## Pack format

Version 1 uses little-endian fields, a 64-byte header and sorted 80-byte entries followed by 32-bit dependency indices. File offsets are absolute. The writer starts each blob on a 16-byte boundary and requires each exposed page to be 4-byte aligned. The schema and codec describe page transport. Version 1 transports the original payload bytes, including any compressed GPU blocks. Unknown variants can be listed. Unsupported page reads fail before payload I/O.

See the [independent fixture and corruption tests](../crates/engine-render/tests/stream_pack.rs) for the wire representation.
