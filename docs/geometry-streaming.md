# Stream static geometry

Use `--geometry paged` for static triangle meshes that need independently readable geometry. The [texture compiler](texture-streaming.md) builds a local pack from glTF or GLB. Source files stay in place. Omitting this option keeps the original single-payload layout.

Once you have checked the direct image, you can [cull meshlets on the GPU](gpu-driven-rendering.md) with the same pack. No additional preparation of the model is needed.

## Build and check an example

This example uses generated geometry, two material textures and uncompressed texture data. It needs the locked Cargo dependencies in the local cache. It does not require an external texture compressor.

```sh
export CARGO_NET_OFFLINE=true
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target/texture-tools}"
cargo build --release --locked --offline -p engine-examples --features gltf --bin texture-compiler
tool="$CARGO_TARGET_DIR/release/texture-compiler"
work=$(mktemp -d)
"$tool" fixture --size tiny --geometry paged --out "$work/terrain"
"$tool" compile "$work/terrain/fine.gltf" --geometry paged --target raw \
  --coarse coarse.gltf --splits coarse.splits \
  --coarse middle.gltf --splits middle.splits --out "$work/cooked"
"$tool" inspect "$work/cooked/asset.pack"
"$tool" inspect "$work/cooked/asset.pack" --verify
```

The tiny fixture has two meshes, four placements and three levels. Its geometry index lists 14 parts. The index occupies 2,228 bytes and the content pages occupy 8,004 bytes in the sample pack. The 5,232 upload bytes count packed vertices and indices across the parts. Remaps, proofs and page headers contribute to storage. The upload total does not describe peak memory or the number of bytes required for one view.

For a larger example, repeat the commands in a fresh directory with `--size stress`. Each of the two adjoining meshes starts as a 128×128 grid. Each mesh has 32,768 triangles at the coarsest level, 98,304 at the middle level and 294,912 at full detail. The pack shares the meshes across four placements. To build just the first two levels, use `middle.gltf` as the main input and keep only the first `--coarse` and `--splits` pair.

## Offline city geometry

Use `--geometry city` to add the `city.w3dcity` sidecar for eligible planar static groups. Use `--geometry paged --automatic-lod` to infer a paged split only when the compiler can verify the planar fan and its attributes. Unproven meshes have no inferred refinement. Supply the authored levels above where the offline compiler cannot prove a correspondence.

```sh
"$tool" compile assets/district.glb --geometry city --target raw --out "$work/city"
"$tool" compile assets/district.glb --geometry paged --automatic-lod --target raw --out "$work/auto"
```

For runtime installer requirements and the optional slab and dense-file settings, see [Rendering architectural scenes](mobile-rendering.md#choose-a-geometry-path).

## Play a pack

With the `work` directory from the build example, run the following on a machine with a GPU. The renderer needs only `asset.pack`. The six views start far away, move close, try two distances near a switching threshold, then repeat the far and near views.

```sh
cargo run --release --locked --offline -p engine-render --example geometry_streaming -- \
  "$work/cooked/asset.pack" --mode paged --source file --trace near-far \
  --size 640x480 --out "$work/trace"
```

Compare `first-far.png` with `return-far.png` and the corresponding near views. Use `--source memory` or `--source slow` for an in-memory pack or a custom source with a delay on each read. The initial file probe identifies the asset and is reported separately. A memory source already holds the entire file. Its external backing and the bytes delivered by the worker answer different questions.

The first `checkpoint` labelled `first-complete-root-draw` identifies the first visible parent level. A view checkpoint reports `phase_submits` separately from the number of calls to the engine. An upload can submit work before the mesh is visible. A skipped call submits nothing. Read the `geometry_submit` rows for page and byte counts, then check the `cut` rows to see which pages contributed triangles. The `idle_window` row samples 40 ms after completion and reports any additional submissions, source reads and wakes.

Use `--mode legacy` to require the original single-payload layout. For a paged control, `--expect roots` and `--expect leaves` require the final selection to match that level. A single camera can select a mixture of levels. Choose a fixed trace, `--height` and `--center` when comparing separate packs. With `--frames 128`, a fixed trace warms up for 192 frames before reporting individual CPU and GPU samples. Check the timing source in `timing_batch`. The main-pass GPU interval excludes other passes, file reads and presentation.

### Check a large scene

After building the three-level stress pack in a fresh `work` directory, use a fixed camera and require full detail. The limits in this command accommodate the complete fixture. Choose smaller limits for smaller scenes.

```sh
cargo run --release --locked --offline -p engine-render --example geometry_streaming -- \
  "$work/cooked/asset.pack" --mode paged --source file --trace fixed-near \
  --size 640x480 --height 425 --center 128,-8,0 --lod-bias 50 --expect leaves \
  --cpu-mib 192 --gpu-mib 192 --upload-mib 16 --slots 4096 --uses 8192 \
  --out "$work/close"
```

Look for two `cut` rows at `phase=idle`, each with 512 active pages, 896 resident pages and 294,912 triangles. Four placements draw 1,179,648 triangles. The [measured byte counts](verification.md#geometry-content-reads) separate the pages used by this view from the ancestors retained for later views.

## Choose the detail levels

To split a model without reducing its triangle count, pass only `--geometry paged`. The compiler partitions source triangles into meshlets, groups them into independently addressable pages and retains the source vertex and triangle ordinals. This mode has no lower-detail approximation. Drawing the complete model requires all its root pages.

Paged import checks the source document before converting it to static triangle lists. It rejects skins, animations and morph targets. Keep placement transforms and material factors identical across authored levels. Each meshlet holds up to 64 vertices and 126 triangles. Meshlets can duplicate a vertex on a shared edge. The remaps preserve source identity even when two records have equal positions and different UVs or normals.

For authored levels, supply the most detailed source as the main input and list pairs of `--coarse` and `--splits` from coarsest to finest. Each pair describes the transition to the next model. The compiler resolves these paths relative to the main input's directory. Each nonempty line in a split file holds a mesh ordinal, a parent triangle ordinal and either one or three child triangle ordinals. All are zero-based decimal integers.

```text
0 0 0
0 1 1 2 3
```

Here the first triangle of mesh zero is unchanged. The second becomes three triangles. For a parent with corners A, B and C, a split must form the ordered triangles ABP, BCP and CAP around a shared interior vertex P. The boundary records must agree across the transition. List parents in mesh and triangle order, with child ordinals contiguous from zero within each mesh. Leave arbitrary remeshing and automatic simplification out of this format. A modeller can instead supply one full-resolution model and use the single-level option.

## Inspect and validate a pack

The [pack directory](streaming.md#pack-format) identifies geometry as kind 5. Layout 1 carries legacy geometry. Layout 2 at part zero is the paged index. Layout 3 holds individual content parts. The index describes bounds, layout, hierarchy, error bounds, placements and the expected byte counts for each page. Ordinary inspection reads this geometry metadata without fetching the vertex and index bodies. A reader that only supports layout 1 needs a legacy pack.

Use `inspect --verify` to read all referenced parts, check integrity and validate correspondence between each parent and its children. During compilation the publisher also compares the result against the source models before exposing the output directory. It rejects incomplete splits, mismatched boundaries and invalid indices. Use a fresh output directory on every run.

In Rust, start with [`engine_render::streaming::geometry`](../crates/engine-render/src/streaming/geometry.rs). `GeometryCompiler::compile` prepares pages for a pack writer. `GeometryIndex::read` and `GeometryPage::read` provide independent synchronous inspection. The lease-based readers accept pages delivered through the [bounded streaming service](streaming.md). `GeometryLimits` controls the sizes of the index, individual pages, hierarchy and verification scratch. Apply limits before allocating or requesting a body.

The default limits allow a 1 MiB index, 256 KiB per stored part, 4,096 parts, 16,384 nodes and 262,144 meshlets per asset. Depth starts at one and is capped at 12. Sibling verification has a 4 MiB working limit. The offline compiler has a separate 256 MiB limit. The manifest, source and host can impose tighter bounds. A pack that passes offline verification must also fit the runtime budgets for its active levels.

## How the renderer chooses detail

The renderer first requests the root pages for an installation. It can submit uploads while the model is still hidden. Once a complete parent has been drawn, the renderer projects its authored error into the active views. It requests more detail above two pixels and keeps a refined branch until the estimate drops below one pixel. This gap reduces repeated switches when a camera moves back and forth near a threshold. A near-plane crossing with nonzero error calls for conservative refinement.

A flat triangle can have zero positional error and still gain a new vertex color, texture coordinate or normal at a finer level. For a zero-error branch that contains a real subdivision, the renderer estimates the screen size of the patch from the diagonal of its bounding box. The same thresholds apply. `GeometryInfo::projected_error_px` includes this estimate. It can increase even when the silhouette stays fixed. A leaf or a branch that only repackages the same triangles has no such demand.

A group of children replaces its parent together. An incomplete or damaged group leaves the last complete parent available. The renderer shares one selection across placements of each mesh. A nearby copy can therefore increase the detail drawn for a distant copy. If you drive multiple cameras through one `Renderer`, select each view with `set_cooked_view` and call `clear_cooked_view` when a view goes away.

Up to four geometry parts can be in flight or ready for upload in total. Buffers and textures share the upload allowance. The renderer can submit fewer parts when storage or allowance is tight. A frame that resumes deferred work counts those writes toward its four-page limit. If a page is too large for the remaining allowance, a smaller ready page can proceed. A part that fits a fresh allowance can take the next turn.

Size the session for the whole starting level and enough headroom to hold a parent and its replacement. Each active page also needs tracked vertex and index reads for each pass using it. The default `SessionLimits::max_uses` of 512 is shared with other resources. For example, 256 visible pages already consume 512 reads in a single pass. Shadows, a depth prepass and simultaneous uploads can require a larger limit. The offline stress fixture is intended for hosts with explicitly sized limits.

If the visible selection exceeds the session limit, the renderer counts which pages the planned passes will actually use. It can revert a contributing mesh to its complete roots. Where the roots still cost too much, it can omit an installation for the current view and keep its roots resident. A mesh outside the main camera can still contribute to a shadow layer.

Hiding a model preserves its installation. The renderer still reserves room for its starting level when deciding whether another model can refine. For example, a five-page selection and a second model with one root page need room for at least twelve reads. With a limit of eleven, unload the second model to let the first reach full detail, or raise the limit when creating the session.

Ready detail pages normally stay available during a temporary limit. If they block another eligible request, the service can release unsubmitted detail one page at a time. The original model keeps its drawable parent and may read the released pages again when the limit clears.

With a four-use limit, one page in both the main pass and the depth prepass takes all four reads. No upload fits alongside them. The current mesh remains drawable and the detail request reports `GeometryState::Limited` with `GeometryFailure::ReceiptCapacity`. Changing the view or disabling the prepass can free capacity and allow the pending detail to load without reinstalling the asset. Increasing the byte allowance alone cannot create another use slot.

## Check residency in Rust

Follow the [cooked host setup](texture-streaming.md#load-through-a-host) to register a source, enable cooked assets and request the pack. Keep servicing the host after `Engine::install_cooked` returns an instance. The scene can already report bounds through `mesh_info`, but the first complete set of root pages may still be in flight. A paged mesh has no full CPU copy in `Scene::mesh`. Keep the original model if you need to edit its vertices.

Use the installed instance to inspect the meshes without fetching page data on the calling thread.

```rust
for &mesh in instance.meshes() {
    if let Some(info) = engine.geometry_info(mesh) {
        println!(
            "mesh {} {:?}, {} active pages, {} triangles per placement",
            info.mesh, info.state, info.active_pages, info.triangles
        );
    }
}
```

| State | What the host can draw |
|---|---|
| `PendingRoots` | The mesh waits for its complete starting level. |
| `Resident` | The current set of pages covers the mesh. |
| `WaitingChildren` | The current level remains usable while detail arrives. |
| `Limited` | A capacity limit prevents the requested level. Check `fallback` and the host budgets. |
| `Failed` | Inspect `fallback` for a terminal error. |

The `Option` is empty for an ordinary mesh or a handle outside the current installation. Compare `active_pages` with `resident_pages` to see how many extra pages the renderer retains, including fallback ancestors. Use `geometry_stats()` for cumulative requests, verified bytes and uploads. Compare `fresh_read_bytes` with `delivered_bytes` to separate attributed I/O from cache and shared deliveries. The [session ledger](resource-lifecycle.md#streamed-pages) already includes the GPU allocations counted here.

On the [Apple Rust host](texture-streaming.md#apple), queue `load_cooked(source, key)` on the painter. Pass the same identifiers and the zero-based mesh ordinal to `cooked_geometry_info(source, key, mesh)`. The `SceneClient` reads the last published snapshot and can return `None` during installation or a device change. In on-demand mode, call `engine_ios::wake` after submitting a change such as `set_lod_bias` through the client. Use `unload_cooked` to release an installation or cancel a pending request. The Swift and C interfaces stay at ABI 1.
