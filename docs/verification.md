# Verification record

The original record is dated 2026-12-15. Later checks are dated separately. Results apply to the listed hardware, toolchain and revision.

## Architectural rendering verification, 2026-12-20

**Integrated build.** Staged tree `c61ca345ba7737c354c937dcb25d9976d05a6e50` used Rust 1.100.1 and source fingerprint `e4c2088bacee9224866468df2735883cfab13de354944b1fe245afece3739d04`. On Apple M5 Pro with Metal required, 1,009 renderer tests passed in the default build and 1,030 with `experimental-metal`. The all-feature workspace passed 1,836 with three ignored. Formatting, strict Clippy in both configurations and without default features for the FFI, rustdoc with warnings denied, and the offline MSRV and shader checks passed. On this engine and benchmark snapshot, the 238 Python tests covered Unreal fixture and evidence tooling (16), UE packaging (6), the device harness (26), Unity benchmark tooling (173), shader sync (6), paired performance analysis (8), and the fixed-scene harness (3). Cargo manifests and the lockfile were unchanged. The desktop cluster idle test drains previous GPU completions and queued deliveries before asserting no further wake, read or submit. Two wake timeouts occurred during a separate 24-thread stress run on an earlier snapshot. Normal parallel verification passed. A 24-thread recheck of the same final engine passed three default runs of 496 renderer library tests and three `experimental-metal` runs of 502.

**Apple.** Two fresh XCFramework checks verified ABI 1, 82 functions, 31 checked layouts and all 12 C, C++ and Swift link cells. Swift passed 71 macOS tests and 85 iOS simulator tests. The simulator demo passed its self-test with 24 recorded steps, including the OIT simulator skip, and two background cycles. The self-test and background report each recorded zero `commitsAfterClose`, `commitsOutsideSections` and `createdAfterClose`. The final demo had zero host frame drops. A timed OnDemand mutation produced one wake callback and one host present call before the display link paused again. A component run had one transient host drop. Host present calls do not measure display timing.

The demo also observed upload admission at one sample, a fixed 30 Hz request and recorded directional shadow draws. A 603 × 1311 SSAO estimator reconstructed the 1206 × 2622 output. The same frame reported two bloom levels, configured exposure 0.75 and effective tone mapping. A plain profile restored exposure 1 and 4× MSAA. Focused Apple tests exercised capability refresh after simulated recovery on Mac Metal while the refusal stayed visible and no matching frame was published.

**Benchmark packaging and simulator controls.** The demo and three Rust benchmark apps built as unsigned arm64 iPhoneOS Release bundles. Their native suite and aligned U03/1x and IFC packs contained three byte-identical indices, 17 manifests and 123 payloads. The final Rust simulator repeat passed all 15 standard workload entries, 24 material-schema cases and four expected refusals, including two unsupported features and two invalid inputs. It matched 42 checkpoint PNGs byte for byte against the preceding verified run, with the same profile, manifest and dimensions. The sweep covered both AA modes across native and aligned IFC at 60 Hz, aligned IFC at 30 Hz, and aligned U03/1x at 60 Hz. The Rust simulator captures and generic iPhoneOS packages provide functional and packaging evidence. For individual offscreen controls, see [architectural rendering measurements](performance.md#architectural-rendering-controls).

### Repeat the integrated checks

From the repository root with the toolchain and dependencies cached, run

```sh
export W3D_REQUIRE_GPU=1 CARGO_NET_OFFLINE=true
cargo fmt --all -- --check
cargo test -p engine-render --locked --offline
cargo test -p engine-render --no-default-features --features experimental-metal --locked --offline
cargo test --workspace --all-features --locked --offline
cargo clippy --workspace --all-targets --all-features --locked --offline -- -D warnings
cargo test -p engine-ffi --test header_conformance --locked --offline
```

Rebuild the [XCFramework](swift-integration.md#building-the-xcframework) against the same sources. For Swift and the [demo](swift-integration.md#the-demo-app), set `SIMULATOR_UDID` to the identifier of the authorized simulator and retain the resulting smoke report.

```sh
tools/build/check-xcframework.sh
swift test
tools/ci/ios-sim-smoke.sh --device "$SIMULATOR_UDID" --background-cycles 2
```

**Signed iPhone images.** The later lit U03/1x Forward CP01 pair passed at 4× MSAA and a direct 1208 × 2624 output. Full-image SSIM was 0.996468, minimum tile SSIM was 0.996392, and foreground coverage differed by 0.0539 percentage points. The Rust PNG matched the earlier failed pairing byte for byte. The Unreal PNG came from a new signed cook. This verifies one lit pose at this setting. Six Central IFC geometry and unlit-colour pairs passed again at the same output size. Eleven of the twelve IFC PNGs matched the earlier session byte for byte. The changed UE Mobile Deferred CP01 PNG still passed with full-image SSIM 0.994340 and minimum tile SSIM 0.996125. The original Rust 1206 × 2622 reference remained separate. The signed image session captured 14 images across both workloads and collected no timing or energy measurements. The archived evidence is bound to staged tree `5a3ab4057c0e3ae8e8848eb4fbd4200527bdc8ac` and the signed executables recorded in its receipts. It predates the opt-in footprint code in the benchmark apps. See [device checkpoint results](../benchmarks/unreal-ios/README.md#device-checkpoint-results) for the earlier image evidence and its limits.

### Later offline benchmark tools

The later benchmark-only changes added workload-scoped decisions, signed Rust evidence packaging, the Instruments XML diagnostic and opt-in app process-footprint sampling. The engine source was unchanged. The offline evidence archiver verified signed Control and IFC archives against their original Rust install receipts. The XML parser was checked against fixtures and previously retained Rust/Unity traces. The new Rust Release and UE iOS Shipping apps were signed locally for the IFC Mobile Forward 4× comparison at a 60 Hz target. A fresh image gate is required before an opted-in device replay. The later Python tool checks passed 283 cases across benchmark fixtures, decisions, archive and trace validation (44), the device harness (43), UE packaging (6), Unity tooling (173), and shader sync, pair analysis and the fixed-scene harness (17). The C++ footprint schedule passed 10 desktop cases normally and with AddressSanitizer and UndefinedBehaviorSanitizer. Swift passed 15 footprint schedule, six replay window and 24 material cases. Simulator functional checks covered 15 standard scenes and four expected refusals. All 42 reference PNGs matched.

### Follow-up controls

The Apple ABI 1 header adds one function for 83 total exports, preserving the 31 checked structure layouts. The counts above apply to the earlier build. Packed static Unlit tests exercise all four strides, reference pixels, MSAA, batching, alpha-tested shadows, LOD restrictions and device upload recovery on Mac Metal. An exact-depth overlap fixture exposed a pipeline-order dependency. The offset-depth controls matched at 1× and 4×. Simulator IFC checkpoints matched all 18 PNGs across the two AA profiles. Separately, the same signed Rust Release app produced byte-identical PNGs at three physical-device views with each mesh layout. See [footprint sampling and controls](../benchmarks/unreal-ios/README.md#retained-ifc-footprint-measurements).

The resident indirect Metal regression changes the camera with a stable resident table and compares GPU frustum results to a CPU reference and a fresh table. Tests also cover ordered draw and data changes that reject reuse. See [resident-table measurements](performance.md#resident-indirect-table-reuse-during-camera-motion).

The [U03/1x verification history](../benchmarks/unreal-ios/README.md#full-lit-u031x-gate-history) retains the signed full v1 and v2 failures. The independently pinned endpoint verifier reproduced the archived A1 result with exit code 2. The two conditional passes leave the full set unavailable. None of these control paths grants replay eligibility. The controlled IFC trace workflow passed synthetic fixture checks and completed paired capture on a physical iPhone. Independent offline verification corroborated the diagnostic. The records remain private.

## Unlit material bindings on Metal, 2026-12-20

The [binding change](performance.md#unlit-material-bindings-on-metal) and its regression tests produced source fingerprint `f14b4e340c70`. Rust 1.100.1 passed 878 default renderer tests and 896 with `experimental-metal`. The all-feature workspace run passed 1,673 tests with three ignored. Both strict Clippy configurations, formatting, rustdoc, shader and MSRV checks passed. All seven manifests, the lockfile and C ABI version 1 stayed unchanged.

On Apple M5 Pro, the material tests compared the built-in Unlit shader with the smaller layout and with the full layout forced by storage or raw bindings. They covered sRGB and linear targets, alpha rejection, 4× MSAA, depth and occlusion passes, a custom shader using the fourth texture slot, a PBR draw using environment lighting in the same pass and both Metal transparency entry points. A streamed preview changed the displayed color and the pinned texture version together when the selected mip changed. Each Apple host configuration passed 305 unit tests and five Metal integration tests.

The release replays passed 17 geometry image comparisons and 27 exact GPU-driven image comparisons. All 24 visibility comparisons reproduced the previous error counts, with at most three code values of difference in any channel and no silhouette errors. Both independent XCFramework builds matched the source fingerprint and passed 12 link checks. The macOS Swift suite passed 62 tests. The iOS simulator passed 76 tests, 23 self-test steps and two background cycles. Both lifecycle checks reported zero for `commitsAfterClose`, `commitsOutsideSections` and `createdAfterClose`.

The final [seven ordinary rendering checks](performance.md#unlit-material-bindings-on-metal) used 280 fresh processes and 35,840 measured frames against `947d70a`. Frame counters and final and replay image checksums agreed for each workload. With 1,000 visible colors changed each frame, the paired median setter and encode p95 dropped 102.6 µs (19.0%, faster in ten of ten pairs). None of the 21 comparisons showed an increase above both 3% and that workload's same-build spread.

Three alternating iOS simulator pairs against `947d70a` each used 128 CPU samples per run with 13 draws, 84 instances, 11,586 triangles and 4× MSAA. Median CPU p50/p95 moved from 1,251/1,477 to 1,222/1,419 µs. The three paired CPU p95 changes were −78, −5 and −34 µs. Provisional GPU p50/p95 moved from 393/491 to 396/480 µs, with paired p95 changes of +3, +19 and −25 µs. The GPU direction varied. The simulator runs do not establish physical iPhone performance or energy use.

## Visibility rendering on Metal, 2026-12-20

The Rust 1.100.1 build with source fingerprint `df2e66de782d` passed 874 default renderer tests, 891 with `experimental-metal` and 1,668 workspace tests with all features. Three workspace tests were ignored. Both strict Clippy checks, formatting, rustdoc, shader checks and 15 playback cases passed. The build kept the same seven manifests, lockfile and C ABI version 1. The rebuilt XCFramework passed all 12 link checks in both checkouts. Swift passed 62 tests on macOS and 76 on the iOS simulator. All 23 self-test steps and two background cycles passed. The self-test and final background check both reported zero for `commitsAfterClose`, `commitsOutsideSections` and `createdAfterClose`.

The [visibility example](../README.md#try-the-visibility-buffer) generated the same 8,112-byte pack as the independent renderer tests. On Apple M5 Pro, all nine combinations of disabled, forward and visibility shading with direct, CPU reference and GPU indirect drawing ran on the selected paths.

A 96 × 72 Metal test used a two-page PBR model with three keyed placements, two material factors and a shared sRGB texture. It waited for mip zero and checked that the texture allocation, encoding and view generation stayed the same. Capturing a forward image during the switch from the coarse mip had produced a maximum channel difference of 75. That comparison mixed detail levels and was discarded.

With the texture fixed, the direct, CPU-selected and GPU-indirect visibility results matched each other byte for byte. The CPU path drew four of six slots. The indirect path dispatched one workgroup and issued six indexed indirect commands. Compared with forward shading, 54 of 6,912 pixels differed (0.78%). The largest channel difference was one 8-bit code value. The silhouettes matched. These figures describe this fixture and do not set an image tolerance.

The attachments occupied 82,944 logical bytes per frame. The table used 1,056 bytes and the sequential index buffer used 24. Both 4× MSAA and a triangle crossing the frustum selected forward shading with zero visibility upload. Restoring the original view and sample count restored indirect visibility drawing.

### Public example and independent raster checks

The [example](../README.md#try-the-visibility-buffer) uses the shared playback camera. Its framing differs slightly from the initial 96 × 72 test. At each size the direct and indirect visibility images matched exactly. Disabling visibility matched the forward reference. The table compares forward with visibility shading for the same camera, selection and mip. The high-overdraw case draws 64 layers at increasing depth toward the camera. An extra offscreen placement occupies two slots in every case.

| Size | Layers | Slots | Pixels with a difference | Maximum channel difference | Silhouette mismatches |
|---|---:|---:|---:|---:|---:|
| 96 × 72 | 1 | 6 | 84 | 1 | 0 |
| 96 × 72 | 64 | 258 | 81 | 2 | 0 |
| 640 × 480 | 1 | 6 | 1,035 | 3 | 0 |
| 640 × 480 | 64 | 258 | 1,074 | 3 | 0 |

The MSAA and clipping controls matched their forward images byte for byte. The example's generated pack, memory source, file source and slow source were checked on macOS Metal. The GPU profiling switch returned delayed main-pass observations. Several consecutive frames reported the same latest value, so the timing comparison excludes those readings.

The independent desktop test copied both ID words and depth from the accepted frame into a 198,656-byte buffer, including row padding. At 129 × 97 the ID pairs matched the CPU projection for all 12,513 pixels, with 2,738 foreground pixels. Background depth was exactly one. The maximum depth difference was 1.21 × 10⁻⁹ or less. The six actual indirect commands had instance counts of 1, 1, 0, 0, 1 and 1. All three visibility inputs produced identical output. With the texture magnified, the streamed forward image matched the ordinary model and the visibility image differed in 278 pixels by at most one code value.

The perspective test used two meshlets from one page, with 378 indices starting at zero and six starting at 378. The second meshlet exposed both local primitive IDs. The test covered overlapping triangles at equal depth, tilted placements, nonuniform scale and vertex tint. Direct and indirect rendering gave identical IDs, depth bits and color. The comparison with forward shading found 253 pixels with a one-code-value difference and no silhouette changes. Raw forward depth was unavailable.

In the original framing the center of pixel (27, 25) was 0.00050 pixels inside an ideal triangle edge. Both GPU paths drew the clear color there. Visibility returned a zero ID pair and depth one. After moving the nearest edge at least 0.016 pixels away from a pixel center, every GPU ID matched the independent projection without masking. The maximum difference from ideal depth was 2.205 × 10⁻⁷, or four `Depth32Float` steps in this scene.

The 1 × 1 subpixel case selected forward rendering. A separate 1 × 1 case with wholly offscreen geometry produced a 512-byte padded readback with background IDs and depth one. A rejected presentation transferred no readback. At a camera distance of 4 × 10¹² units, reciprocal clip W fell below the resolve shader's cutoff. The projection check now rejects that frame before visibility uploads. This removed all 1,012 error pixels and reproduced the forward image exactly.

### Detail changes and shared memory pressure

Two tests held an exact byte range in a custom source while rendering on Metal. Both used a fixed camera. The texture test held back mip zero. The first frame that sampled the new view changed 2,738 pixels, by up to 103 code values. That change requires discarding history on the sampling frame. The following frame kept the new view and had no second reset. The ID and depth buffers stayed identical. Against forward rendering at the new mip, 278 pixels differed by one code value.

The geometry test held back a 321-byte child page. The asset catalog advanced from one page to three while the renderer was still drawing the original triangle. That frame kept the same ID, depth, color and history. The first frame to draw the new cut used all three triangles and reset history. With mip zero fixed, the one-page and three-page images differed from their forward counterparts in 54 and 40 pixels respectively, by at most one code value.

The memory tests paired an idle renderer with a second consumer in the same service, two services sharing a global budget, and separate global budgets sharing a device budget. Mandatory geometry and texture requests regained space from optional positions. A reader holding a position page kept its bytes charged. Releasing the last reader allowed the blocked request to proceed without an extra frame from the idle owner. Synchronous source opening and metadata capture also reclaimed space before rejecting a request.

### Apple host visibility checks

The macOS Metal `ScenePainter` test exercised the real submission gate at 192 × 192 with one sample, two pages and two materials. Forward and visibility shading covered the same 10,512 foreground pixels. Of 36,864 pixels, 147 differed by at most one code value. A 550-byte allowance selected forward rendering. A rejected submission left the previous accepted plan intact. Reopening the gate, changing the camera, resizing, reattaching and replacing the device all exercised the history checks. A registered host resumed from zero size with a new allocation and no previous projection.

The default and `experimental-metal` configurations each passed 305 Apple library tests and three native integration tests. The simulator checks below exercise the default app. The Apple visibility results come from macOS Metal.

### Visibility measurements and ordinary controls

The [eight visibility comparisons](performance.md#visibility-shading-on-metal) covered 320 release processes and 40,960 timed frames. Every 40 ms idle window recorded zero reads, submissions and wakes. Neither the warmup nor the timed batches added any source bytes. A separate instrumented build collected 20,480 matched GPU intervals in 160 processes. All 480 final images, including the instrumented runs, matched their corresponding replays. The GPU period was one nanosecond per tick. Neither run measured whole-frame GPU execution or power.

Before the follow-up material experiment, seven ordinary workloads with the new rendering options disabled matched images and counters against `947d70a` across 280 launches and 35,840 measured frames. One of 21 p95 comparisons crossed both checks for a slowdown. Updating 1,000 visible materials each frame added 22.0 µs to setters and encoding (+4.1%, higher in nine of ten pairs). The absolute same-build p90 spread was 17.2 µs. The GPU main pass and time through submission and wait stayed within same-build variation in that scene. The [earlier geometry result](#ordinary-rendering-with-paging-disabled) showed the same direction. The [Unlit binding comparison](performance.md#unlit-material-bindings-on-metal) addresses that workload. The specific cause of the earlier difference remains unknown.

In the iOS simulator, three alternating pairs against `947d70a` used 128 CPU samples per run. Every run reported 13 draws, 84 instances, 11,586 triangles and four samples per pixel. Median CPU p50/p95 moved from 1,207/1,368 to 1,234/1,400 µs. Provisional GPU p50/p95 moved from 372/457 to 384/472 µs. The three GPU p95 differences were +12, +12 and +19 µs. The median of the three paired changes was +12 µs (2.6%). The simulator exercises the default forward app. These short runs do not measure iPhone performance, power or the optional visibility pass.

## GPU-driven drawing on Metal, 2026-12-20

The Rust 1.100.1 build with source fingerprint `dc7024ffa076` passed 845 default renderer tests, 862 with `experimental-metal` and 1,637 workspace tests with all features. Three workspace tests were ignored. Both strict Clippy checks, rustdoc, formatting, the shader checks and 15 asset playback cases passed. The rebuilt XCFramework matched the sources and passed all 12 link checks. Swift passed 62 tests on macOS and 76 on the iOS simulator. All 23 self-test steps and two background cycles completed. The self-test and the final background check both reported zero for `commitsAfterClose`, `commitsOutsideSections` and `createdAfterClose`.

The [cluster drawing](gpu-driven-rendering.md) tests used macOS Metal on Apple M5 Pro with `W3D_REQUIRE_GPU=1`. The two-page PBR model used two materials and three keyed placements. Ordinary drawing, direct page drawing, CPU selection and GPU indirect drawing produced identical RGBA images. The test copied the 120 bytes of indexed arguments consumed by the actual draw. Four records drew one triangle each. Both records for the offscreen placement had zero instances. Reducing the slot allowance by one preserved the direct image. Exhausting the frame's resource-use capacity with a depth prepass also preserved the image and both pages. Restoring capacity restored indirect drawing.

Separate tests excluded CPU dispatch for one missing geometry page or texture mip. The worker read the indicated range once, delivered it and published the same number of bytes. A second session cleared just the corresponding bit after the GPU report arrived. In that run the worker left the range unread and the parent or coarse mip remained visible.

| Request | Pack offset in bytes | Bytes read and published | Reads with the bit cleared |
|---|---:|---:|---:|
| Child geometry page | 2,272 | 321 | 0 |
| Finer texture mip | 3,344 | 4,096 | 0 |

These controls establish draw and request behavior on the test fixtures. They do not measure a speedup.

### Cluster commands and rejection

The [README example](../README.md#try-gpu-driven-drawing) recorded four indirect calls for the opaque patch and kept the masked patch on the direct path. Its output matched the original paged PNG byte for byte. A separate clip test compared actual argument words with a double-precision reference for 63, 64 and 65 candidates. Stable bounds entirely behind the camera were rejected. A triangle crossing the eye plane was retained.

The two larger packs each represented 1,179,648 triangles at full detail. Direct, CPU reference and GPU indirect images matched the ordinary two-draw reference from the earlier geometry test. The new example refused the original oversized ordinary page under the default page limit. The reference came from the earlier run with a larger allowance.

| Pack | Active pages | Direct draws | Indirect calls | Argument bytes | Total draws with GPU culling |
|---|---:|---:|---:|---:|---:|
| Single level | 128 | 256 | 5,504 | 110,080 | 5,632 |
| Three authored levels | 1,024 | 2,048 | 6,144 | 122,880 | 7,168 |

A separate fixture used two opaque patches with standard vertex layouts. In three far views the GPU tested 400 resident slots and retained 100, 20 and 4 respectively. Each frame also reserved 400 request records. All four view images in each run matched direct rendering. The streaming worker fetched all 14 geometry ranges in each run. The split between CPU and GPU requests can change with worker timing.

### Apple host cluster checks

The Rust `ScenePainter` used one indirect command for the parent and three after refinement. A desktop feedback request on the restricted Apple host produced CPU demand, `RestrictedHost` and zero readback copies. A separate Metal test captured the result after admission and completion using a test surface with copy access. Direct, indirect, two capacity fallbacks and restored indirect rendering produced identical 192 × 192 images with 11,781 foreground pixels.

Unloading the last cooked asset previously retained one cached table, costing 2,535 CPU bytes, 208 GPU bytes and one slot. Both explicit unload and removal detected by binding validation released it in the corrected build. The last accepted frame identity remained available. A request to unload a different scene left the live table reusable.

### Cluster measurements and ordinary controls

The [eight cluster comparisons](performance.md#gpu-driven-drawing-on-metal) covered 320 release processes and 40,960 timed frames. All 320 idle windows recorded zero new reads, submissions and wakes for 40 ms. The timed sequences added no source reads. Every indirect run used CPU demand with zero request-only argument slots. The separate feedback checks above include those extra records. Replay verified 27 exact RGBA comparisons, two full-detail packs and three rejection controls.

The 128-page pack read 34,800,363 bytes in each arm. Median time to the first complete root draw was 66.6 ms with direct drawing and 68.6 ms with indirect drawing. The first view settled in 79.4 and 82.2 ms, respectively. Peak GPU charges in the streaming ledger were 31.10 and 32.23 MB. The three-level pack read 58,143,127 bytes in each arm. Its roots appeared in 38.8 and 40.7 ms. Reaching the settled view took 506.1 and 807.6 ms, with peak GPU charges of 47.28 and 48.11 MB. Median wake counts through the idle check were 4,055 and 4,120. These measurements describe the loading sequence and tracked allocations. They exclude process memory and whole-device power.

Seven ordinary controls against `947d70a` matched images and counters over 35,840 measured frames. With 1,000 visible materials updated every frame, the paired median increase in setter and encode p95 was 37.4 µs (6.8%, positive in eight of ten pairs). Same-build variation reached 64.5 µs. The increase had the same direction as the earlier [geometry test](#ordinary-rendering-with-paging-disabled). Its cause remains unresolved.

The iOS simulator compared three alternating pairs against `947d70a`. All six runs reported 13 draws, 84 instances, 11,586 triangles and four samples per pixel. With 128 steady CPU samples per run, median CPU p50/p95 changed from 1,134/1,373 to 1,171/1,385 µs. Provisional GPU p50/p95 changed from 340/467 to 366/469 µs. The simulator values cannot establish physical iPhone performance or energy use.

## Paged geometry integration, 2026-12-20

On Apple M5 Pro with Rust 1.100.1 and Metal required, the default renderer suite passed 818 tests. The `experimental-metal` configuration passed 835. The all-features workspace run passed 1,608, with three ignored. Formatting, both workspace Clippy configurations, strict rustdoc, toolchain checks and six shader synchronization tests passed. The [README example](../README.md#try-geometry-streaming) reproduced the reference pack and final PNG byte for byte.

The rebuilt XCFramework passed all 12 link checks and matched the source fingerprint in both the integration and verification checkouts. Swift passed 62 tests on macOS and 76 on the iOS simulator. The demo completed 23 self-test steps and two background cycles. At both checks, `commitsAfterClose`, `commitsOutsideSections` and `createdAfterClose` were zero. The Apple streaming tests used macOS Metal. This run has no physical iPhone or energy measurement.

### Geometry playback comparisons

The Apple M5 Pro run on December 20 used the paged geometry build with source fingerprint `7108e6ac4fff`. Seven default-renderer controls covered 35,840 measured frames. Six playback comparisons covered another 30,720. Each comparison used ten same-build pairs and ten alternating comparison pairs. Each process rendered 192 warmup frames and 128 measured frames. The tests checked the final image and timing records of every process. One interrupted set of leaf-level runs was excluded and repeated in full with the same executables and pack.

For the [two-level comparison](performance.md#when-paging-costs-more), the paired median increases in CPU p95 were 93.6 µs at the roots and 248.5 µs at the leaves. The corresponding 90th percentiles of absolute same-build differences were 40.3 and 13.4 µs. More draws increased CPU cost at equal triangle counts. GPU timestamps covered the main pass. Neither view showed a GPU change beyond same-build variation.

Holding the paged asset and draw counts fixed gave a different comparison. Relative to the earlier implementation before batching, median paired CPU p95 fell by 214 µs for roots and 1,345 µs for leaves, above same-build differences of 121 and 1,167 µs. Root submission p95 increased by 2.75 µs against 2.58 µs of same-build variation. The cause of that small increase is unresolved. During loading the median wake count rose from 320.5 to 369 for roots and fell from 1,848 to 1,088.5 for leaves. All current paged runs recorded zero new reads, submissions and wakes in the 40 ms idle window. These counters do not measure energy.

### Ordinary rendering with paging disabled

The same release build showed a regression against `947d70a` when all 1,000 materials were edited and visible. CPU encode p95 increased in all ten pairs. The paired median increase was 39.4 µs (7.3%) against 20.9 µs of same-build variation. The other six default scenes stayed below the combined threshold of 3% and the 90th percentile of same-build absolute differences.

An experiment selected a separate ordinary draw loop when no pages were drawable. In the direct comparison with the original paged-capable build, the 44.3 µs reduction in encode p95 was smaller than the 131.3 µs of same-build variation. Against the original baseline, the experimental loop still added 42.3 µs. The experiment was left out.

Two diagnostic builds timed individual stages. In the first, the final steps including command-buffer completion accounted for a 37.9 µs p95 increase. In the second, the narrower `CommandEncoder::finish` measurement rose by 8.9 µs against 32.3 µs of same-build variation. Both runs found a small extra cost recording the main batches, 3.1 and 2.6 µs respectively. Images, draw counts, instances and upload volumes matched. The diagnostics do not explain the full release-build difference. Retest the uninstrumented workload when changing the renderer.

### Fixed-scene simulator controls

The same build and `947d70a` ran the demo at 1206 × 2622 with 13 draws, 84 instances, 11,586 triangles and 4× MSAA. Every run used 128 stable frames. In the first three pairs, median CPU p50 / p95 went from 1,177 / 1,339 to 1,167 / 1,416 µs. Provisional GPU p50 / p95 went from 375 / 454 to 367 / 453 µs.

Ten same-build pairs and ten further alternating pairs tested whether that CPU difference persisted. All 40 runs matched the original workload and source hashes for the demo. The columns below show each side’s median and the median of the ten within-pair differences, computed separately. All times are in microseconds.

| Metric | Baseline | Paged-capable build | Paired difference | Same-build absolute difference p90 |
|---|---:|---:|---:|---:|
| CPU p50 | 1,163 | 1,161.5 | −4 | 154 |
| CPU p95 | 1,411.5 | 1,385 | −11 | 74 |
| Provisional GPU p50 | 394 | 394 | +1 | 38 |
| Provisional GPU p95 | 518.5 | 498 | +1.5 | 37 |

CPU p95 rose in five pairs and fell in five. None of the four differences exceeded same-build variation. The demo exercises the default path. The simulator cannot establish physical-device GPU time or battery impact.

### Competing geometry requests

The Metal regression held four detail pages ready for upload for one model, then enabled depth and shadow passes. The selected level needed 12 tracked uses against a limit of 11. The renderer kept the complete parent and made room for a second model. The test counted one read of the second model’s root and confirmed both models were drawn together.

Hiding the second model preserved its reservation. Unloading it let the first recover all seven triangles without a camera change. Both stages returned to idle. This sequence passed ten consecutive runs in each renderer configuration. A separate pressure test required the release of two ready pages. The scheduler released at most one per service step, and kept all the pages while releasing them would still leave too little memory.

### Placement notifications

An earlier run counted one late notification in a warm interval. A controlled worker delay reproduced it after the last cold upload. Encoding a camera change could also post a notification. The test now waits for the worker before each interval and after the idle probes. Ten release runs passed all 40 tests. All 80 placement cases recorded one setup notification and zero warm notifications, reads, submissions or allocations on the service thread. For 10,000 distant placements, the native ASTC case used 5 calls with the default view budget. The uncompressed control used 10,002 calls with a one-placement budget.

## Paged geometry compiler, 2026-12-20

On the M5 Pro with Rust 1.100.1, the [offline compiler](geometry-streaming.md#build-and-check-an-example) passed 82 tests. Two more tests ran separately with the installed Xcode TextureConverter. They covered 96 combinations of compressed texture format and dimensions and checked decoded pixels. The glTF core suite passed 287 tests with one ignored.

The compiler produced byte-identical three-level stress packs on two runs. Full verification checked all 1,814 pages. Input hashes stayed unchanged. The ordinary inspector skipped geometry bodies, and full verification rejected a corrupted body. An oversized split file left no published output. Each row below covers geometry only. The last column sums the packed vertices and indices for every level, including levels that can replace each other.

| Fixture | Parts | Index bytes | Total geometry bytes on disk | Vertex and index bytes |
|---|---:|---:|---:|---:|
| Tiny, three levels | 14 | 2,228 | 10,232 | 5,232 |
| Stress, two levels | 768 | 89,668 | 20,035,140 | 16,482,304 |
| Stress, three levels | 1,792 | 208,476 | 56,768,092 | 45,973,504 |

### Geometry content reads

The [stress example](geometry-streaming.md#check-a-large-scene) ran from a local file, an in-memory pack and a delayed source on Apple M5 Pro Metal. Each row reached the same reference image with all three sources. The file runs read each requested content part once. The byte counts exclude the geometry index, pack probe, material data and textures. Uploaded bytes include retained ancestors. The last two columns describe the final frame.

| Pack and view | Parts read | File content bytes | Uploaded bytes | Active bytes | Main draws | Triangles |
|---|---:|---:|---:|---:|---:|---:|
| Two levels, far | 256 | 6,096,896 | 5,144,576 | 5,144,576 | 512 | 131,072 |
| Two levels, near | 768 | 19,945,472 | 16,482,304 | 11,337,728 | 1,024 | 393,216 |
| Three levels, near | 1,792 | 56,559,616 | 45,973,504 | 29,491,200 | 2,048 | 1,179,648 |

All nine runs reported zero additional submissions, reads and wakes over the 40 ms idle window. Eight more comparisons covered glTF and GLB with ordinary and paged geometry, each using raw and native textures. Each output matched the corresponding ordinary reference. The six-view example also returned to identical far and near images.

### Geometry image and depth controls

On Apple M5 Pro Metal, the three-level stress fixture at full detail, the same source split into pages without authored levels and the ordinary mesh produced identical 640 × 480 images. All three drew 1,179,648 triangles across four placements and covered 64,541 foreground pixels. The ordinary geometry body was 25,985,582 bytes. The default single-page loader rejected it. The ordinary comparison used a diagnostic build with 32 MiB limits for the geometry body, page, root read and upload. The paged runs kept their usual page limits.

An independent test varied one interior vertex attribute at a time on a flat subdivision. Vertex color, UV, normal, tangent direction, tangent sign and alpha masking all changed visible pixels. The complete child selection matched the ordinary source in every case. A separate off-camera caster changed both directional and local shadow results on a visible receiver.

A desktop diagnostic copied the single-sample `Depth32Float` attachment after the depth prepass and before the main pass. Each 64 × 64 comparison checked every depth word and RGBA pixel against an ordinary mesh. All differences were zero. The number of pixels where foreground geometry hid a separately rendered background was 221 for orthographic overlap, 1,516 for perspective near-plane clipping and 1,456 for the mirrored perspective case. This check applies to the single-sample prepass. The renderer defaults to 4× MSAA.

## Rust 2024 migration checks, 2026-12-20

On macOS with Rust 1.100.1, workspace checks passed for all targets with default features and with all features. Formatting, workspace Clippy with all features, and workspace rustdoc passed with warnings denied for Clippy and rustdoc. The locked, offline `engine-core` run with the glTF feature passed 286 tests, with one ignored.

## Local streaming and renderer checks, 2026-12-18

On Apple M5 Pro with Metal required, the default renderer suite passed 720 tests. With `--no-default-features --features experimental-metal` it passed 737. The all-features workspace run passed 1,501 with three ignored. The two opt-in converter tests ran separately and checked 96 combinations of format and extent. Rust 1.87.0 checked the workspace and glTF examples. Both Clippy configurations and strict rustdoc passed.

The XCFramework passed all 12 link checks and the source freshness check. Swift passed 62 tests on macOS and 76 on the iOS simulator. The simulator demo passed 23 self-test steps and two background cycles. `commitsAfterClose`, `commitsOutsideSections` and `createdAfterClose` were all zero at both checks. There was no physical-device or battery measurement for this run.

For a starting point, run the [local buffer example](streaming.md#run-the-storage-buffer-example) and [texture checks](texture-streaming.md#reproduce-the-streaming-checks). The complete playback matrix also varied the source, pack and requested format. The buffer example read 272 bytes including metadata, uploaded 48 bytes and submitted no additional frames after settling for each of the file, memory and custom sources. The texture checks covered 15 combinations. Native and uncompressed paths have different expected pixel values. Compare each against its own reference.

The [README example](../README.md#try-texture-streaming) used a separate fixture with five 240×240 textures. Both runs reached full resolution in 49 reads. Raw mode read 1,553,839 bytes and uploaded 2,015,040 texture bytes. Automatic selection used ASTC on this Mac, read 289,571 bytes and uploaded 357,552 texture bytes. Both showed zero additional reads, submissions and wakes after settling. GPU and staging charges returned to zero on unload.

In the simulator, three paired runs with the same camera, 128 CPU samples, 13 draws and 11,586 triangles gave the following medians of per-run frame times. These compare the buffer-streaming build with the texture-streaming build using the default render path. The simulator GPU clock is provisional.

| Build | CPU p50 | CPU p95 | GPU p50 | GPU p95 |
|---|---:|---:|---:|---:|
| Buffer streaming | 1,280 µs | 1,561 µs | 412 µs | 558 µs |
| Texture streaming | 1,251 µs | 1,514 µs | 392 µs | 528 µs |

See [the paired Metal measurements](performance.md#time-to-reach-the-close-view) for streaming and default-path controls on the Mac.

## Machines

The machine table, summary and release evidence below record earlier revisions. For the current toolchain and minimum Rust version, see [Prerequisites](getting-started.md#prerequisites).

| | |
|---|---|
| Mac | Apple M5 Pro, macOS 27.0.1 (27.3 for the 0.1.1 re-run), Xcode 27.2, Swift 6.4.2, Rust 1.98.1 (and 1.87.0 for the MSRV checks) |
| iOS simulator | iPhone 18 Pro, iOS 27.0 (arm64); iOS 27.2 and an iPhone 17 Pro on iOS 26.5 for the 0.1.1 re-run |
| Physical device | iPhone 18 Pro, iOS 27.2.1 |

## Summary

| Category | Status |
|---|---|
| Rust tests on macOS with real Metal (`W3D_REQUIRE_GPU=1 cargo test --workspace`) | PASS |
| `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo build --workspace --release` | PASS |
| C header conformance | PASS |
| Cross-compilation checks (Linux `cargo check`; iOS static libraries) | PASS (built or type-checked, not run on Linux) |
| Swift package tests on macOS (`swift test`) | PASS |
| Swift package tests on the iOS simulator (`xcodebuild test`) | PASS |
| Demo app builds (simulator Debug, generic iOS Release) | PASS |
| Demo self-test on the simulator | PASS |
| Background/foreground cycle on the simulator | PASS |
| Demo self-test on the physical device | PASS |
| Background/foreground cycles on the physical device (three) | PASS |
| Lock and unlock on the physical device | PASS |
| Rotation on the physical device | PASS |
| Presentation rate on the physical device | Observed, see below |
| System-generated memory warning | NOT RUN (only the API path was exercised) |
| Real device loss | NOT RUN (only simulated, on macOS) |
| iPad | NOT RUN |
| Physical device with iOS below 27 | NOT RUN |
| x86_64 simulator slice at run time | NOT RUN (built only) |
| Intel Macs | NOT RUN |
| Linux, Windows, Android, Web at run time | NOT RUN |
| GitHub Actions workflow | PASS up to the `wgpu` 31.0.1 upgrade; for the 0.1.1 change, 11 of 14 jobs passed and the three remaining macOS jobs were cancelled to save Actions quota (see [Continuous integration](#continuous-integration)) |
| MSRV 1.87 | PASS: `cargo check` (`--locked`) on 1.87.0 for macOS, `x86_64-unknown-linux-gnu`, `aarch64-apple-ios` and the `gltf` feature, plus `W3D_REQUIRE_GPU=1 cargo +1.87.0 test --workspace --locked` (455 tests, 0 failures) |
| `v0.1.0` release consumption (URL) | PASS: asset checksum, clean SwiftPM URL consumer (`macOS` run + `iOS Simulator` build) and anonymous tag clone |
| `v0.1.1` release consumption (URL) | PASS: asset checksum, clean SwiftPM URL consumer (`macOS` run + `iOS Simulator` build), anonymous tag clone, and the Swift tests on the simulator against the released XCFramework |

The simulator, device and Swift results in the sections below were initially recorded before the renderer API change of the same day (see [CHANGELOG.md](../CHANGELOG.md)); the Rust, MSRV, Swift, XCFramework, simulator self-test and physical device self-test suites were re-run after the API changes and submodule split under [Re-run after the API changes](#re-run-after-the-api-changes).

## Evidence

### Rust, macOS (real Metal)

`W3D_REQUIRE_GPU=1 cargo test --workspace`: 453 tests, all passed.

- engine-core: 137 unit tests (142 with `--features gltf`) and 5 doc tests.
- engine-render: 64 unit tests, 39 GPU integration tests in 5 files (`gpu_api` 8, `gpu_custom` 8, `gpu_deferred_uploads` 1, `gpu_lifecycle` 10, `gpu_render` 12) and 1 doc test.
- engine-ios: 180 unit tests and 1 real-Metal lifecycle scenario.
- engine-ffi: 4 unit tests, 5 header-conformance tests and 1 real-Metal end-to-end test through the C ABI.
- examples: 9 unit tests and 7 scene regression tests.

`cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo build --workspace --release` passed.

Header conformance: every function declared in the header has a definition and vice versa; struct layouts, enum values and constants were compared against a C compile of the header; the header compiles as C99 with `-Wall -Wextra -Wpedantic -Werror` and as C++.

### MSRV (Rust 1.87.0)

The revision under test declared `rust-version = "1.87"`. It was checked with a Rust 1.87.0 toolchain and the committed `Cargo.lock`, in which `ordered-float` is pinned to 5.4.0 and `image` to 0.25.9 (their newer releases need Rust 1.90 and 1.88 respectively):

- `cargo check --workspace --all-targets --locked` passed for macOS and for `x86_64-unknown-linux-gnu`;
- `cargo check -p engine-examples --features gltf` passed;
- `cargo check -p engine-ffi --target aarch64-apple-ios` passed;
- `W3D_REQUIRE_GPU=1 cargo +1.87.0 test --workspace --locked` passed on macOS with real Metal after the renderer API change and submodule split (453 tests, 0 failures).

Nothing was run on 1.87.0 on Linux. The CI workflow's `msrv` job (`cargo +1.87.0 check --workspace --all-targets --locked` and `--features gltf --locked`) passed on both `ubuntu-latest` and `macos-latest`.

### Cross-compilation

`cargo check` of the four library crates for `x86_64-unknown-linux-gnu` passed (nothing was run there). The release static library was built for `aarch64-apple-ios`, `aarch64-apple-ios-sim` and `x86_64-apple-ios` at deployment target 15.0.

### Swift package

`swift build` and `swift test` on macOS: 19 tests, 0 failures. `xcodebuild test` on the iOS simulator: 19 tests, 0 failures. The sources compile without warnings with strict concurrency checking (`complete`) and in Swift 6 language mode.

### Demo builds

A simulator Debug build and a generic iOS Release build (`CODE_SIGNING_ALLOWED=NO`) succeeded.

### iOS simulator run

The built-in self-test passed (13 steps): reach running; 120 presented frames; on-demand idle for 2 s with presented and committed-buffer counts unchanged; one scene mutation gives exactly one extra frame; back to continuous; five detach, retired and re-attach cycles; view resize; memory warning through the API; final invariants. In a background/foreground cycle no command buffer was committed after the close, and rendering resumed on the same surface.

### Physical iPhone 18 Pro, iOS 27.2.1 (Debug build)

**Self-test.** The same self-test passed in 9.6 s (13 steps).

**Three background/foreground cycles** (another app in the foreground for about 7 s each, then back). On every `willResignActive`, GPU submission was closed first. `commitsAfterClose` 0, `commitsOutsideSections` 0, `createdAfterClose` 0, `unseen` 0, `forwarded` 0, handler failures 0. No buffer was scheduled or finished after background entry. All GPU work of the closed epoch had completed and the epoch was closed out 4.2 to 6.3 ms after the close call, about 790 ms before `didEnterBackground` arrived. Exactly one already-encoded frame was dropped uncommitted per resign. Rendering resumed on the same surface after the activation settle interval, without re-creating the surface. Totals at the end of that run: 19 964 command buffers committed, 0 errored, 1 device, 0 device losses, 0 surfaces retained.

**Lock and unlock** (side button, 12 s locked). Locking: `willResignActive` (GPU submission closed first; the epoch was closed out 5.5 ms after the close call with all GPU work completed); 1.47 s later a brief `didBecomeActive`; 20 ms later `willResignActive`; 2 ms after that `didEnterBackground`. During the 20 ms activation no command buffer was created or committed (the 50 ms activation settle interval held rendering back). Nothing was scheduled or finished after background entry. `commitsAfterClose` 0, `commitsOutsideSections` 0, `unseen` 0, `forwarded` 0. Unlocking: `willEnterForeground`; `didBecomeActive` 0.8 s later; rendering resumed on the same surface about 50 ms after that; the system resigned the app once more about 150 ms later (one already-encoded frame was dropped uncommitted and submission was closed again); `didBecomeActive` 2.3 s later; rendering resumed on the same surface. No surface was re-created and the halt level stayed none.

**Rotation.** One drawable resize was observed. The surface went from resize-pending to running within 8 ms (one tick) and presentation continued at 120 frames per second afterwards.

**Totals for the lock/rotation session** (about 4.3 minutes, including three app switches, the lock and unlock and the rotation): 182 126 command buffers committed, 0 errored, 26 018 frames presented, 5 frames dropped uncommitted (one per close), 5 epochs closed out, 1 device, 0 device losses, 0 surfaces retained, 0 handler failures.

**Presentation.** In continuous mode in the demo scene (8 draw calls, 79 instances, 9 786 triangles, MSAA 4), presentation ran at 120 frames per second (ProMotion). In on-demand mode an idle scene committed nothing. 7 Metal command buffers were committed per presented frame, the same on macOS and the simulator; all seven are created by wgpu (see [performance.md](performance.md)).

### Re-run after the API changes

Re-run on 2026-12-15 after the renderer API changes, MSRV pins, submodule split and release-tooling additions:

- **Rust (1.98.1):** `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo clippy -p engine-examples --all-targets --features gltf -- -D warnings`, `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`, `cargo build --workspace --release` and `cargo check --workspace --all-targets --target x86_64-unknown-linux-gnu` all passed. `W3D_REQUIRE_GPU=1 cargo test --workspace` passed all 453 tests (including +5 recursive source-scan tests in `engine-ios`), and `cargo test -p engine-core --features gltf` passed 142 unit tests and 5 doc tests.
- **MSRV (1.87.0, `--locked`):** `cargo +1.87.0 check --workspace --all-targets --locked` passed for macOS (0 warnings, 0 errors), `x86_64-unknown-linux-gnu`, `engine-examples --features gltf` and `engine-ffi --target aarch64-apple-ios`. `W3D_REQUIRE_GPU=1 cargo +1.87.0 test --workspace --locked` passed all 453 tests.
- **Supply chain (`cargo deny check`):** `advisories`, `bans`, `licenses` and `sources` all passed (`winit` now uses `wayland-csd-adwaita-notitle` instead of `wayland-csd-adwaita`, removing `ab_glyph`/`ttf-parser` and the earlier `RUSTSEC-2026-0192` advisory).
- **XCFramework and release tooling:** `tools/build/build-xcframework.sh --release --zip` produced `ios-arm64` (19.7 MiB), `ios-arm64_x86_64-simulator` (38.7 MiB) and `macos-arm64` (19.6 MiB), total 79 MiB, archive 19.2 MiB, with 56 exported `_w3d_` symbols and 0 local home-path strings across all three slices and `THIRD-PARTY-LICENSES.txt`. Two builds produced identical SHA-256 checksums. `tools/release/verify-release.sh 0.1.0 --local-xcframework` passed on macOS (`swift run` -> `OK 0.1.0`) and `generic/platform=iOS Simulator` (`xcodebuild`). `bash -n` and `shellcheck` (0.12.0) passed on all four scripts (after cleaning up two info/style notices on `main`).
- **Swift package:** `swift build && swift test` on macOS passed (19 tests, 0 failures); `xcodebuild test` on the iPhone 18 Pro simulator (iOS 27.0) passed (19 tests, 0 failures, with the documented Thread Performance Checker warning).
- **iOS demo (simulator and physical device):** Simulator Debug build, generic iOS Release build (`CODE_SIGNING_ALLOWED=NO`), and simulator `--self-test` passed (`W3D-SELFTEST PASS`, 13 steps in 9.12 s; `commitsAfterClose` 0, `commitsOutsideSections` 0, `createdAfterClose` 0, `unseen` 0, `forwarded` 0, `surfacesRetained` 0, `deviceLosses` 0, `buffersErrored` 0, `surfacesDropped` 5). On the physical iPhone 18 Pro (iOS 27.2.1, Debug build), `--self-test` passed (`W3D-SELFTEST PASS`, 13 steps in 9.50 s) followed by 48.00 s of steady continuous rendering at 120.0 fps and 7.00 command buffers per frame (`commitsAfterClose` 0, `commitsOutsideSections` 0, `createdAfterClose` 0, `unseen` 0, `forwarded` 0, `handlerFailures` 0, `surfacesRetained` 0, `deviceLosses` 0, `buffersErrored` 0, `surfacesDropped` 5 across 44 744 committed command buffers and 6 071 presented frames). Manual background/foreground, lock/unlock and rotation sessions were not re-run after the API changes and remain as recorded above.

### Release verification (v0.1.0)

Verified from outside after publishing tag `v0.1.0` and the GitHub release:

- **Asset checksum:** downloading `WGPU3DEngineFFI.xcframework.zip` from the `v0.1.0` GitHub release and running `swift package compute-checksum` produced `7e8664711101807ba2ff19a82e682fb71b312ffd1e76f9d2d9be210afba2640e`, matching `Package.swift` at tag `v0.1.0`.
- **Clean consumer (`tools/release/verify-release.sh 0.1.0`):** with an isolated SwiftPM cache and `.package(url: "https://github.com/ChungTau/rust-wgpu-3d-engine", exact: "0.1.0")`, `swift run` on macOS printed `OK 0.1.0` and `xcodebuild -scheme ReleaseCheck -destination 'generic/platform=iOS Simulator' build` succeeded.
- **Anonymous clone:** `GIT_TERMINAL_PROMPT=0 git -c credential.helper= clone --branch v0.1.0 --depth 1 https://github.com/ChungTau/rust-wgpu-3d-engine.git` succeeded and confirmed the tag's `Package.swift` carries the release URL and checksum.

### Re-run after wgpu 31.0.1 upgrade

Re-run on 2026-12-15 after upgrading `wgpu` and `naga` to `31.0.1` and updating `engine-ios` `PendingWrites` tracking:

- **Rust (1.98.1):** `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`, `cargo clippy -p engine-examples --all-targets --features gltf --locked -- -D warnings`, `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked`, `cargo build --workspace --release --locked` and `cargo check --workspace --all-targets --locked --target x86_64-unknown-linux-gnu` all passed. `W3D_REQUIRE_GPU=1 cargo test --workspace --locked` passed all 455 tests (including `metal_lifecycle` and +2 `PendingWrites` regression tests in `engine-ios`), and `cargo test -p engine-core --features gltf --locked` passed 142 unit tests and 5 doc tests.
- **MSRV (1.87.0, `--locked`):** `cargo +1.87.0 check --workspace --all-targets --locked` passed for macOS (0 warnings, 0 errors), `x86_64-unknown-linux-gnu`, `engine-examples --features gltf` and `engine-ffi --target aarch64-apple-ios`. `W3D_REQUIRE_GPU=1 cargo +1.87.0 test --workspace --locked` passed all 455 tests.
- **Supply chain (`cargo deny check`):** `advisories`, `bans`, `licenses` and `sources` all passed (`ordered-float` remains 5.4.0 and `image` remains 0.25.9).
- **XCFramework (`tools/build/build-xcframework.sh --release`):** produced `ios-arm64` (19.7 MiB), `ios-arm64_x86_64-simulator` (38.8 MiB) and `macos-arm64` (19.7 MiB), total 79 MiB, with 56 exported `_w3d_` symbols and 0 local home-path strings across all three slices and `THIRD-PARTY-LICENSES.txt` (68 crates: 4 workspace, 64 third-party).
- **Swift package on macOS:** `swift build && swift test` passed (19 tests, 0 failures).
- **iOS simulator (`xcodebuild test` & demo):** Simulator Debug and generic iOS Release demo builds (`CODE_SIGNING_ALLOWED=NO`) compile and link cleanly. At run time on `wgpu` 31.0.1 (reproduced across iOS 26.5, 27.0 and 27.2 simulator runtimes on macOS 27.0.1 and 27.3), `EngineTests` (11/11) and `TypesTests` (7/7) pass, while `HostLifecycleTests` fails because `wgpu-hal` 31.0.1's `icb_probe` calls `-[MTLSimDevice newIndirectCommandBufferWithDescriptor:maxCommandCount:options:]`, which aborts in simulator Metal (`not supported in the simulator`). The iOS demo simulator `--self-test` was therefore not run on `wgpu` 31.0.1. Fixed in 0.1.1; see [Re-run with the vendored `wgpu-hal` fix (0.1.1)](#re-run-with-the-vendored-wgpu-hal-fix-011).
- **Physical iPhone 18 Pro (iOS 27.2.1, Debug build):** `--self-test` passed (`W3D-SELFTEST PASS`, 13 steps in 9.52 s), followed by 49.00 s of steady continuous rendering at 119.98 fps and 8.00 command buffers per frame across 5 879 steady frames (totals across the run: 6 185 presented frames, 52 024 committed command buffers, `commitsAfterClose` 0, `commitsOutsideSections` 0, `createdAfterClose` 0, `unseen` 0, `forwarded` 0, `handlerFailures` 0, `handlersAfterLetGo` 0, `surfacesRetained` 0, `deviceLosses` 0, `buffersErrored` 0, `surfacesDropped` 5, `halt` none). Manual background/foreground, lock/unlock and rotation sessions were not re-run.

### Re-run with the vendored `wgpu-hal` fix (0.1.1)

Re-run on 2026-12-15 on macOS 27.3 after vendoring `wgpu-hal` 31.0.1 with the upstream iOS simulator fix ([gfx-rs/wgpu#11209](https://github.com/gfx-rs/wgpu/pull/11209); see [vendor/README.md](../vendor/README.md)) and bumping the version to 0.1.1:

- **Before the fix (reproduction):** with `wgpu-hal` 31.0.1 from crates.io, `xcodebuild test` of the Swift package on the iPhone 18 Pro simulator (iOS 27.2) aborted with `-[MTLSimDevice newIndirectCommandBufferWithDescriptor:maxCommandCount:options:]: failed assertion 'not supported in the simulator'` and exited with status 65.
- **Rust (1.98.1, `--locked`):** `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo clippy -p engine-examples --all-targets --features gltf -- -D warnings`, `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`, `cargo build --workspace --release` and `cargo check --workspace --all-targets --target x86_64-unknown-linux-gnu` passed with no warnings; the vendored crate is not a workspace member and is not formatted or linted. `W3D_REQUIRE_GPU=1 cargo test --workspace --locked` passed all 455 tests and `cargo test -p engine-core --features gltf` passed 142 unit tests and 5 doc tests.
- **MSRV (1.87.0, `--locked`):** `cargo check` passed for macOS, `x86_64-unknown-linux-gnu`, `engine-examples --features gltf` and `engine-ffi --target aarch64-apple-ios` with no warnings, and `W3D_REQUIRE_GPU=1 cargo +1.87.0 test --workspace --locked` passed all 455 tests.
- **Supply chain (`cargo deny check`):** `advisories`, `bans`, `licenses` and `sources` passed. `tools/release/third-party-licenses.sh` lists `wgpu-hal` 31.0.1 with its own `LICENSE.APACHE` and `LICENSE.MIT`.
- **XCFramework (`tools/build/build-xcframework.sh --release`):** `ios-arm64`, `ios-arm64_x86_64-simulator` (38.8 MiB) and `macos-arm64` (19.7 MiB) built, total 79 MiB, each with 56 exported `_w3d_` symbols and 0 local home-path strings.
- **Swift package:** `swift build && swift test` on macOS passed (19 tests, 0 failures). `xcodebuild test` passed on the iPhone 18 Pro simulator (iOS 27.2) and on an iPhone 17 Pro simulator (iOS 26.5): 19 tests, 0 failures on each.
- **iOS demo:** the simulator Debug build and the generic iOS Release build (`CODE_SIGNING_ALLOWED=NO`) succeeded. On the iPhone 18 Pro simulator (iOS 27.2), `--self-test` passed (`W3D-SELFTEST PASS`, 13 steps in 9.11 s, 253 presented frames, 4 568 committed command buffers; `commitsAfterClose` 0, `commitsOutsideSections` 0, `createdAfterClose` 0, `unseen` 0, `forwarded` 0, `surfacesRetained` 0, `deviceLosses` 0, `buffersErrored` 0).
- **Physical iPhone 18 Pro (iOS 27.2.1, Debug build of the demo against the XCFramework published as `v0.1.1`, library version `0.1.1`):** `--self-test` passed (`W3D-SELFTEST PASS`, 13 steps in 9.39 s), followed by 48.00 s of steady continuous rendering on the same surface at 119.98 fps and 8.00 command buffers per frame (5 759 frames, 0 dropped in that window). Totals across the run: 6 195 presented frames, 52 120 committed command buffers, `commitsAfterClose` 0, `commitsOutsideSections` 0, `createdAfterClose` 0, `unseen` 0, `forwarded` 0, `handlerFailures` 0, `handlersAfterLetGo` 0, `surfacesRetained` 0, `deviceLosses` 0, `buffersErrored` 0, `admissionsRefused` 0, `surfacesDropped` 5 (0 with error), `halt` none. Manual background/foreground, lock/unlock and rotation sessions were not re-run.

### Release verification (v0.1.1)

Verified after publishing tag `v0.1.1` and the GitHub release:

- **Asset checksum:** the `WGPU3DEngineFFI.xcframework.zip` downloaded from the `v0.1.1` release has SwiftPM checksum `e9bb16be7dc17bc4b578b03e843e7064d0b05020db0a74e3be96e148e5beedb0`, matching `Package.swift` at the tag, and is byte-identical to the archive built locally.
- **Clean consumer (`tools/release/verify-release.sh 0.1.1`):** with an isolated SwiftPM cache and `.package(url: "https://github.com/ChungTau/rust-wgpu-3d-engine", exact: "0.1.1")`, `swift run` on macOS printed `OK 0.1.1` and the `generic/platform=iOS Simulator` build succeeded.
- **Released binary on the simulator:** the archive's contents are identical to the local `build/WGPU3DEngineFFI.xcframework`; with it, `xcodebuild test` on the iPhone 18 Pro simulator (iOS 27.2) passed 19 tests, 0 failures.
- **Anonymous clone:** cloning tag `v0.1.1` without credentials succeeded; the tag's `Package.swift` carries the release URL and checksum, and `vendor/wgpu-hal` is present.

### Per-node immediate data (branch `feat/immediates`, not released)

Run on the branch that adds `var<immediate>` support, before it was merged:

- **Rust, macOS (real Metal):** `W3D_REQUIRE_GPU=1 cargo test --workspace --locked` passed 463 tests, 0 failures, on Rust 1.98.1 and on 1.87.0. They include `tests/gpu_immediates.rs` (nodes sharing one mesh and material read back their own immediate colours, including a node without data and one with half a block; a node's instances with data draw in one call; changing data shows on the next frame; data longer than the block skips the node; a block larger than the device allows, or any block on a device without `immediate_size`, is reported once as an interface error; invalid `immediate_size` values fail device creation), the iOS host's Metal lifecycle test with a device opened through the observed queue with `immediate_size` 16, and the C ABI Metal end-to-end test calling `w3d_node_set_immediates`.
- **Static checks:** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings` (and the examples with `gltf`), rustdoc with `-D warnings`, `cargo check` for `x86_64-unknown-linux-gnu`, `cargo +1.87.0 check` (workspace, `gltf`, `aarch64-apple-ios` for `engine-ffi`) and `cargo deny check` (advisories, bans, licenses, sources ok) passed. The iOS render-thread source scan passed after the shared helper was placed in a scanned module.
- **C header:** conformance passed with 57 functions (the new `w3d_node_set_immediates`; `W3DHostConfig.reserved` became `immediate_size` at the same offset). The release XCFramework built from the branch exports 57 `_w3d_` symbols in each of its three slices.
- **Swift package:** `swift test` on macOS and `xcodebuild test` on the iPhone 18 Pro simulator (iOS 27.2) passed 19 tests, 0 failures each.
- **iOS demo on the simulator** (iPhone 18 Pro, iOS 27.2; the demo now configures `immediateSize: 16` and draws five beacons coloured by immediate data, and its self-test also fails on any render-thread error): `--self-test` passed (`W3D-SELFTEST PASS`, 13 steps in 9.47 s, 4 648 committed command buffers; `commitsAfterClose` 0, `commitsOutsideSections` 0, `createdAfterClose` 0, `unseen` 0, `forwarded` 0, `surfacesRetained` 0, `deviceLosses` 0, `buffersErrored` 0, `halt` none). A screenshot showed the five beacons in different colours; 13 draw calls per frame. The generic iOS Release build (`CODE_SIGNING_ALLOWED=NO`) succeeded.
- **Physical iPhone 18 Pro (iOS 27.2.1, Debug build of the same demo):** `--self-test` passed (`W3D-SELFTEST PASS`, 13 steps in 9.28 s, no render errors), followed by 56.00 s of steady continuous rendering on the same surface at 119.98 fps and 8.00 command buffers per frame (6 719 frames, 0 dropped in that window; 13 nodes and 13 draw calls per frame). Totals across the run: 6 930 presented frames, 57 936 committed command buffers, `commitsAfterClose` 0, `commitsOutsideSections` 0, `createdAfterClose` 0, `unseen` 0, `forwarded` 0, `handlerFailures` 0, `handlersAfterLetGo` 0, `surfacesRetained` 0, `deviceLosses` 0, `buffersErrored` 0, `admissionsRefused` 0, `surfacesDropped` 5 (0 with error), `halt` none. Manual background/foreground, lock/unlock and rotation sessions were not run.
- **Not run:** GitHub Actions (not triggered, to save quota); immediate data on any backend other than Metal.

### Programmable blending (branch `feat/programmable-blending`, not released)

Run on the branch that adds experimental MSL fragment stages and `BlendMode::Programmable`:

- **Rust, macOS (real Metal):** `W3D_REQUIRE_GPU=1 cargo test --workspace --locked` passed 468 tests, 0 failures, on Rust 1.98.1 and on 1.87.0. They include `tests/gpu_programmable.rs`: on a device with `passthrough_shaders`, an MSL fragment stage reading `[[color(0)]]` blends with the target (an opaque quad, then two overlapping programmable quads drawn back to front, read back pixel by pixel through the 4x MSAA resolve); on a device without it the shader is reported once as an interface error and its node skipped; MSL that does not compile is reported as a device error, the node skipped and the device keeps rendering; MSL without `fs_main` is rejected before any device sees it.
- **Static checks:** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings` (and the examples with `gltf`), rustdoc with `-D warnings`, `cargo check` for `x86_64-unknown-linux-gnu`, `cargo +1.87.0 check -p engine-ffi --target aarch64-apple-ios` and `cargo deny check` (advisories, bans, licenses, sources ok) passed.
- **C header:** conformance passed with 58 functions (the new `w3d_shader_create_with_msl_fragment`; `W3D_BLEND_MODE_PROGRAMMABLE` is 4). The release XCFramework exports 58 `_w3d_` symbols in each of its three slices.
- **Swift package:** `swift test` on macOS and `xcodebuild test` on the iPhone 18 Pro simulator (iOS 27.2) passed 20 tests, 0 failures each (the new test creates an MSL-fragment shader and a programmable material; it draws nothing).
- **iOS simulator:** pipelines whose MSL fragment stage reads `[[color(0)]]` are rejected there ("reading from a rendertarget is not supported"). With the lens in the scene, the demo's self-test failed on that render error as intended; the demo now builds the lens only on devices, and its self-test then passed (`W3D-SELFTEST PASS`, 9.13 s, no render errors). The generic iOS Release build (`CODE_SIGNING_ALLOWED=NO`) succeeded.
- **Physical iPhone 18 Pro (iOS 27.2.1, Debug build; the lens enabled):** `--self-test` passed (`W3D-SELFTEST PASS`, 13 steps in 9.35 s, `errorsQueued` 0, 14 nodes and 14 draw calls per frame, 4x MSAA). A separate continuous run rendered 66.00 s at 119.99 fps and 8.00 command buffers per frame (7 919 frames, 0 dropped in that window, no render errors), with `commitsAfterClose` 0, `commitsOutsideSections` 0, `unseen` 0, `forwarded` 0, `surfacesRetained` 0, `surfacesDropped` 0, `deviceLosses` 0, `buffersErrored` 0, `admissionsRefused` 0, `halt` none. A device screenshot showed the lens's rings changing colour with what was behind them (the box above, the ground below; see the custom-rendering guide).
- **Cost of programmable blending:** a scratch benchmark in plain wgpu, run once on the iPhone 18 Pro (release build) and once on the M5 Pro Mac, compared fixed-function alpha blending, `[[color(0)]]` reads and a copy-and-sample fallback; the results are in [the custom-rendering guide](custom-rendering.md#cost). The fallback and the reads produced identical pixels on both machines.
- **Not run:** GitHub Actions (not triggered, to save quota); MSL fragment stages on Intel or AMD Macs; manual background/foreground, lock/unlock and rotation sessions with the lens; repeated or thermally monitored benchmark runs.

### Frame stages and native Metal passes (branch `feat/native-metal-pass`, not released)

Run on the branch that adds frame stages and experimental native Metal passes:

- **Rust, macOS (real Metal):** `W3D_REQUIRE_GPU=1 cargo test --workspace --locked` passed 476 tests, 0 failures, on Rust 1.98.1 and on 1.87.0. They include `engine-render/tests/gpu_stages.rs` (stages recorded with wgpu calls: their order, what each sees of the scene colour, a failing stage dropping only its frame, and the number of command buffers per set of stages), `engine-ios/tests/metal_native.rs` (`NativeMetalHooks` on a headless engine: a native render pass after the main pass changes the read-back pixels, one before it is overwritten, a failing stage reports `RenderError::Hook`) and a new step of the host lifecycle test: native compute, render and blit work in all three stages through the full host, with `unseen` 0, `forwarded` 0 and `commitsOutsideSections` 0, 16 command buffers per frame against 8 without the hooks, `frame_dropped` and `device_lost` forwarded across a simulated device loss, and failing hooks reported once, their frame dropped and the hooks removed. Source-scan tests confine the three hal accesses to `native.rs` and every command-buffer, queue, handler, commit and present call to the observer.
- **Static checks:** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings` (and the examples with `gltf`), rustdoc with `-D warnings`, `cargo check` for `x86_64-unknown-linux-gnu` and (for `engine-core`) `wasm32-unknown-unknown`, `cargo +1.87.0 check -p engine-ffi --target aarch64-apple-ios`, the 1.87.0 checks of the workspace and of the examples with `gltf`, and `cargo deny check` passed.
- **C ABI:** header conformance passed with 62 functions. The Metal end-to-end test installs hooks through the C ABI, encodes a render pass in every stage, checks that a non-descriptor object gets no encoder and that a pass used from the UI thread gets none, removes the hooks (one `release`), and checks that hooks returning false are called once, removed, released and reported; `unseen`, `commitsOutsideSections` and `missingReason` stayed 0. The release XCFramework exports 62 `_w3d_` symbols in each of its three slices, with no local home-path strings.
- **Swift package:** `swift test` on macOS and `xcodebuild test` on the iPhone 18 Pro simulator (iOS 27.2) passed 20 tests, 0 failures each. The host lifecycle test now installs native hooks through `Engine.setNativeHooks`, waits for at least 10 render encoders, then removes them and waits for their release.
- **iOS simulator (iPhone 18 Pro, iOS 27.2):** the demo, which now draws a ring with native Metal in the `AfterFrame` stage, passed its self-test (`W3D-SELFTEST PASS`, 14 steps in 10.37 s, the new `native-pass` step included; `errorsQueued` 0, `commitsAfterClose` 0, `commitsOutsideSections` 0, `createdAfterClose` 0, `unseen` 0, `forwarded` 0, `surfacesRetained` 0, `deviceLosses` 0, `buffersErrored` 0, `halt` none). The simulator reported Apple GPU family 2 and no tile shaders. The generic iOS Release build (`CODE_SIGNING_ALLOWED=NO`) succeeded.
- **Physical iPhone 18 Pro (iOS 27.2.1, Debug build):** `--self-test` passed (`W3D-SELFTEST PASS`, 14 steps in 10.42 s, `errorsQueued` 0; the device reported Apple GPU family 10 and tile shaders available), followed by 62.00 s of steady continuous rendering on the same surface at 119.97 fps and 10.00 command buffers per frame (7 438 frames, 0 dropped in that window; 8 per frame without the native stage). Totals across the run: 7 934 presented frames, 83 120 committed command buffers, `commitsAfterClose` 0, `commitsOutsideSections` 0, `createdAfterClose` 0, `unseen` 0, `forwarded` 0, `handlerFailures` 0, `handlersAfterLetGo` 0, `surfacesRetained` 0, `deviceLosses` 0, `buffersErrored` 0, `admissionsRefused` 0, `missingReason` 0, `halt` none. One background/foreground cycle with the hooks installed (another app brought to the front, then the demo again) closed on resign-active with 0 command buffers in flight and 0 committed after the close, and rendering resumed on the same surface with no render errors.
- **Not run:** GitHub Actions (not triggered, to save quota); lock/unlock and rotation with native hooks; native passes on Intel or AMD Macs.

### Tile shaders and imageblocks in a native stage (same branch, not released)

- **Rust, macOS (real Metal, Apple GPU family 10):** `W3D_REQUIRE_GPU=1 cargo test --workspace --locked` passed 479 tests, 0 failures, on Rust 1.98.1 and on 1.87.0. The three new ones (`engine-ios/tests/metal_tile.rs`) run a render pass of their own in `AfterMainPass` with 16 x 16 tiles and read back every pixel of a 64 x 64 image: values in an explicit imageblock (pipeline imageblock sample length 12 bytes) accumulate across two draws and a fullscreen draw resolves them into a 1-pixel checkerboard; with a tile kernel that averages each tile in threadgroup memory before the resolve every pixel becomes 0.5 grey (188 in sRGB, within 1); and a tile kernel reading the colour attachment as an implicit imageblock turns a drawn checkerboard into the same grey. On a GPU without tile shaders they skip with a message.
- **Static checks, C ABI and Swift:** the same set as above passed again (format, Clippy with and without `gltf`, rustdoc, the 1.87.0 checks, Linux and `wasm32` checks, `cargo deny`; header conformance with 62 functions and 62 exported `_w3d_` symbols in each XCFramework slice; `swift test` and `xcodebuild test` on the simulator, 20 tests, 0 failures each). The generic iOS Release build of the demo (`CODE_SIGNING_ALLOWED=NO`) succeeded.
- **iOS simulator (iPhone 18 Pro, iOS 27.2):** the demo reports no tile shaders there and leaves the tile stage out; its self-test passed (`W3D-SELFTEST PASS`, 14 steps in 10.16 s, `errorsQueued` 0, `commitsAfterClose` 0, `commitsOutsideSections` 0, `createdAfterClose` 0, `unseen` 0, `forwarded` 0, `surfacesRetained` 0, `deviceLosses` 0, `buffersErrored` 0, `halt` none).
- **Physical iPhone 18 Pro (iOS 27.2.1, Debug build):** the demo pixelates a disc of the scene with a tile kernel over the implicit imageblock in `AfterMainPass`, besides the ring in `AfterFrame`. `--self-test` passed (`W3D-SELFTEST PASS`, 14 steps in 10.39 s, `errorsQueued` 0; the tile kernel ran in 643 frames by the last step), followed by 67.00 s of steady continuous rendering on the same surface at 119.99 fps and 13.00 command buffers per frame (8 039 frames, 0 dropped in that window). Totals across the run: 8 546 presented frames, 116 165 committed command buffers, `commitsAfterClose` 0, `commitsOutsideSections` 0, `createdAfterClose` 0, `unseen` 0, `forwarded` 0, `handlerFailures` 0, `handlersAfterLetGo` 0, `surfacesRetained` 0, `deviceLosses` 0, `buffersErrored` 0, `admissionsRefused` 0, `missingReason` 0, `halt` none. A device screenshot showed the disc drawn in 16-pixel blocks (see the custom-rendering guide). One background/foreground cycle with both stages closed on resign-active with 0 command buffers in flight and 0 committed after the close, and rendering resumed on the same surface (840 frames presented after the return, no render errors).
- **Cost of stages:** a scratch benchmark (headless engine, 1206 x 2622, 4x MSAA, modes interleaved, 200 frames each after 30 warm-up rounds, waiting for the GPU every frame) ran twice on the iPhone 18 Pro (release build) and once on the M5 Pro Mac; the results are in [the custom-rendering guide](custom-rendering.md#cost-of-stages). Empty stages were within run-to-run variation; a full-screen tile kernel added about 0.35 to 0.6 ms per frame on the iPhone. The host's per-buffer bookkeeping was not part of it.
- **Not run:** timing of the iOS host's per-command-buffer bookkeeping; thermally monitored or repeated benchmark runs beyond the two above; tile shaders on other Apple GPU families; lock/unlock and rotation with the tile stage.

### The `experimental-metal` feature (branch `feat/experimental-metal-feature`, not released)

The MSL fragment stage and native Metal APIs moved behind a Cargo feature (off by default in `engine-render` and `engine-ios`, on by default in `engine-ffi`). Checked with the feature on and off:

- **Feature on (workspace, as `engine-ffi`'s default enables it):** `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings` (and the examples with `gltf`), rustdoc with `-D warnings`, and `W3D_REQUIRE_GPU=1 cargo test --workspace --locked`: 479 tests, 0 failures, on Rust 1.98.1 and on 1.87.0.
- **Feature off (per crate):** Clippy with `-D warnings` and rustdoc with `-D warnings` for `engine-render`, `engine-ios` and `engine-ffi --no-default-features` passed. `W3D_REQUIRE_GPU=1 cargo test` passed for `engine-render` (117 tests; `gpu_programmable` is not built), `engine-ios` (183; `metal_native` and `metal_tile` are not built, and the host lifecycle test runs its frame-stage step with stages recorded through wgpu instead of native Metal: 19 command buffers per frame against 16 with native stages) and `engine-ffi --no-default-features` (10; the Metal end-to-end test checks that `w3d_engine_set_native_hooks` and `w3d_shader_create_with_msl_fragment` return `W3D_STATUS_UNSUPPORTED` and the encoder accessors null). On 1.87.0 the `engine-ios` and `engine-ffi` runs gave the same counts, and `cargo +1.87.0 check --all-targets` passed for all three crates with the feature off.
- **Other targets:** `cargo check` for `x86_64-unknown-linux-gnu` (the four library crates, and `engine-ffi --no-default-features`), `wasm32-unknown-unknown` (`engine-core`), and `cargo +1.87.0 check -p engine-ffi --target aarch64-apple-ios` with and without default features passed. `cargo deny check` passed. `Cargo.lock` is unchanged.
- **C ABI and Swift:** the header is unchanged. The release XCFramework, built with default features, exports 62 `_w3d_` symbols in each of its three slices, with no local home-path strings. `swift test` and `xcodebuild test` on the iPhone 18 Pro simulator (iOS 27.2) passed 20 tests, 0 failures each.
- **Not run:** the demo and the physical device (the XCFramework is built with the same features as before); GitHub Actions.

### Review fixes (branch `fix/review-ab998e6`, not released)

Fixes from a technical review: integer and alignment traps in the Swift wrapper, glTF range validation, bounds and framing, removed shaders, scene identity, bounded error and instance growth, odd-size mipmaps, one-time pass cookies and thread checks in the C ABI, painter teardown, deferred writes with released CPU copies, `UploadSink::flush`, drawable retries, re-entrant Swift callbacks, and documentation of what a close guarantees.

- **Tests:** each fix has a regression test; all but three were seen to fail before their fix and pass after (the cookie tests are new code, the UIKit re-entrancy tests could not run before, and the drawable test with a closed gate passes either way). One re-entrancy test (`testRequestFrameInsideStateChangeKeepsTicking`) drives the state through the app phase and still passes with its guard removed, so it does not protect that guard.
- **Checks:** `cargo fmt --check`; clippy and rustdoc with `-D warnings` (workspace and feature-off builds); `W3D_REQUIRE_GPU=1 cargo test --workspace --locked`: 508 tests, 0 failures, on Rust 1.98.1 and on 1.87.0; `engine-render` off 128, `engine-ios` off 188, `engine-ffi --no-default-features` 11, each 0 failures (the last two also on 1.87.0). Linux, wasm and `aarch64-apple-ios` (1.87.0) checks and `cargo deny check` passed. `Cargo.lock` is unchanged; the C header changed in comments only (62 functions).
- **C ABI and Swift:** the release XCFramework exports 62 `_w3d_` symbols in each of its three slices, with no local home-path strings. `swift test` passed; `xcodebuild test` on the iPhone 18 Pro simulator passed 26 tests, 0 failures. The demo passed its simulator self-test (safety counters 0).
- **Physical iPhone** (iPhone 18 Pro, iOS 27.2.1): the self-test passed (14 steps, 10.5 s, `errorsQueued` 0; `commitsOutsideSections`, `unseen`, `missingReason`, `buffersErrored`, `commitsAfterClose`, `createdAfterClose`, `handlerFailures` and `handlersAfterLetGo` all 0). A continuous run of about 81 s presented a median of 120 frames per second, with two background/foreground cycles (another app in front for 10 s each): both closed and reopened the surface, one frame was dropped, and every safety counter stayed 0.
- **Not run:** a drawable that stays unavailable on the device (the retry path, H5, is tested only on macOS); a system memory warning; lock/unlock and rotation; GitHub Actions.

#### Follow-up: sRGB drawable, drawable status and large-upload device checks

Three changes on the same branch:
- The iOS host renders into the sRGB variant of the surface's default format (`Bgra8UnormSrgb`).
- `W3DHostStatus::drawable_unavailable` reports a missing drawable that is being retried slowly.
- The demo has launch arguments for large uploads (`--stress-textures N`, `--stress-reupload`, `--release-cpu-copies`).

- **Tests:**
  - Render tests check the new flag when the missing drawable is reported, when a drawable is acquired, after a new size and after a new epoch. A new epoch also restarts the drawable count. Removing either point where the flag is published fails them.
  - A unit test checks the sRGB format choice.
- **Checks:**
  - `cargo fmt --check`;
  - clippy and rustdoc with `-D warnings` (workspace and feature-off builds);
  - `W3D_REQUIRE_GPU=1 cargo test --workspace --locked`: 510 tests, 0 failures, on Rust 1.98.1 and on 1.87.0;
  - feature-off builds: `engine-render` 128 tests, `engine-ios` 190, `engine-ffi --no-default-features` 11, each 0 failures (the last two also on 1.87.0);
  - Linux, wasm and `aarch64-apple-ios` (1.87.0) checks and `cargo deny check` passed.

  `Cargo.lock` is unchanged; the C header gains one field in a reserved byte (62 functions).
- **C ABI and Swift:** the release XCFramework exports 62 `_w3d_` symbols in each of its three slices, with no local home-path strings. `swift test` passed 24 tests and `xcodebuild test` on the iPhone 18 Pro simulator 26, with 0 failures each. The demo passed its simulator self-test (safety counters 0). On the simulator, 6 large textures plus a re-upload every second ran at about 63 frames per second with 0 errors.
- **Physical iPhone** (iPhone 18 Pro, iOS 27.2.1):
  - **Self-test:** passed (14 steps, 10.6 s, `errorsQueued` 0, every safety counter 0, `drawableUnavailable` false).
  - **Continuous run:** about 65 s, median 120 frames per second, one background/foreground cycle, one frame dropped, every counter 0.
  - **Large re-uploads while backgrounding (C1):** a 64 MiB texture was replaced every second for 75 s while the app was sent to the background five times. Every safety counter stayed 0, including `lastScheduledAfterBackground`, `lastFinishedAfterBackground` and `buffersErrored`, with no render error. Whether a close landed inside an upload's frame section was not measured.
  - **Released CPU copies, backgrounded during startup (H12):** 6 textures of 64 MiB (384 MiB) with released CPU copies. In three runs the app was sent to the background 1, 2 and 3 s after launch. In two runs more than 256 MiB of writes were deferred: the host reported the documented warning and kept them. After returning, no resource was reported unavailable, frames continued at 120 per second and every safety counter stayed 0.
- **Not run:**
  - a look at blended colours on the device with the sRGB drawable;
  - a drawable that stays unavailable on the device (`drawable_unavailable` true);
  - lock/unlock with the power button;

### GPU timing (branch `feat/gpu-timing`, not released)

GPU time of the main pass from timestamp queries (`GpuConfig::timestamp_queries`, `EngineConfig::gpu_timing`, `RenderStats::gpu_main_pass_time`, `Renderer::write_main_pass_timestamps`), and a fourth benchmark scene.

- **Metal end timestamps:** a first version resolved the queries in the frame's own command buffer, right after the main pass. On the M5 Pro every resolved end timestamp then held the previous frame's value (the first frame's was 0), so the readings were negative or rejected. The engine now resolves a frame's queries only once that frame has completed (`Queue::on_submitted_work_done`), in a later frame's submit. The GPU test `gpu_timing.rs` checks that readings arrive, are positive and below one second, start again after device recovery, and that the renderer writes into the caller's queries only for the frame that asked.
- **Source rules:** buffer mapping and the completion callback stay in engine-render files allowed to use them (`timing.rs` joins `engine.rs`, `offscreen.rs`, `context.rs` and `upload.rs`). The renderer only adds timestamp writes to its render pass. The Apple host does not request `TIMESTAMP_QUERY`, and its source scans (which ban `map_async` and `on_submitted_work_done` everywhere) pass unchanged.
- **Checks:** `cargo fmt --check`; `cargo clippy --workspace --all-targets -- -D warnings` (and the examples with `gltf`); rustdoc with `-D warnings`; `W3D_REQUIRE_GPU=1 cargo test --workspace --locked`: 484 tests, 0 failures, on Rust 1.98.1 and on 1.87.0. The `experimental-metal` off checks of the previous entry were repeated: `engine-render` 122 tests, `engine-ios` 183, `engine-ffi --no-default-features` 10, each 0 failures (the `engine-ios` and `engine-ffi` runs also on 1.87.0), with clippy, rustdoc and 1.87.0 `check --all-targets`. `cargo check` for Linux, wasm (`engine-core`) and `aarch64-apple-ios` (1.87.0) passed; `cargo deny check` passed; `Cargo.lock` and the C header are unchanged.
- **C ABI and Swift:** the release XCFramework exports 62 `_w3d_` symbols in each of its three slices, with no local home-path strings. `swift test` and `xcodebuild test` on the iPhone 18 Pro simulator (iOS 27.2) passed 20 tests, 0 failures each. The demo, built for that simulator, passed its self-test (14 steps; `commitsOutsideSections`, `unseen`, `missingReason` and `buffersErrored` all 0).
- **Measurements:** the benchmark ran twice in full on the M5 Pro (macOS 27.3, release, 1920x1080, MSAA 4, 200 samples after 30 warm-up frames); the results are in [performance.md](performance.md#gpu-time-of-the-main-pass). Main-pass medians agreed within 0.01 ms between the runs.
- **Physical iPhone:** run later with the branches on top of it; see [Metallic-roughness PBR](#metallic-roughness-pbr-branch-featpbr-on-top-of-feathdr-tonemap-not-released).
- **Not run:** a headless benchmark run on the device; GPU timing on iOS (the Apple host does not request timestamp queries); GPU timing on Vulkan, DirectX 12 or other GPUs; the cost of timing itself, measured against runs without it; GitHub Actions.

### Frustum culling (branch `feat/frustum-culling`, on top of `feat/gpu-timing`, not released)

Nodes drawn with a built-in shader, not instanced and with a static mesh are culled against the camera's frustum (`RenderSettings::frustum_culling`, `Node::cull`, `RenderStats::nodes_culled`, `engine_core::Frustum`); blended nodes sort by the centre of their bounds.

- **Tests:** unit tests of `Frustum` (points, boxes, spheres; perspective, orthographic and an infinite far plane). The GPU test `gpu_culling.rs` renders a 625-node grid around and behind the camera with culling on and off: 430 nodes were culled, triangles fell from 7 500 to 2 340, and the two images were byte-identical. It also checks which nodes are culled at the edges of the view, that custom-shader, `cull`-off, instanced and dynamic-mesh nodes are drawn, and that two blended quads draw in the order of their bounds' centres. That last test was run once against the former origin-based sort and failed there, as intended. An existing test (`gpu_programmable.rs`) placed its control quad at the default camera's position, outside the view; it now stands in front of the camera.
- **Checks:** `cargo fmt --check`; clippy with `-D warnings` (workspace, examples with `gltf`); rustdoc with `-D warnings`; `W3D_REQUIRE_GPU=1 cargo test --workspace --locked`: 493 tests, 0 failures, on Rust 1.98.1 and on 1.87.0. The `experimental-metal` off checks were repeated: `engine-render` 126 tests, `engine-ios` 183, `engine-ffi --no-default-features` 10, each 0 failures (the last two also on 1.87.0), with clippy, rustdoc and 1.87.0 `check --all-targets`. `cargo check` for Linux, wasm (`engine-core`) and `aarch64-apple-ios` (1.87.0) passed. `cargo deny check` failed once to fetch the advisory database (a TLS error) and passed on the next run. `Cargo.lock` and the C header are unchanged.
- **C ABI and Swift:** the release XCFramework exports 62 `_w3d_` symbols in each of its three slices, with no local home-path strings. `swift test` and `xcodebuild test` on the iPhone 18 Pro simulator (iOS 27.2) passed 20 tests, 0 failures each. The demo, which now culls with the default settings, built for that simulator and passed its self-test (14 steps; `commitsOutsideSections`, `unseen`, `missingReason` and `buffersErrored` all 0).
- **Measurements:** two full benchmark runs on the M5 Pro; the field scene's results are in [performance.md](performance.md#frustum-culling).
- **Physical iPhone:** run later with the branches on top of it; see [Metallic-roughness PBR](#metallic-roughness-pbr-branch-featpbr-on-top-of-feathdr-tonemap-not-released). The iOS host culls with the default settings.
- **Not run:** culling of scenes with custom shaders, instances or dynamic meshes (by design not culled); GitHub Actions.

### HDR and tone mapping (branch `feat/hdr-tonemap`, on top of `feat/frustum-culling`, not released)

`RenderSettings::tone_mapping` renders the main pass into an `Rgba16Float` scene colour and maps it into the output with a built-in pass (`Clamp`, `Reinhard`, `Aces`, `Neutral`); `Scene::exposure` scales it. Off by default.

- **Tests:** unit tests validate the pass's WGSL (and check it for module-scope `var<private>`), the size of its parameter block, the operator numbering and the scene's exposure revision rules. The GPU test `gpu_tone_mapping.rs` checks that the clamp mapping reproduces direct rendering on `Rgba8UnormSrgb` and `Rgba8Unorm` outputs within 1 step; that every curve, at exposure 1.5, matches a CPU reference of the same curve within 2 steps on both outputs; that a colour of (4, 2, 1) clips to white without tone mapping and keeps its ordering with Reinhard; that hooks see the `Rgba16Float` scene colour with MSAA on, while hooks with their own intermediate format keep it; and that the pass is rebuilt after `recover_device`. The curve test was run once with a wrong ACES constant and failed, as intended.
- **Checks:** `cargo fmt --check`; clippy with `-D warnings` (workspace, examples with `gltf`); rustdoc with `-D warnings`; `W3D_REQUIRE_GPU=1 cargo test --workspace --locked`: 501 tests, 0 failures, on Rust 1.98.1 and on 1.87.0. With `experimental-metal` off: `engine-render` 134 tests, `engine-ios` 183, `engine-ffi --no-default-features` 10, each 0 failures (the last two also on 1.87.0), with clippy, rustdoc and 1.87.0 `check --all-targets`. `cargo check` for Linux, wasm (`engine-core`) and `aarch64-apple-ios` (1.87.0) passed; `cargo deny check` passed. `Cargo.lock` and the C header are unchanged.
- **C ABI and Swift:** the release XCFramework exports 62 `_w3d_` symbols in each of its three slices, with no local home-path strings. `swift test` and `xcodebuild test` on the iPhone 18 Pro simulator (iOS 27.2) passed 20 tests, 0 failures each. The demo (which does not tone map: the C ABI does not expose it yet) built for that simulator and passed its self-test (14 steps; `commitsOutsideSections`, `unseen`, `missingReason` and `buffersErrored` all 0).
- **Measurements:** two full benchmark runs on the M5 Pro; see [performance.md](performance.md#hdr-and-tone-mapping).
- **Physical iPhone:** run later with the branches on top of it; see [Metallic-roughness PBR](#metallic-roughness-pbr-branch-featpbr-on-top-of-feathdr-tonemap-not-released).
- **Not run:** tone mapping on iOS at all (not reachable through the C ABI or Swift); HDR or wide-gamut display output (the pass writes SDR outputs only); GitHub Actions.

### Metallic-roughness PBR (branch `feat/pbr`, on top of `feat/hdr-tonemap`, not released)

The built-in shader `ShaderHandle::PBR`, `PbrMaterial`, and glTF material mapping (factors, metallic-roughness, normal and occlusion textures, emission, tangents). `Material::from_desc` returns a PBR material.

- **Tests:** the GPU test `gpu_pbr.rs` checks dielectric and metal shading at roughness 0.05 to 1 against a CPU reference of the same model within 2 steps; that a fully rough dielectric matches the Lambert shader within 6 steps; that the metallic-roughness texture gives the same result as the equivalent factors; that a normal map tilts the normal as expected, under a light off both quad axes, with mesh tangents and with the derivative frame; that occlusion darkens only ambient light; that emission adds; and that PBR nodes are frustum culled. Three mutations (the specular scale, the derivative frame's orientation and the bitangent sign) each made a test fail; the derivative-frame bug was found this way and fixed. Unit tests check the WGSL and Rust layouts of `PbrParams`, the shared interface block, the material builder and the glTF mapping (linear decoding of data textures, an image used as colour and data, tangents read and computed).
- **Checks:** `cargo fmt --check`; clippy with `-D warnings` (workspace, examples with `gltf`); rustdoc with `-D warnings`; `W3D_REQUIRE_GPU=1 cargo test --workspace --locked`: 511 tests, 0 failures, on Rust 1.98.1 and on 1.87.0. With `experimental-metal` off: `engine-render` 143 tests, `engine-ios` 183, `engine-ffi --no-default-features` 10, each 0 failures. `cargo check` for Linux, wasm (`engine-core`) and `aarch64-apple-ios` (1.87.0) passed; `cargo deny check` passed. `Cargo.lock` and the C header are unchanged.
- **C ABI and Swift:** the release XCFramework exports 62 `_w3d_` symbols in each of its three slices, with no local home-path strings. `swift test` and `xcodebuild test` on the iPhone 18 Pro simulator passed 20 tests, 0 failures each. The demo built for that simulator and passed its self-test (14 steps; safety counters 0). The demo does not use PBR: the C ABI does not expose it yet.
- **Measurements:** the benchmark has a "1 000 static nodes, PBR" row. It was run twice, but both runs overlapped other builds on the same machine (the second slowed every row, the unchanged ones too), so no numbers are recorded; measure on a quiet machine.
- **Physical iPhone** (iPhone 18 Pro, iOS 27.2.1; the demo at this commit, so with GPU timing, frustum culling and HDR underneath): the self-test passed (14 steps, 10.5 s, `errorsQueued` 0; `commitsOutsideSections`, `unseen`, `missingReason`, `buffersErrored`, `commitsAfterClose` and `createdAfterClose` all 0). A continuous run of about 68 s presented about 120 frames per second, with one background/foreground cycle (another app brought to the front for 10 s): the surface closed on resign and reopened, one frame was dropped across the cycle, and every safety counter stayed 0. This shows the branches break nothing on the device; it does not exercise GPU timing, tone mapping or PBR there, which the iOS host does not use.
- **Not run:** PBR on iOS at all; a glTF sample model with real normal maps viewed by eye; GitHub Actions.

### Point and spot lights (branch `feat/multi-lights`, on top of `feat/pbr`, not released)

`engine_core::LocalLight` (point and spot, range window), `Scene::add_light` and friends, and up to 16 local lights per frame in the standard and PBR shaders, appended to `FrameGlobals`.

- **Tests:** the GPU test `gpu_lights.rs` compares every other pixel of a quad lit by two point lights (one ranged) and, separately, by one spot light against a CPU reference (`LocalLight::radiance_at` and Lambert) within 2 steps; checks that the PBR shader shades a point light at distance 2 with intensity 4 like a directional light of intensity 1 at the point straight under it; that with 21 lights in front of the quad and 3 ranged lights behind the camera, 16 are used, 5 are counted as dropped, and the frame matches a reference of the 16 nearest; and that a custom shader declaring the 288-byte frame block of earlier versions still validates and renders. Four mutations (the cone's square, the range window's exponent, the distance clamp and the selection order) each made a test fail. Unit tests cover the falloff, window and cone on the CPU, the record layout, the WGSL/Rust `FrameGlobals` layout, the scene's light revision rules and the light selection (nearest kept, ranged lights culled, non-finite lights ignored).
- **Checks:** `cargo fmt --check`; clippy with `-D warnings` (workspace, examples with `gltf`); rustdoc with `-D warnings`; `W3D_REQUIRE_GPU=1 cargo test --workspace --locked`: 521 tests, 0 failures, on Rust 1.98.1 and on 1.87.0 (527 with `--all-features`). With `experimental-metal` off: `engine-render` 151 tests, `engine-ios` 183, `engine-ffi --no-default-features` 10, each 0 failures (the last two also on 1.87.0). `cargo check` for Linux, wasm (`engine-core`) and `aarch64-apple-ios` (1.87.0) passed; `cargo deny check` passed. `Cargo.lock` and the C header are unchanged.
- **C ABI and Swift:** the release XCFramework exports 62 `_w3d_` symbols in each of its three slices, with no local home-path strings. `swift test` and `xcodebuild test` on the iPhone 18 Pro simulator passed 20 tests, 0 failures each. The demo built for that simulator and passed its self-test (safety counters 0); it adds no local lights.
- **Measurements:** the benchmark has a "1 000 static nodes, PBR, 16 point lights" row. The run overlapped other builds on the same machine (medians far above their minimums), so no numbers are recorded; measure on a quiet machine.
- **Physical iPhone** (iPhone 18 Pro, iOS 27.2.1): the demo at this commit passed its self-test (14 steps, 10.5 s, `errorsQueued` 0; `commitsOutsideSections`, `unseen`, `missingReason`, `buffersErrored`, `commitsAfterClose` and `createdAfterClose` all 0), so the larger frame block works on the device's Metal driver.
- **Not run:** local lights on iOS at all (the C ABI does not expose them yet); a continuous or background/foreground run of this commit on the device; scenes with many more lights than 16 (there is no clustering); GitHub Actions.

### Directional shadows (branch `feat/shadows`, on top of `feat/multi-lights`, not released)

A single shadow map for the directional light (`RenderSettings::shadow_map_size`, `ShadowSettings`, `Node::cast_shadows`), rendered depth-only before the main pass and filtered 3×3 in the standard and PBR shaders and in the prelude's `directional_shadow`, bound at `@group(3)`.

- **Tests:** the GPU test `gpu_shadows.rs` renders a ground plane under a cube with the light at 45° and checks, for every pixel the camera sees away from the edges, that the ground is shadowed (ambient only, within 2 steps) exactly where a ray towards the light meets the cube and lit (ambient + N·L) elsewhere; that a plane without occluders keeps its unshadowed value within 1 step at 45° and at a grazing 80° (no acne); that shadows are off by default; that a cube outside the camera's view, culled from the main pass, still casts; that `cast_shadows = false` and blended materials leave no shadow; that a 256 map gives a monotonic penumbra with intermediate values; that a custom prelude shader reads 0 in the shadow and 1 in the light; that PBR materials receive shadows; that an instanced node casts every instance after another caster's records; and that shadows survive device recovery and changes of the map size, including off. Three mutations (zero biases, no shadow term in the standard shader, shadow instances always starting at 0) each made tests fail. Unit tests cover the fit (the view up to the distance is inside the map, casters towards the light are inside, far points are not) and the texel snapping.
- **Checks:** `cargo fmt --check`; clippy with `-D warnings` (workspace, examples with `gltf`, feature-off builds); rustdoc with `-D warnings`; `W3D_REQUIRE_GPU=1 cargo test --workspace --locked`: 532 tests, 0 failures, on Rust 1.98.1 and on 1.87.0. With `experimental-metal` off: `engine-render` 162 tests, `engine-ios` 183, `engine-ffi --no-default-features` 10, each 0 failures. `cargo check` for Linux, wasm (`engine-core`) and `aarch64-apple-ios` (1.87.0) passed; `cargo deny check` passed. `Cargo.lock` and the C header are unchanged. The instanced-caster test was added after this run; with it the workspace has 533 tests, 0 failures (Rust 1.98.1), and clippy is clean.
- **C ABI and Swift:** the release XCFramework exports 62 `_w3d_` symbols in each of its three slices, with no local home-path strings. `swift test` and `xcodebuild test` on the iPhone 18 Pro simulator passed 20 tests, 0 failures each. The demo built for that simulator and passed its self-test (safety counters 0).
- **Measurements:** the benchmark has a "1 000 static nodes, PBR, 2048 shadow map" row. The machine was not idle during the run, so no numbers are recorded; measure on a quiet machine.
- **Physical iPhone** (iPhone 18 Pro, iOS 27.2.1): the demo at this commit passed its self-test (14 steps, 10.8 s, `errorsQueued` 0; `commitsOutsideSections`, `unseen`, `missingReason`, `buffersErrored`, `commitsAfterClose`, `createdAfterClose`, `handlerFailures` and `handlersAfterLetGo` all 0). A continuous run of about 53 s presented a median of 120 frames per second, with one background/foreground cycle that closed and reopened the surface; one frame was dropped and every safety counter stayed 0. The demo keeps shadows off (the C ABI does not expose them yet), so this covers the `@group(3)` placeholder bound in every Metal pipeline and the larger frame block on the device's Metal driver, not the shadow pass, which is covered on macOS Metal (Apple M5 Pro).
- **Not run:** shadows on iOS (not exposed through the C ABI); cascades (not implemented); large scenes with many casters; GitHub Actions.

### Cascaded shadow maps (branch `feat/shadow-cascades`, on top of `feat/shadows`, not released)

The shadow map becomes a 2D array with one layer per cascade (`ShadowSettings::cascades`, 1 to 4, default 3; `split_lambda`; `cascade_blend`). Each layer is fitted around its slice of the view, padded by two texels and snapped to whole texels. The prelude picks the cascade by view depth and blends into the next near its end.

- **Tests:** two new GPU tests in `gpu_shadows.rs` use a perspective camera:
  - A 0.25-wide bar 5 units from the camera, with shadows out to 200 units: with four cascades its shadow is fully dark, and with one 512 map it is washed out (more than 20 steps lighter).
  - A strip shadow running from near the camera out past a 50-unit distance: it stays shadowed (within 3 steps) at every depth up to 48 units, across all cascade boundaries, and is lit beyond 52 units; the ground beside it stays lit at every depth.

  The ten earlier tests now run with the default three cascades and pass.

  Unit tests cover:
  - the split depths (even, geometric, mixed, orthographic from 0);
  - each cascade holding its whole slice and the casters towards the light;
  - the blend band before each cascade lying inside it, on a thin orthographic view where only fitting from the band's start achieves that;
  - per-cascade snapping;
  - the unused cascades;
  - the settings validation.

  Four mutations each made tests fail:
  - the shader always using the last cascade;
  - no blend-band extension;
  - every layer drawn with the first cascade's matrix;
  - the earlier instance-offset mutation, which still fails.
- **Checks:** `cargo fmt --check`; clippy with `-D warnings` (workspace, examples with `gltf`, feature-off builds); rustdoc with `-D warnings`; `W3D_REQUIRE_GPU=1 cargo test --workspace --locked`: 538 tests, 0 failures, on Rust 1.98.1 and on 1.87.0. With `experimental-metal` off: `engine-render` 168 tests, `engine-ios` 183, `engine-ffi --no-default-features` 10, each 0 failures (the last two also on 1.87.0). `cargo check` for Linux, wasm (`engine-core`) and `aarch64-apple-ios` (1.87.0) passed; `cargo deny check` passed. `Cargo.lock` and the C header are unchanged.
- **C ABI and Swift:** the release XCFramework exports 62 `_w3d_` symbols in each of its three slices, with no local home-path strings. `swift test` and `xcodebuild test` on the iPhone 18 Pro simulator passed 20 tests, 0 failures each. The demo built for that simulator and passed its self-test (safety counters 0).
- **Measurements:** the benchmark row is now "1 000 static nodes, PBR, 2048 shadow map, 3 cascades". The machine was not idle during the run, so no numbers are recorded.
- **Physical iPhone** (iPhone 18 Pro, iOS 27.2.1):
  - The self-test passed: 14 steps, 10.7 s, `errorsQueued` 0, and every safety counter 0.
  - A continuous run of about 53 s presented a median of 120 frames per second, with one background/foreground cycle. Both closed and reopened the surface; one frame was dropped, and every counter stayed 0.
  - As before, shadows are off in the demo. This run covers the array-texture placeholder at `@group(3)` and the 1 392-byte frame block on the device, not the cascades themselves.
- **Not run:** shadows on iOS (not exposed through the C ABI); very large scenes with many casters per cascade; GitHub Actions.

### Image-based lighting and skybox (branch `feat/skybox-ibl`, on top of `feat/shadow-cascades`, not released)

`Scene::set_environment` takes an equirectangular texture or a sky gradient. When it changes, the next frame bakes it into an `Rgba16Float` environment cube (the skybox), a GGX-prefiltered specular cube and nine spherical-harmonic coefficients. A split-sum BRDF table completes the specular term. The standard shader adds the diffuse light; the PBR shader adds diffuse and specular.

- **Tests:**
  - `engine-core` unit tests cover:
    - the half-float conversion, with a round trip of all 65 536 values;
    - float images and their linear reads;
    - the equirectangular mapping;
    - the gradient;
    - spherical harmonics of uniform light, and of a hemisphere against the analytic result;
    - the split-sum BRDF against a brute-force hemisphere integral.

    A render unit test covers float mipmaps averaged in linear space, and a scene test covers environment validation.
  - 15 GPU tests in `gpu_environment.rs`:
    - Lambert and PBR surfaces under a uniform environment match the CPU references: four PBR cases, dielectric and metal, within 3 steps.
    - The skybox matches `SkyGradient::radiance` with 4× MSAA and an intensity of 0.5.
    - An HDR equirectangular image (values of 4, intensity 0.25) appears along all six axes as `equirect_direction` documents.
    - Surfaces facing up and down get the CPU spherical-harmonic irradiance.
    - A tilted mirror reflects the sky 45° above the horizon.
    - Reflections grow redder (blurrier) with roughness.
    - Opaque and blended draws cover the sky, with and without a depth buffer.
    - With `skybox` off, the clear colour stays.
    - Custom shaders read the environment.
    - Baking happens only on changes to the source, its pixels or `cube_size`.
    - Device recovery gives identical pixels.
    - Removing the source texture removes the light.
    - `Renderer::encode` bakes into its single command buffer and bakes again after `Renderer::frame_dropped`.

  Twelve mutations each made tests fail:
  - spherical-harmonic x and y swapped;
  - no specular radiance;
  - the +X and −X cube faces swapped;
  - prefiltering ignoring roughness;
  - the BRDF table ignored;
  - texture revisions not checked;
  - the sky ignoring intensity;
  - no sky;
  - the sky drawn after the scene;
  - the standard shader ignoring the environment;
  - `frame_dropped` doing nothing;
  - the bake in a separate command buffer.

  The last two were real defects found while writing these tests, and are fixed.
- **Checks:**
  - `cargo fmt --check`;
  - clippy with `-D warnings` (workspace, examples with `gltf`, feature-off builds);
  - rustdoc with `-D warnings`;
  - `W3D_REQUIRE_GPU=1 cargo test --workspace --locked`: 564 tests, 0 failures, on Rust 1.98.1 and on 1.87.0;
  - with `experimental-metal` off: `engine-render` 185 tests, `engine-ios` 183, `engine-ffi --no-default-features` 10, each 0 failures (the last two also on 1.87.0);
  - `cargo check` for Linux, wasm (`engine-core`) and `aarch64-apple-ios` (1.87.0) passed;
  - `cargo deny check` passed.

  `Cargo.lock` and the C header are unchanged.
- **C ABI and Swift:** the release XCFramework exports 62 `_w3d_` symbols in each of its three slices, with no local home-path strings. `swift test` and `xcodebuild test` on the iPhone 18 Pro simulator passed 20 tests, 0 failures each. The demo built for that simulator and passed its self-test (safety counters 0).
- **Measurements:** a new benchmark row is "1 000 static nodes, PBR, image-based lighting and skybox". It was run only as a short smoke test on a loaded machine, so no numbers are recorded.
- **Physical iPhone** (iPhone 18 Pro, iOS 27.2.1):
  - The self-test passed: 14 steps, 10.7 s, `errorsQueued` 0, and every safety counter 0.
  - A continuous run of about 65 s presented a median of 120 frames per second, with one background/foreground cycle. One frame was dropped, and every counter stayed 0.
  - The environment is not exposed through the C ABI, so the demo has none. This run covers the placeholder cube, table and sampler at `@group(3)` and the 1 552-byte frame block on the device, not the bake or the skybox.
- **Not run:** image-based lighting on iOS (not exposed through the C ABI); equirectangular images larger than 128 × 64 in tests; GitHub Actions.

### Bloom (branch `feat/bloom`, on top of `feat/skybox-ibl`, not released)

`Scene::set_bloom` adds a glow before tone mapping. The part of the HDR scene colour above a threshold is filtered into a chain of half-resolution levels: a 13-tap downsample, Karis-weighted on the first level, then a summing tent upsample. The tone-mapping pass adds `intensity` × the result divided by the level count.

- **Tests:** 9 GPU tests in `gpu_bloom.rs`, plus unit tests of the shader and the level count:
  - Bloom is off by default, is ignored without tone mapping and turns on when tone mapping does.
  - On a uniform field, the output gains exactly intensity × the excess, within 2 steps at the centre and at both corners. Four cases: hard threshold, hue kept, exposure applied first, the soft knee.
  - The glow around a bright spot is symmetric left, right and down (within 2 steps) and fades with distance. Without bloom those pixels are black, and turning bloom on after frames without it brings the glow in.
  - A larger radius makes the glow dimmer next to the spot and brighter far from it.
  - Nothing below the threshold glows.
  - The same light in one pixel glows less than spread over 4 × 4 (the Karis weights); without them both measured about the same (192 and 185).
  - The chain follows the target size (4, 4, 7 and 1 levels), works with 4× MSAA and gives identical pixels after device recovery.
  - Invalid settings are refused.

  Ten mutations each made tests fail:
  - no threshold;
  - no exposure in the first level;
  - no Karis weights;
  - no division by the level count;
  - an upsample that replaces instead of adding;
  - the radius ignored;
  - a linear knee;
  - the downsample taps collapsed;
  - the tone-mapping bind group not keyed on the chain;
  - no upsample.
- **Checks:**
  - `cargo fmt --check`;
  - clippy with `-D warnings` (workspace, examples with `gltf`, feature-off builds);
  - rustdoc with `-D warnings`;
  - `W3D_REQUIRE_GPU=1 cargo test --workspace --locked`: 575 tests, 0 failures, on Rust 1.98.1 and on 1.87.0;
  - with `experimental-metal` off: `engine-render` 196 tests, `engine-ios` 183, `engine-ffi --no-default-features` 10, each 0 failures (the last two also on 1.87.0);
  - `cargo check` for Linux, wasm (`engine-core`) and `aarch64-apple-ios` (1.87.0) passed;
  - `cargo deny check` passed.

  `Cargo.lock` and the C header are unchanged.
- **C ABI and Swift:** the release XCFramework exports 62 `_w3d_` symbols in each of its three slices, with no local home-path strings. `swift test` and `xcodebuild test` on the iPhone 18 Pro simulator passed 20 tests, 0 failures each. The demo built for that simulator and passed its self-test (safety counters 0).
- **Measurements:** a new benchmark row is "1 000 static nodes, HDR + ACES + bloom". It was run only as a short smoke test on a loaded machine, so no numbers are recorded.
- **Physical iPhone** (iPhone 18 Pro, iOS 27.2.1):
  - The self-test passed: 14 steps, 10.5 s, `errorsQueued` 0, and every safety counter 0.
  - A continuous run of about 64 s presented a median of 120 frames per second, with one background/foreground cycle. One frame was dropped, and every counter stayed 0.
  - The demo does not tone-map, and bloom is not exposed through the C ABI, so this run does not exercise bloom on the device.
- **Not run:** bloom on iOS; GitHub Actions.

### Point and spot light shadows (branch `feat/local-shadows`, on top of `feat/bloom`, not released)

Local lights with `LocalLight::shadows` cast when `RenderSettings::local_shadow_map_size` is not 0. Their layers come from one `Depth32Float` array of at most 16 layers: one per spot light up to 60°, and six cube faces per point light or wider spot. The standard and PBR shaders apply a 3×3 percentage-closer filter per light.

- **Tests:** 12 GPU tests in `gpu_local_shadows.rs` and 5 unit tests of the layer planner:
  - Four cubes around a point light shadow the ground behind them on every side (the ±X and ±Z faces), as a ray towards the light says. Beside and in front of them the ground keeps its analytic unshadowed colour, within 2 steps.
  - A cube above a point light and one below it (the +Y and −Y faces, read through the prelude's lookup in a custom shader) shadow exactly the expected square.
  - Ground without occluders, under a low point light, an offset point light and a tilted spot light, matches the same frame without shadows within 1 step on every pixel, including the seams between cube faces (no acne).
  - A spot light's occluder shadows inside the cone, with one layer.
  - A light and its occluder both outside the camera's view still shadow the visible ground.
  - Shadows need both the renderer setting and the light's flag, and both are off by default.
  - The layer budget keeps the nearest lights (6 + 1 + 6 = 13 layers, the next point light left out). The planner fills exactly 16 layers and skips lights that do not fit for later ones that do. Every direction lands inside its cube face with two texels to spare for the filter.
  - The scene's depth bias moves the lookup (100 texels detach a contact shadow), and without biases the open ground shadows itself.
  - PBR materials receive the shadows.
  - Directional and local shadows work in the same frame, with different casters in each map.
  - Device recovery gives identical pixels. Map size changes (256, 0, 1024, 64) take effect while the occluder moves, so a stale map would show.

  Fifteen mutations each made tests fail:
  - the lookup always lit;
  - the ±X faces swapped;
  - the ±Y and ±Z faces swapped;
  - no normal bias;
  - no depth bias;
  - a wider filter step;
  - the standard shader without shadows;
  - the PBR shader without shadows;
  - no field-of-view padding;
  - the budget off by one;
  - the budget stopping at the first light that does not fit;
  - wide spot lights with one layer;
  - the local casters' instances read from the directional casters' offset;
  - the `@group(3)` cache not keyed on the local map;
  - a short far plane.
- **Checks:**
  - `cargo fmt --check`;
  - clippy with `-D warnings` (workspace, examples with `gltf`, feature-off builds);
  - rustdoc with `-D warnings`;
  - `W3D_REQUIRE_GPU=1 cargo test --workspace --locked`: 592 tests, 0 failures, on Rust 1.98.1 and on 1.87.0;
  - with `experimental-metal` off: `engine-render` 213 tests, `engine-ios` 183, `engine-ffi --no-default-features` 10, each 0 failures (the last two also on 1.87.0);
  - `cargo check` for Linux, wasm (`engine-core`) and `aarch64-apple-ios` (1.87.0) passed;
  - `cargo deny check` passed.

  `Cargo.lock` and the C header are unchanged.
- **C ABI and Swift:** the release XCFramework exports 62 `_w3d_` symbols in each of its three slices, with no local home-path strings. `swift test` and `xcodebuild test` on the iPhone 18 Pro simulator passed 20 tests, 0 failures each. The demo built for that simulator and passed its self-test (safety counters 0).
- **Measurements:** a new benchmark row is "1 000 static nodes, PBR, 6 shadowed local lights (16 layers of 1024)". It ran in the verification run on a machine shared with other work, so no numbers are recorded.
- **Physical iPhone** (iPhone 18 Pro, iOS 27.2.1):
  - The self-test passed: 14 steps, 10.9 s, `errorsQueued` 0, and every safety counter 0.
  - A continuous run of about 63 s presented a median of 120 frames per second, with one background/foreground cycle. One frame was dropped, and every counter stayed 0.
  - Local lights are not exposed through the C ABI. This run covers the placeholder at `@group(3)` binding 5 and the 2 848-byte frame block on the device, not local shadows themselves.
- **Not run:** local light shadows on iOS (not exposed through the C ABI); GitHub Actions.

### Depth prepass and ambient occlusion (branch `feat/depth-prepass-ssao`, on top of `feat/local-shadows`, not released)

`RenderSettings::depth_prepass` draws the depth of eligible opaque nodes before the main pass, which loads it. `Scene::set_ambient_occlusion` turns the prepass on, estimates screen-space occlusion from its depth (16 samples, then a depth-aware 4×4 blur) and lets the standard and PBR shaders darken ambient and environment light with it.

- **Tests:** 4 GPU tests in `gpu_depth_prepass.rs`, 13 in `gpu_ambient_occlusion.rs`, a timing test in `gpu_timing.rs` and unit tests of the setting, the shaders and the frame block:
  - With 1 and 4 samples, a scene of overlapping lit, PBR and unlit nodes renders to identical pixels with and without the prepass. The scene also holds a blended material with depth writes requested, a cut-out, a non-writing, a `<`-compared and a custom-shader material, none of which may take part. Exactly the 4 eligible draws are in the prepass.
  - The prepass needs the setting and a depth buffer. Materials leave it when they gain a cutoff or blending and return without them. Toggling it and device recovery keep the pixels identical.
  - GPU timing still measures with the prepass.
  - Ambient occlusion darkens the floor at a cube's base by at least 8%, while open floor and the cube's top keep their pixels. This holds with 1 and 4 samples, perspective and orthographic cameras, and the standard and PBR shaders.
  - A flat floor (also seen far away at a grazing angle) and the cube's convex top edges are unchanged.
  - Direct light is not occluded. Intensity 0 and no depth buffer run no passes.
  - Occlusion runs the prepass without the setting.
  - A surface in front of a crease, whether left out of the prepass or in it, is not darkened by the crease, at its edges either.
  - A large bias removes the occlusion of a shallow valley that bias 0 shows.
  - Custom shaders read the result through `screen_ambient_occlusion`.
  - Size changes and device recovery work.

  Mutations that made tests fail:
  - prepass eligibility without the blending, cutoff, depth-compare, depth-write or built-in-shader condition;
  - no depth-buffer check;
  - batches losing their prepass pipeline;
  - the standard or PBR shader without occlusion;
  - occlusion applied to direct light;
  - no depth match in the shader;
  - no radius limit;
  - no bias;
  - a reversed normal;
  - the orthographic flag lost;
  - a blur that ignores depth;
  - a stale depth bind group;
  - the `@group(3)` cache not keyed on the occlusion map;
  - the frame flag never set.

  Survivors with no visible effect in these scenes:
  - the main pass clearing depth instead of loading it (it redraws every surface, so only GPU time shows it);
  - skipping pixels without a surface;
  - ignoring samples outside the image;
  - always taking the forward neighbour for the normal (it matters only at silhouettes, which these scenes do not stress).
- **Checks:**
  - `cargo fmt --check`;
  - clippy with `-D warnings` (workspace, examples with `gltf`, feature-off builds);
  - rustdoc with `-D warnings`;
  - `W3D_REQUIRE_GPU=1 cargo test --workspace --locked`: 612 tests, 0 failures, on Rust 1.98.1 and on 1.87.0;
  - with `experimental-metal` off: `engine-render` 233 tests, `engine-ios` 183, `engine-ffi --no-default-features` 10, each 0 failures (the last two also on 1.87.0);
  - `cargo check` for Linux, wasm (`engine-core`) and `aarch64-apple-ios` (1.87.0) passed;
  - `cargo deny check` passed.

  `Cargo.lock` and the C header are unchanged.
- **C ABI and Swift:** the release XCFramework exports 62 `_w3d_` symbols in each of its three slices, with no local home-path strings. `swift test` and `xcodebuild test` on the iPhone 18 Pro simulator passed 20 tests, 0 failures each. The demo built for that simulator and passed its self-test.
- **Measurements:** two new benchmark rows are "1 000 static nodes, PBR, 16 point lights, depth prepass" and "1 000 static nodes, PBR, ambient occlusion". They ran in the verification run on a machine shared with other work, so no numbers are recorded.
- **Physical iPhone** (iPhone 18 Pro, iOS 27.2.1):
  - The self-test passed: 14 steps, 10.6 s, `errorsQueued` 0, and every safety counter 0.
  - A continuous run of about 65 s presented a median of 120 frames per second, with one background/foreground cycle. One frame was dropped, and every counter stayed 0.
  - Neither feature is exposed through the C ABI. This run covers the built-in shaders with `@invariant` positions and the placeholder at `@group(3)` binding 6 on the device, not the prepass or the occlusion themselves.
- **Not run:**
  - the depth prepass and ambient occlusion on iOS (not exposed through the C ABI);
  - a look at the occlusion at a phone's resolution;
  - GitHub Actions.

### Levels of detail (branch `feat/lod`, on top of `feat/depth-prepass-ssao`, not released)

`Node::lod` gives a node coarser meshes from camera distances on, and an optional cull distance. Each frame the renderer picks every such node's level from its distance to the centre of its bounds, divided by `Scene::lod_bias`, with a hysteresis band on the way back. The main pass, frustum culling and both shadow passes use that level.

- **Tests:** 9 GPU tests in `gpu_lod.rs` and 3 unit tests of the selection rule. Spheres with different triangle counts show which level was drawn.
  - A camera moving out and back in passes through every level and the cull distance, and keeps a level inside the hysteresis band.
  - The bias divides the distance both ways.
  - The distance is measured to the bounds' centre, not the node's origin.
  - Nodes without levels always draw their own mesh.
  - Instances switch together.
  - A new node in a reused slot, and levels removed and given back, start without the previous level.
  - A removed level mesh skips the node while the other levels still draw.
  - Frustum culling uses the level's bounds.
  - A cube's directional shadow shrinks with its smaller level and disappears with the cull distance.

  Mutations that made tests fail:
  - shadow casters using the node's own mesh and ignoring the cull distance;
  - frustum culling with the own mesh's bounds;
  - no hysteresis;
  - the previous level kept across a slot's reuse;
  - no bias;
  - the distance measured to the origin;
  - no `nodes_lod_reduced` count;
  - no selection;
  - a stale level kept for a node whose levels were removed.

  No mutation survived.
- **Checks:**
  - `cargo fmt --check`;
  - clippy with `-D warnings` (workspace, examples with `gltf`, feature-off builds);
  - rustdoc with `-D warnings`;
  - `W3D_REQUIRE_GPU=1 cargo test --workspace --locked`: 624 tests, 0 failures, on Rust 1.98.1 and on 1.87.0;
  - with `experimental-metal` off: `engine-render` 245 tests, `engine-ios` 183, `engine-ffi --no-default-features` 10, each 0 failures (the last two also on 1.87.0);
  - `cargo check` for Linux, wasm (`engine-core`) and `aarch64-apple-ios` (1.87.0) passed;
  - `cargo deny check` passed.

  `Cargo.lock` and the C header are unchanged.
- **C ABI and Swift:** the release XCFramework exports 62 `_w3d_` symbols in each of its three slices, with no local home-path strings. `swift test` and `xcodebuild test` on the iPhone 18 Pro simulator passed 20 tests, 0 failures each. The demo built for that simulator and passed its self-test.
- **Measurements:** two new benchmark rows are "1 000 static spheres of 9 024 triangles, PBR" and the same "with 3 levels of detail". They ran in the verification run on a machine shared with other work, so no numbers are recorded. (The run showed the labels' triangle count was wrong; it was corrected afterwards.)
- **Physical iPhone** (iPhone 18 Pro, iOS 27.2.1):
  - The self-test passed: 14 steps, 10.9 s, `errorsQueued` 0, and every safety counter 0.
  - A continuous run of about 65 s presented a median of 120 frames per second, with one background/foreground cycle. One frame was dropped, and every counter stayed 0.
  - Levels of detail are not exposed through the C ABI. This run shows the renderer change does not disturb the iOS host; it does not exercise levels of detail.
- **Not run:**
  - levels of detail on iOS (not exposed through the C ABI);
  - GitHub Actions.

### GPU occlusion culling (branch `feat/hiz-gpu-driven`, on top of `feat/lod`, not released)

`RenderSettings::occlusion_culling` turns the depth prepass on and culls its eligible instances on the GPU in two phases:
- a compute pass compacts last frame's visible instances for indirect prepass draws;
- a depth pyramid is built from their depth;
- a second compute pass tests every instance against the view and the pyramid, feeding the main pass's indirect draws and adding newly visible instances to the depth first.

- **Tests:** 16 GPU tests in `gpu_occlusion_culling.rs` and a unit test of the shaders. Every frame of every test is compared pixel for pixel with the same frame rendered without culling, and the GPU counters are read back.
  - Behind a wall, 25 of 30 instances are culled, with 1 and 4 samples, in perspective and orthographic views. The first frame draws everything in its first phase; later frames draw only the 5 visible instances.
  - When the wall moves away, the 25 cubes are drawn in the same frame by the second phase; when it returns, they are culled from the next frame on.
  - Objects visible only through gaps are found:
    - a slit opened at a new place every other frame, about a pixel wide, at 67 × 45 with 1 and 4 samples;
    - a fence of slats with one-pixel gaps in front of 60 small cubes;
    - pixel-exact probes beside occluders, in the pixels where pyramid ranges rounded down would map to the wrong texel.
  - Objects crossing the camera's plane, including a long box whose corners in front of the camera are all far away, are drawn.
  - Instances of an instanced node are culled one by one.
  - Blended, opted-out, dynamic-mesh and custom-shader nodes are not tested.
  - Batches that are not culled keep their own instance records between culled ones, in both passes.
  - Ambient occlusion sees the depth of both prepass phases.
  - Adding and removing nodes restarts the history; resizes and device recovery work; the setting and a depth buffer are needed.

  Mutations that made tests fail:
  - the screen rectangle's y not flipped;
  - a looser depth test;
  - no guard for corners behind the camera;
  - a pyramid level too fine for a 2 × 2 read;
  - the pyramid from sample 0 only;
  - a wrong frustum plane;
  - no second-phase list;
  - the history never updated;
  - a batch layout change ignored;
  - the scene's instance buffer not re-bound after a culled batch, in the prepass and in the main pass;
  - the main pass reading the wrong part of the compacted buffer;
  - the second prepass phase clearing the depth;
  - culling nodes with `Node::cull` off;
  - culling nodes with dynamic meshes.

  Three mutations survived each on its own: dropping the pixel margin on either side of the screen rectangle, and rounding the pyramid's texel ranges down. Each is covered by the other: the margin absorbs a range rounded down, and the rounded-up ranges cover a rectangle without margin. Dropping the margins and rounding down together made the pixel-exact probe test fail.
- **Checks:**
  - `cargo fmt --check`;
  - clippy with `-D warnings` (workspace, examples with `gltf`, feature-off builds);
  - rustdoc with `-D warnings`;
  - `W3D_REQUIRE_GPU=1 cargo test --workspace --locked`: 641 tests, 0 failures, on Rust 1.98.1 and on 1.87.0;
  - with `experimental-metal` off: `engine-render` 262 tests, `engine-ios` 183, `engine-ffi --no-default-features` 10, each 0 failures (the last two also on 1.87.0);
  - `cargo check` for Linux, wasm (`engine-core`) and `aarch64-apple-ios` (1.87.0) passed;
  - `cargo deny check` passed.

  `Cargo.lock` and the C header are unchanged.
- **C ABI and Swift:** the release XCFramework exports 62 `_w3d_` symbols in each of its three slices, with no local home-path strings. `swift test` and `xcodebuild test` on the iPhone 18 Pro simulator passed 20 tests, 0 failures each. The demo built for that simulator and passed its self-test.
- **Measurements:** three new benchmark rows:
  - "1 000 static spheres of 9 024 triangles behind a wall, PBR";
  - the same with occlusion culling;
  - "1 000 static nodes, PBR, occlusion culling".

  They ran in the verification run on a machine shared with other work, so no numbers are recorded.
- **Physical iPhone** (iPhone 18 Pro, iOS 27.2.1):
  - The self-test passed: 14 steps, 10.4 s, `errorsQueued` 0, and every safety counter 0.
  - A continuous run of about 65 s presented a median of 120 frames per second, with one background/foreground cycle. One frame was dropped, and every counter stayed 0.
  - Occlusion culling is not exposed through the C ABI. This run shows the change (the instance buffer's storage usage) does not disturb the iOS host; it does not run the culling passes on the phone.
- **Not run:**
  - occlusion culling on iOS (not exposed through the C ABI), so the compute and indirect paths have run on the Mac's GPU only;
  - bindless materials and multi-draw indirect (not implemented);
  - GitHub Actions.

### Tiled lighting (branch `feat/metal-oit-tile-lights`, on top of `feat/hiz-gpu-driven`, not released)

`RenderSettings::tiled_lighting` shades with up to 256 local lights. After the depth prepass, a compute pass lists per 16 × 16 pixel tile the lights that reach the tile between its nearest and farthest prepass depth, and those that reach it at any depth; the built-in lit shaders loop over the list that fits the fragment.

- **Tests:** 5 GPU tests in `gpu_tiled_lighting.rs` and a unit test of the shaders.
  - With 11 lights (ranged and unbounded points, spots, two shadowed lights, Lambert and PBR surfaces, a blended pane lit by a light that reaches nothing else), every frame matches the forward loop pixel for pixel:
    - in perspective and orthographic views, with 1 and 4 samples;
    - after a resize to 67 × 45 in the same frame as a light moves, after device recovery, after lights are moved and removed.
  - 48 lights in three strips of 16 are all shaded: each strip matches the forward loop's frame with only its 16 lights, pixel for pixel, with 1 and 4 samples.
  - A custom shader reads the tiles through the prelude interface: the tile under a light on a wall lists it at both depths; tiles in front of a light that stops short of the wall, or behind one beyond the wall, list it only at any depth; other tiles list only the unbounded light. Tile depth ranges include samples that only the fourth sample of a pixel covers.
  - The setting is ignored without a depth buffer, and nothing is tiled when it is off.

  Mutations that made tests fail:
  - every fragment using the tile's bounded list;
  - one word of light bits only, or the wrong word;
  - a wrong near bound, or no far bound;
  - flipped tile planes;
  - the depth range from sample 0 only;
  - unbounded lights culled;
  - the light count capped at 16;
  - `@group(3)` not re-created for a new tile texture.

  Four survived and change no pixel:
  - every fragment using the whole-tile list (less culling only);
  - no rounding margin on the light spheres;
  - partial tiles not clamped to the target (their planes reach past its edge);
  - no guard on the shadow index of lights past the 16th (out-of-range uniform reads are clamped, and those lights have no shadows).
- **Checks:**
  - `cargo fmt --check`;
  - clippy with `-D warnings` (workspace, examples with `gltf`, feature-off builds);
  - rustdoc with `-D warnings`;
  - `W3D_REQUIRE_GPU=1 cargo test --workspace --locked`: 647 tests, 0 failures, on Rust 1.98.1 and on 1.87.0;
  - with `experimental-metal` off: `engine-render` 268 tests, `engine-ios` 183, `engine-ffi --no-default-features` 10, each 0 failures (the last two also on 1.87.0);
  - `cargo check` for Linux, wasm (`engine-core`) and `aarch64-apple-ios` (1.87.0) passed;
  - `cargo deny check` passed.

  `Cargo.lock` and the C header are unchanged.
- **C ABI and Swift:** the release XCFramework built. `swift test` and `xcodebuild test` on the iPhone 18 Pro simulator passed 20 tests, 0 failures each. The demo built for that simulator and passed its self-test.
- **Measurements:** two new benchmark rows: "1 000 static nodes, PBR, 16 point lights, tiled lighting" and "1 000 static nodes, PBR, 256 point lights, tiled lighting". They ran in the verification run on a machine shared with other work, so no numbers are recorded.
- **Physical iPhone** (iPhone 18 Pro, iOS 27.2.1):
  - The self-test passed: 14 steps, 11.0 s, `errorsQueued` 0, and every safety counter 0.
  - A continuous run of about 65 s presented a median of 120 frames per second, with one background/foreground cycle. One frame was dropped, and every counter stayed 0.
  - The demo's built-in shaders run the new light loop (without tiles), so this run covers the changed shaders on the phone.
  - Tiled lighting is not exposed through the C ABI and did not run there.
- **Not run:**
  - tiled lighting on iOS;
  - Metal tile shaders: the tiles come from a compute pass, which wgpu can record, rather than from a tile shader inside the main pass, which it cannot;
  - GitHub Actions.

### Order-independent transparency (branch `feat/metal-oit-tile-lights`, after tiled lighting, not released)

`RenderSettings::order_independent_transparency` (experimental, Apple GPUs) uses weighted blended order-independent transparency for blended draws of the built-in shaders. The sums are in two memoryless targets of the main pass, and a full-screen draw in the same pass composites them with framebuffer fetch (an MSL stage).

- **Tests:** 7 GPU tests in `gpu_oit.rs` (Metal on a Mac with an Apple GPU), plus unit tests of the composite's vertex stage and of the state-grouped draw keys.
  - Three crossing translucent quads (unlit, Lambert, premultiplied) over an opaque one, added in opposite orders, give identical pixels with 1 and 4 samples. Sorted blending of the same scenes differs.
  - One layer of each built-in shader and blend mode matches sorted blending within 2 levels per channel:
    - on an sRGB target with 1 and 4 samples;
    - on a linear target, where the premultiplied quad stays sorted;
    - with ACES tone mapping.
  - Two overlapping layers with different alphas and depths give the colour computed from the weights within 2 levels, the nearer layer weighing more.
  - Opaque, additive and other blended draws give the same pixels as without the setting; an opaque scene is identical and has no composite.
  - Eight translucent quads of two materials, alternating with distance, are 2 instanced draws and a composite instead of 8 sorted draws.
  - The setting follows changes and device recovery, works without depth or MSAA, and is ignored (sorted blending, identical pixels) without passthrough shaders.

  Of 21 mutations, 19 made tests fail:
  - sums or revealage overwritten instead of blended;
  - targets cleared to the wrong values;
  - coverage inverted;
  - no division by the weight sum;
  - no sRGB encoding in the composite;
  - weights without alpha, or without depth;
  - straight instead of premultiplied colour (each built-in shader);
  - the composite before the sums, or sorted draws before them;
  - premultiplied draws always summed, or summed as straight alpha;
  - the setting ignored;
  - no passthrough check;
  - summed draws sorted by distance.

  Two survived:
  - flipping y when unprojecting the fragment: the view depth does not depend on x and y;
  - dropping the Apple GPU check: every Metal GPU tested is an Apple GPU.
- **Checks:**
  - `cargo fmt --check`;
  - clippy with `-D warnings` (workspace, examples with `gltf` and with `experimental-metal`, feature-off builds);
  - rustdoc with `-D warnings`;
  - `cargo test --workspace --locked` (which builds `experimental-metal` through `engine-ffi`'s defaults): 656 tests, 0 failures, on Rust 1.98.1 and on 1.87.0;
  - with `experimental-metal` off: `engine-render` 270 tests, `engine-ios` 183, `engine-ffi --no-default-features` 10, each 0 failures (the last two also on 1.87.0);
  - `cargo check` for Linux, wasm (`engine-core`) and `aarch64-apple-ios` (1.87.0) passed;
  - `cargo deny check` passed.

  `Cargo.lock` and the C header are unchanged.
- **C ABI and Swift:** the release XCFramework built. `swift test` and `xcodebuild test` on the iPhone 18 Pro simulator passed 20 tests, 0 failures each. The demo built for that simulator and passed its self-test.
- **Measurements:** two new benchmark rows: "1 000 static translucent nodes, PBR, sorted" and the same with order-independent transparency (built with the examples' `experimental-metal` feature). The second encodes 25 draw calls instead of 983. Timings come from a machine shared with other work, so none are recorded.
- **Physical iPhone** (iPhone 18 Pro, iOS 27.2.1):
  - The self-test passed: 14 steps, 10.7 s, `errorsQueued` 0, and every safety counter 0.
  - A continuous run of about 65 s presented a median of 120 frames per second, with one background/foreground cycle. One frame was dropped, and every counter stayed 0.
  - This covers the restructured built-in shaders on the phone. The setting is not exposed through the C ABI and did not run there.
- **Not run:**
  - order-independent transparency on iOS;
  - Metal GPUs that are not Apple GPUs;
  - imageblocks: the sums are ordinary memoryless colour attachments read with framebuffer fetch. wgpu cannot declare an imageblock layout for its render passes, and on Apple GPUs memoryless attachments also stay in tile memory;
  - GitHub Actions.

### The optional passes through the Apple host, the C ABI and Swift (branch `feat/ios-render-features`, on top of `feat/metal-oit-tile-lights`, not released)

The depth prepass, occlusion culling, tiled lighting and order-independent transparency (`RenderSettings`), ambient occlusion (`Scene::set_ambient_occlusion`) and levels of detail (`Node::lod`) are reachable from the iOS host (`SceneClient::set_render_settings`, `set_ambient_occlusion`, `set_node_lod`), the C ABI (`w3d_engine_set_render_features`, `w3d_scene_set_ambient_occlusion`, `w3d_node_set_lod`, `w3d_engine_render_stats`) and Swift, with their nine counters.

- **Tests:**
  - `engine-ios`: 2 new unit tests (levels of detail mapped from mesh ids and refused before sending; ambient occlusion and render settings checked, applied in order, the last settings winning). `metal_lifecycle` switches every pass on through a `SceneClient` while the host presents on Metal, checks each counter (prepass 2 draw calls, ambient occlusion 2 passes, 1 node reduced, then 1 culled by distance, 1 draw and 1 instance tested by occlusion culling, 260 light tiles, and with `experimental-metal` 1 summed transparency draw), then switches them off: every counter 0 again, the scene drawn as before (1 draw call, 12 triangles), no render error. Run with and without `experimental-metal`.
  - `engine-ffi`: the C entry points refuse unknown feature bits, out-of-range ambient occlusion, unordered or non-positive distances, a cull distance not beyond the last level, more than 64 levels, a null array with a count, and a mesh of another engine. `metal_e2e` does the same switch on and off through the C ABI on Metal (7 prepass draws, 2 ambient occlusion passes, 1 node reduced, 3 draws and 6 instances tested, 300 tiles, 1 summed transparency draw; all 0 afterwards).
  - Swift: a unit test of the new calls and their errors, and the windowless host test switches the passes on and off while it ticks. On macOS (Apple GPU) it requires a summed transparency draw; on the simulator it requires none.
- **Checks:**
  - `cargo fmt --check`;
  - clippy with `-D warnings` (workspace; `engine-ffi` without default features; `engine-ios` with `experimental-metal`);
  - rustdoc with `-D warnings`;
  - `W3D_REQUIRE_GPU=1 cargo test --workspace --locked`: 658 tests, 0 failures;
  - `cargo check --workspace --all-targets` for Linux, and on Rust 1.87.0, passed.

  Header conformance passed with 66 functions. The C structures are unchanged; `W3DRenderStats` and `W3DLodLevel` are new, and `W3D_ABI_VERSION` stays 1. `Cargo.lock` is unchanged.
- **C ABI and Swift:** the XCFramework built and exports 66 `_w3d_` symbols in each of its three slices. `swift test` (macOS) and `xcodebuild test` on the iPhone 18 Pro simulator (iOS 27.2) passed 21 tests, 0 failures each.
- **iOS simulator** (iPhone 18 Pro, iOS 27.2): the demo built and passed its self-test, 21 steps in 18.0 s. Each feature step saw its counter non-zero with the feature on and after 30 more frames, then 0 with it off, with no render error. Figures with each feature on: depth prepass 7 draw calls; ambient occlusion 2 passes; level of detail 1 node reduced, then 1 culled; occlusion culling 7 draws and 78 instances tested (14 prepass draw calls); tiled lighting 12 464 tiles. Order-independent transparency was skipped (the simulator has no framebuffer fetch). `errorsQueued` and `framesDropped` were 0, and every safety counter was 0.
- **Physical iPhone 18 Pro** (iOS 27.2.1, Release build of the demo at this commit): the self-test passed, 21 steps in 14.2 s, every feature step included. Each feature step saw its counter non-zero with the feature on and after 30 more frames, then 0 with it off, with `errorsQueued` 0. Figures with each feature on: depth prepass 7 draw calls; ambient occlusion 2 passes; level of detail 1 node reduced, then 1 culled; occlusion culling 7 draws and 78 instances tested (14 prepass draw calls); tiled lighting 12 464 tiles; order-independent transparency 1 summed transparency draw, so it ran on the device's Apple GPU rather than falling back. The renderer's `framesDropped` was 0. The host diagnostics counted 13 773 command buffers committed, 0 errored, 5 surfaces released (none with an error), 5 epochs closed out and 3 frames dropped by the host; `commitsAfterClose`, `commitsOutsideSections`, `createdAfterClose`, `unseen`, `missingReason`, `forwarded`, `handlerFailures`, `handlersAfterLetGo`, `admissionsRefused` and `deviceLosses` were all 0, and the host did not halt.
- **Level-of-detail bias and hysteresis (a later commit on the same branch):** `SceneClient::set_lod_bias`, `w3d_scene_set_lod_bias` and `Engine.setLODBias(_:)` set `Scene::set_lod_bias`, and `w3d_node_set_lod` and `setLevelsOfDetail(_:cullDistance:hysteresis:of:)` take the hysteresis fraction (the C ABI refuses one outside 0 to 0.5 rather than clamping it). 67 functions; ABI revision 1, unchanged. `engine-ios` checks that the client refuses a bias that is not positive and finite and that the bias reaches the scene; `engine-ffi` checks the hysteresis and bias ranges, and `metal_e2e` and the Swift host test set a bias of 10^6 on Metal and require the reduced level to disappear (`nodes_lod_reduced` 0) and come back at bias 1. The same checks as above passed again: fmt, the three clippy runs, rustdoc, `W3D_REQUIRE_GPU=1 cargo test --workspace --locked` (658 tests, 0 failures), `metal_lifecycle` with `experimental-metal`, the Linux and Rust 1.87.0 type-checks, header conformance with 67 functions, 67 `_w3d_` symbols in each XCFramework slice, `swift test` and `xcodebuild test` on the iPhone 18 Pro simulator (21 tests, 0 failures each). The demo's self-test gains a `lod-bias` step (the blue sphere's coarse level set, bias 10^6: `nodesLODReduced` 0 after 30 frames, then 1 at bias 1); on the simulator it passed, 22 steps in 14.0 s, `errorsQueued` 0, the renderer's `framesDropped` 0 (the host dropped 4 frames across the surface releases), every safety counter 0. On the physical iPhone 18 Pro (iOS 27.2.1, Release build at this commit) it passed too: 22 steps in 13.4 s, `errorsQueued` 0 in every step. `lod-bias` kept `nodesLODReduced` at 0 with bias 10^6 and after 30 more frames, and it returned to 1 at bias 1. The other feature steps repeated the earlier device figures: prepass 7, ambient occlusion 2, 1 reduced, 1 culled, occlusion culling 7 draws and 78 instances tested (14 prepass), 12 464 tiles and 1 summed transparency draw, all 0 when off. The renderer's `framesDropped` was 1. The host committed 14 170 command buffers with none errored, released 5 surfaces (none with an error), closed out 5 epochs and dropped 3 frames. Every safety counter was 0 and the host did not halt.
- **GPU time of the optional passes on the iPhone 18 Pro:** the demo's `--bench-phase` launches under Metal System Trace, two runs; the method and the figures are in [performance.md](performance.md#gpu-time-of-the-optional-passes-iphone-18-pro). The demo's `--bench` sequence was also run on the simulator to check that every phase applies and shows its counters with no render error; no simulator timing was recorded.
- **Not run:**
  - the iPhone 13 (it was not connected), and a steady continuous run with the passes on;
  - local lights through the host: it adds none, so `local_lights` was 0 everywhere and tiled lighting shaded no local light;
  - performance of any of these passes on iOS;
  - GitHub Actions.
- **Cheaper compute for occlusion culling and tiled lighting (a later commit, on its own branch):** the first Hi-Z level built with one thread per pixel for even target sizes, the tile planes worked out only by the threads that test a light, and the light-culling pass skipped in frames without local lights. A new GPU test renders a different depth into every sample (1 and 4 samples, three sizes) and requires both level-0 builds to match bit for bit; the tiled-lighting lifecycle test removes every light and adds one back, comparing each frame with the forward loop. Checks: `cargo fmt --check`; clippy with `-D warnings` (workspace; `engine-ios` and `engine-render` with `experimental-metal`; `engine-examples` with `gltf`); rustdoc with `-D warnings`; `W3D_REQUIRE_GPU=1 cargo test --workspace --locked` (659 tests, 0 failures, none skipped) and the `experimental-metal` tests of `engine-ios` and `engine-render` (474, 0 failures); the Linux and Rust 1.87.0 type-checks; the release build; the XCFramework (67 `_w3d_` symbols per slice); `swift test` and `xcodebuild test` on the iPhone 18 Pro simulator (iOS 27.2), 21 tests each, 0 failures; the demo's self-test on that simulator, 22 steps, PASS (order-independent transparency skipped there). On the physical iPhone 18 Pro (iOS 27.2.1) the demo's bench phases ran under Metal System Trace before and after the change ([performance.md](performance.md#after-the-compute-changes-iphone-18-pro)). The demo's self-test then passed on the device (Release build of this commit): 22 steps in 13.4 s, `errorsQueued` 0 in every step. With each feature on: depth prepass 7 draw calls; ambient occlusion 2 passes; 1 node reduced, then 1 culled; `lod-bias` as before; occlusion culling 7 draws and 78 instances tested (14 prepass draw calls); tiled lighting 12 464 tiles; 1 summed transparency draw. The renderer's `framesDropped` was 0. The host committed 14 112 command buffers with none errored, released 5 surfaces (none with an error), closed out 5 epochs and dropped 2 frames; every safety counter was 0 and the host did not halt. Tiled lighting with five local lights was then measured on the device with this commit merged with `feat/ios-local-lights` and two temporary bench phases ([performance.md](performance.md#tiled-lighting-with-local-lights-iphone-18-pro)); on that merged tree the `engine-render` tests passed with `W3D_REQUIRE_GPU=1` (271, 0 failures), and both phases ran on the simulator with 5 local lights and no render error. Not run: the iPhone 13, GitHub Actions.

### Local lights through the Apple host, the C ABI and Swift (branch `feat/ios-local-lights`, on top of `feat/ios-render-features` at the level-of-detail bias commit, not released)

Point and spot lights (`engine_core::LocalLight`, `Scene::add_light`) are added, replaced and removed by id from the iOS host (`SceneClient::create_light`, `set_light`, `destroy_light`), the C ABI (`w3d_light_create`, `w3d_light_update`, `w3d_light_destroy` with `W3DLightDesc`) and Swift (`Engine.makeLight(_:)`, `setLight(_:of:)`, `destroy(_:)` with `LocalLight`), so tiled lighting has local lights to shade with on iOS.

- **Tests:**
  - `engine-ios`: 1 new unit test (lights refused on the UI thread before anything is sent: non-finite position, zero or infinite range, negative or NaN intensity, negative colour, zero or infinite spot direction, inner angle negative or above the outer one, outer angle above pi/2, NaN angle; unknown and another client's ids; then created, mapped to scene handles, the spot direction normalised, updated and removed). `metal_lifecycle` adds two point lights and a spot light with range 6 while the passes are on: `local_lights` 3 with 260 light tiles; one moved behind the camera (culled by its range) and one removed: 1; all removed with the passes off: every counter 0. Run with and without `experimental-metal`.
  - `engine-ffi`: the C entry points refuse an unknown kind, each invalid field, a null description or output (nothing written), the handle 0, a node handle, another engine's light and a destroyed light. `metal_e2e` adds three lights before switching the passes on: `local_lights` 3 with 300 light tiles (7 prepass draws, 2 ambient occlusion passes, 1 node reduced, 3 draws and 6 instances tested, 1 summed transparency draw); a point light turned into a spot light and one removed: 2; all 0 afterwards.
  - Swift: a unit test of `LocalLight`'s C description, the calls and their errors; the windowless host test adds three lights with the passes on and requires `localLights` 3, then 2 after removing one, then every counter 0.
- **Checks:**
  - `cargo fmt --check`;
  - clippy with `-D warnings` (workspace; `engine-ffi` without default features; `engine-ios` with `experimental-metal`);
  - rustdoc with `-D warnings`;
  - `W3D_REQUIRE_GPU=1 cargo test --workspace --locked`: 659 tests, 0 failures;
  - `cargo check --workspace --all-targets` for Linux, and on Rust 1.87.0, passed.

  Header conformance passed with 70 functions. The existing C structures are unchanged; `W3DLightDesc` (72 bytes, with `reserved[4]`), the `W3DLight` handle and the `W3DLightKind` enumeration are new, and `W3D_ABI_VERSION` stays 1. `Cargo.lock` is unchanged.
- **C ABI and Swift:** the XCFramework built and exports 70 `_w3d_` symbols in each of its three slices. `swift test` (macOS) and `xcodebuild test` on the iPhone 18 Pro simulator (iOS 27.2) passed 22 tests, 0 failures each (the simulator run printed the known Thread Performance Checker warning).
- **iOS simulator** (iPhone 18 Pro, iOS 27.2): the demo built and passed its self-test, 22 steps in 13.5 s. The tiled-lighting step now adds five local lights (four point, one spot): with tiled lighting on, 5 local lights and 12 464 tiles (7 prepass draw calls), the same after 30 more frames, then 0 lights and 0 tiles with it off, with no render error. Order-independent transparency was skipped (the simulator has no framebuffer fetch). `errorsQueued` and `framesDropped` were 0, and every safety counter was 0.
- **Physical iPhone 18 Pro** (iOS 27.2.1, Release build of the demo at this commit): the self-test passed, 22 steps in 13.5 s, none skipped. The tiled-lighting step saw 5 local lights and 12 464 tiles (7 prepass draw calls) with tiled lighting on and after 30 more frames, then 0 lights and 0 tiles with it off, with `errorsQueued` 0. Order-independent transparency ran (1 summed transparency draw). The renderer's `framesDropped` and `errorsQueued` were 0. The host diagnostics counted 14 389 command buffers committed, 0 errored, 5 surfaces released (none with an error), 5 epochs closed out and 2 frames dropped by the host; `commitsAfterClose`, `commitsOutsideSections`, `createdAfterClose`, `unseen`, `missingReason`, `forwarded`, `handlerFailures`, `handlersAfterLetGo`, `admissionsRefused` and `deviceLosses` were all 0, and the host did not halt.
- **Not run:**
  - the iPhone 13 (it was not connected);
  - a visual check of how the lights look, on the simulator or a device;
  - local light shadows through the host (the C ABI and Swift never request them; the Rust host passes `LocalLight::shadows` through but no test turns them on);
  - performance with many local lights on iOS;
  - GitHub Actions.

### Renderer review findings (branch `fix/renderer-review-findings`, not released)

Four bugs found by reviewing `main` after the rendering stack was merged, each with a test that fails without its fix (checked by reverting the fix):

- **Occlusion culling past device limits:** a unit test of the limit check (binding, buffer size and workgroup limits), and a GPU test with one draw of one instance more than the culled lists' 128 MiB binding holds. Without the fix it fails with the device's validation error at `create_bind_group`; with it, the frame matches the unculled reference with no culled draw, and a frame of 1 001 instances is culled again.
- **Order-independent transparency without its composite:** a unit test (`experimental-metal`, Apple GPU) that removes the composite for the target. The blended quad was summed and lost (`transparency_draw_calls` 1); now it is drawn sorted, identical to the frame without the setting.
- **Odd environment cube mips:** a unit test bakes a 20-texel cube from a meridian through −Z and reads it back. The 5 × 5 level is lit only in its middle column; the 2 × 2 level below was black and is now lit. The other environment tests, at even sizes, pass unchanged.
- **Equirectangular environments with `ReleaseAfterUpload`:** a GPU test bakes and shows the environment with every other texture released, and bakes again for a new cube size. A second test sets a released texture as the environment: one `ResourceUnavailable` error, none in the next frame, and a bake after `update_texture`.

Checks:
- `cargo fmt --check`;
- clippy with `-D warnings` (workspace; `engine-ios` and `engine-render` with `experimental-metal`; `engine-examples` with `gltf`; `engine-ffi` without default features);
- rustdoc with `-D warnings`;
- `W3D_REQUIRE_GPU=1 cargo test --workspace --locked --no-fail-fast`: 700 tests, 0 failures;
- the `experimental-metal` tests of `engine-ios` and `engine-render`: 502, 0 failures;
- the Linux and Rust 1.87.0 type-checks, and the release build;
- the XCFramework (70 `_w3d_` symbols per slice);
- `swift test` (26 tests) and `xcodebuild test` on the iPhone 18 Pro simulator (28 tests), 0 failures;
- the demo's self-test on that simulator (22 steps, PASS), and its `local-lights` and `tiled-local-lights` bench phases.

Not run: a physical device, GitHub Actions.

### Technical review remediation (branch `fix/technical-review-bbfd94e`, not released)

Fixes for the findings of the technical review of `bbfd94e` (H1–H5, M1–M7, L1–L4; see [CHANGELOG.md](../CHANGELOG.md)), made in six parallel workstreams and then merged. Each finding's reproduction became a permanent test: `gpu_custom.rs` (an undersized storage buffer skips only its material; a frame that fails validation is not submitted and its raw material is quarantined), `engine-ffi/tests/metal_invalid_binding.rs` (the same through the C ABI on Metal: the message names the shader and the 64-byte minimum), `gpu_deferred_uploads.rs` (a discarded frame drawn again through a fresh queue, a released first upload restored, a queue switch with an unresolved batch refused, a deferred batch later discarded), `gpu_lod.rs` (LOD history and first shadow views across scenes and policy changes), `gpu_depth_prepass.rs` (a depth mask occludes the same with and without the prepass), the `Scoped` handle tests, `barrier_tests.rs` (an unseen record after a resign opens no epoch, among others), `ViewReentrancyTests` (a view torn down inside its `.detached` event detaches once), `engine-ffi/tests/metal_idle_isolation.rs` (editing one engine draws nothing in another's idle view), `engine-ios/tests/metal_backlog.rs` (scene commands of a hidden view stay within the queue limit; a device error reaches the painter), `engine-ios/tests/metal_native_panic.rs` (a native stage that panics with an encoder open, under Metal's API validation) and `tools/build/link-matrix.sh` with `tools/build/fixtures/`.

- **Per workstream, before the merge** (each in its own worktree, on the Mac above): `engine-render` 329 tests (303 before), `engine-ios` lib 192 to 212 depending on the workstream, `metal_lifecycle`, `metal_native` (4), `metal_tile` (3), `metal_backlog`, `metal_native_panic`, `engine-ffi` lib, header conformance (71 functions), `metal_e2e`, `metal_idle_isolation` and `metal_invalid_binding`, with and without default features where they apply, all 0 failures; fmt, clippy, rustdoc, the Rust 1.87.0 and Linux checks clean. The XCFramework built unstripped with the link matrix passing in all 12 cells (C, C++ and Swift for each of the four architectures); with `--strip` all 12 failed, as expected with Xcode 27.2. `swift test` 33 tests and `xcodebuild test` on the iPhone 18 Pro simulator 41 tests passed in the Swift workstream's tree, against an XCFramework without the C ABI workstream's capability change.
- **After the merge (integration):** `cargo fmt --check`; clippy with `-D warnings` (`--all-targets --all-features`); `cargo check --workspace --all-targets --all-features`; rustdoc with `-D warnings` for `engine-render` and `engine-ios`; `engine-ios` lib tests, the first run of the Apple-host lifecycle and scheduling workstreams together: 225 tests, 0 failures; `W3D_REQUIRE_GPU=1 cargo test -p engine-render --all-features`: 330 tests (unit, integration and doc), 0 failures; header conformance: 5 tests, 0 failures (71 functions). The merge needed one fix in a Swift test: in the iOS simulator `makeShader(wgsl:mslFragment:)` now throws `.unsupported`, and `testAnMSLFragmentStageCanDrawAProgrammableMaterial` expects that there.
- **Pending:** the full matrix after the merge (workspace tests with Metal required, `engine-ffi` without default features, Rust 1.87.0, Linux, `cargo deny`, the release build, the XCFramework with the link matrix, `swift test` and `xcodebuild test` on the simulator with the merged XCFramework, the benchmark smoke run) is to be recorded here once run.
- **Not run:** a physical device; a real driver reset; GitHub Actions (the new `XCFramework and link matrix` job and the required `GPU tests (Metal)` job have not run on hosted runners, and whether those runners have a Metal device is not known; `actionlint` was not available); `verify-release.sh` against a published asset; Vulkan and DirectX 12 at run time.

### Restricted extensions and effective render features (branch `feat/restricted-extensions-effective-features`, not released)

The second phase of the technical review of `bbfd94e`: the restricted extension API (H1) and requested-versus-effective render features (L3), made in four workstreams (the Rust core of the feature report first, then the restricted API in `engine-render` and the C ABI and Swift report in parallel, then the Apple host) and merged with the documentation on 2026-12-16. The new permanent tests: compile-fail doctests in `engine-render` (now in `ext/mod.rs`, `hooks.rs` and `material.rs`) and `engine-ios` (`painter.rs`, `queue.rs`), each paired with the one-line change that compiles; the restricted-surface source scans of both crates and the lockfile check of the audited wgpu; `engine-render/tests/gpu_extension_boundary.rs` (a raw view and encoder still lead to the queue; a hook in a `#![forbid(unsafe_code)]` module draws, computes and stages; a handle kept across `recover_device` is refused with `RenderError::Extension`, the frame produced and no uncaptured error raised; the trusted path reaches wgpu, stages included); `engine-render/tests/gpu_effective_features.rs` (every status against what the frame ran, and when the report is cleared); and in `engine-ffi` the report's layout, statuses and `pending` (header conformance, `metal_e2e`).

- **Per workstream, before the merge** (on the Mac above): `engine-render` 380 tests (21 doctests, 10 of them compile-fail), the examples' 16 and 367 without default features; `engine-ffi` lib 16 and header conformance 7 (72 functions), with and without default features, and `metal_e2e` in both configurations; fmt, clippy, rustdoc, the Rust 1.87.0 and Linux checks clean in each. In the C ABI and Swift workstream's tree (before the Apple host's restricted painter API was merged): the XCFramework with the link matrix passing in all 12 cells and 72 `_w3d_` functions per slice, `swift test` 37 tests and `xcodebuild test` on the iPhone 18 Pro simulator 45 tests, 0 failures.
- **After the merge (integration):** `cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets --all-features --locked --offline -- -D warnings`; `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features`; `W3D_REQUIRE_GPU=1 cargo test --workspace --all-features --locked --offline --no-fail-fast`: 864 tests in 53 test binaries, 0 failures; `cargo test --workspace --doc --all-features`: 42 doctests (`engine-render` 21, `engine-ios` 16, `engine-core` 5), 0 failures; header conformance: 7 tests, 0 failures, 72 functions, ABI revision 1. The Apple host workstream also reported its variants without default features, the Rust 1.87.0 check and the Linux check clean. The documentation's Rust snippets (custom rendering, the Rust API tour, the changelog's migration notes, a painter) were compiled against the merged crates in temporary test files, which were then removed.
- **After the independent review of the phase (fix round):** fixed M-1 (staged texture writes of compressed formats not aligned to their blocks reached wgpu as a device error; unit tests of the rules without a device (now in `ext/validation.rs`), and `refused_writes_and_commands_never_reach_wgpu` in `gpu_extension_boundary.rs` and the sink test in `engine-ios` `queue.rs` with a BC1 or ETC2 texture where the adapter has one), L-1 (a misaligned staged buffer write is kept for `take_error`), L-2 (buffer copies and clears, and vertex and index buffer usage and alignment, are refused as wgpu would reject them; empty vertex and index ranges no longer end the pass), L-5 (Swift `RenderFeatureStatus.unknown`), L-6 (the published report is cleared when the Apple host drops failed hooks or gives up dropped frames; two `scene_painter.rs` tests), the `UploadSink` reusing one staging queue, and documentation (L-3 wording, L-8 trusted contract, I-1 changelog entries, L-4/L-7/L-9 in the roadmap). Each new behaviour test failed before its fix. Then, on the Mac above: `cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets --all-features --locked --offline -- -D warnings`; `W3D_REQUIRE_GPU=1 cargo test --workspace --all-features --locked --offline --no-fail-fast`: 871 tests in 53 test binaries, 0 failures; `cargo test --workspace --doc --all-features --locked --offline`: 42 doctests, 0 failures; `cargo +1.87.0 check` and the `x86_64-unknown-linux-gnu` check of all targets clean; `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features` clean; `tools/build/build-xcframework.sh --release` with the link matrix 12 of 12; `swift test`: 37 tests, 0 failures; `xcodebuild test` on the iOS 27.2 simulator (iPhone 18 Pro): 45 tests, 0 failures.
- **Not run after the merge:** `cargo deny`, the release build, the XCFramework and link matrix, `swift test` and `xcodebuild test` against the merged XCFramework, the benchmark smoke run; the phase-1 matrix listed as pending above is still pending as well.
- **Not run:** a physical device; GitHub Actions; Vulkan and DirectX 12 at run time (the compile-fail doctests are platform-independent and should run on the Linux CI job, which has not run them yet).

### Performance work (branch `perf/bottlenecks`, not released)

Shadow casters written once and compact sort keys (B1), parallel pipeline creation (B3), the LTO XCFramework (B4) and continuous-mode coalescing with the Swift default `.onDemand` (B5), made in five workstreams and integrated on 2026-12-16. New permanent tests: `engine-render/tests/gpu_shadow_stream.rs` (frames, statistics and staged bytes against the previous layout, byte for byte), `gpu_parallel_pipelines.rs` and `gpu_parallel_features.rs` (1 against 4 compile threads: identical pixels, statistics, effective features, resource counts and errors in order; no thread on cached frames; validation errors caught on the compiling thread; a panic on a compile thread reaches the caller), the sort's unit tests (compact sort equal to the comparison sort on 600 random lists), the Apple host's coalescing tests in `host_tests.rs` and `render_tests.rs`, a continuous section in `engine-ffi/tests/metal_idle_isolation.rs` (30 ticks with edits between them present at most 31 frames; it presented 69 before the change) and the Swift default in `TypesTests`.

- **On the Mac above (macOS 27.3), after the integration** (before the review fixes; their run is at the end of this list): `cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets --all-features --locked --offline -- -D warnings`; `W3D_REQUIRE_GPU=1 cargo test --workspace --all-features --locked --offline --no-fail-fast`: 860 tests in 51 test binaries plus 42 doctests, 0 failures; `cargo test --workspace --doc --all-features`: 42 doctests, 0 failures; `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features` clean; `cargo +1.87.0 check --workspace --all-targets --all-features` and the `x86_64-unknown-linux-gnu` check clean; `engine-ffi` without default features as CI runs it (clippy, the library and header-conformance and painter-cleanup tests, 17 tests, and `metal_e2e`, 1 test, with Metal required; `cargo check --all-targets`) clean; `cargo deny --offline check` (bans, licenses, sources, advisories against the local advisory copy) ok; `tools/build/build-xcframework.sh --release` (the LTO profile) in 2 min 12 s with the link matrix 12 of 12, and `tools/build/link-matrix.sh` again 12 of 12 (slices 12.6, 24.6 and 12.6 MiB); `swift build --build-tests` and `swift test`: 37 tests, 0 failures; `xcodebuild test` on the iPhone 18 Pro simulator (iOS 27.2): 45 tests, 0 failures, with the one known Thread Performance Checker warning (the render thread parked, see [Known warning](#known-warning)); the demo's simulator Debug build and `--self-test` (`W3D-SELFTEST PASS`, 22 steps in 19.2 s, 9 552 command buffers created and committed; `commitsAfterClose` 0, `commitsOutsideSections` 0, `createdAfterClose` 0, `unseen` 0, `forwarded` 0, `surfacesRetained` 0, `deviceLosses` 0, `buffersErrored` 0, `halt` none). The demo configures `.continuous` explicitly, so its steps are those of earlier runs.
- **Performance numbers** are in [performance.md](performance.md#performance-work-december-2026): before (0b772a0) against after on a quiet Mac (1-minute load 1.0 to 2.4) and on an iPhone 18 Pro (iOS 27.2.1), alternated builds, medians. They also picked the shipping LTO profile, `dist-naga-z` (worst encode + submit scene +3.6 to +4.8% against `release`).
- **Verified on the iPhone 18 Pro** (Release apps built from the before tree and the after tree, release and `dist-naga-z` libraries, installed side by side; thermal state and battery not controlled):
  - B5: continuous mode at a 30 Hz tick presents 1.00 frames per tick while a scene is edited every 1 to 8 ms (1.85 to 2.03 before); 1.00 at 120 Hz before and after; on demand unchanged. The demo configures `.continuous` explicitly; the Swift default `.onDemand` was not measured on the device.
  - B3: first launch after install, process start to first present 1 118 → 861 ms (847 ms with `dist-naga-z`), 6 runs each; warm launches unchanged (381 ms).
  - B4: the Release app links the `dist-naga-z` archive and runs; per-frame CPU on the device is the same as with the `release` archive within the noise.
- **Open:**
  - Device B1, 10 000 nodes: the untraced median CPU is higher after (about 1 250 → 1 550 µs), explained by the render thread's core placement, which the device chooses per launch, not by a defect in the change; at equal placement after matches or beats before. Whether the cheaper frame makes the scheduler choose the efficiency cores more often is not proven. See [Device B1 at 10 000 nodes: core placement](#device-b1-at-10-000-nodes-core-placement). The 1 000-node grid (849 → 802 µs) and one node with 10 000 instances (1 013 → 1 004 µs) are unchanged within the noise.
  - B4: the shipping profile's margin to its own rule is thin: its worst scene (10 000 nodes) is +3.6 to +4.8% against the 5% limit, so the next change to that path may push it over (`dist-o3` is the fallback: +4.1 to +4.4%, 0.5 MB larger).
  - B3: the cold first frame with Metal's compiled-binary cache also missed is 267 ms for the lit scene (target 260 ms; 224 ms with only the source cache missed); the compile threads' user-interactive QoS during launch and Thread Performance Checker on a device build were not examined.
  - The settle interval: a test with real lock activations before shortening it (on a resume it is about 88% of the time to the first frame).
- **Review fixes (after the measurements):** the compile threads became two small pools the renderer keeps (wgpu-core keeps the error scopes of every thread that ever pushed one, keyed by thread id, so spawning threads per batch grew that map for the device's life); a built-in pass that keeps failing no longer makes every missing pass recompile each frame; pipelines compiled by a build that panicked are dropped before the next build; failed thread starts are logged (`log`); shadow scratch buffers count in `scratch_growth_events` and are released by `trim`; the compile settings (thread count, setup function) survive `invalidate_device`; the XCFramework's LTO check fails closed (`--check-lto` tested: the four `dist-naga-z` archives pass, the four `release` archives, a two-object archive, an unreadable file and an `ar` that prints nothing fail). B3 rechecked after the pool change (Mac, 5 runs each, alternated with the measured build): every pass, source missed, first encode 307.2 → 307.5 ms; lit 217.0 → 217.0 ms; warm unchanged. After the fixes, on the same Mac: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --all-features --locked --offline -- -D warnings` clean; `W3D_REQUIRE_GPU=1 cargo test --workspace --all-features --locked --offline --no-fail-fast`: 868 tests in 51 test binaries plus 42 doctests, 0 failures; `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features` clean; `cargo +1.87.0 check --workspace --all-targets --all-features` (and `-p engine-examples --features gltf`) and the `x86_64-unknown-linux-gnu` check clean; `engine-ffi` without default features as CI runs it (clippy; library, header-conformance and painter-cleanup tests, 17; `metal_e2e`, 1; `cargo check --all-targets`) clean; `tools/build/build-xcframework.sh --release` (`dist-naga-z`; LTO check passed on all four archives; slices 12.8, 24.8 and 12.7 MiB) with the link matrix 12 of 12, and `tools/build/link-matrix.sh` again 12 of 12; `swift build --build-tests` and `swift test`: 37 tests, 0 failures; `xcodebuild test` on the iPhone 18 Pro simulator (iOS 27.2): 45 tests, 0 failures.
- **Not run:** GitHub Actions (the XCFramework job now builds the LTO profile and takes longer); `prepare-release.sh` and `verify-release.sh` with the LTO archive; Vulkan and DirectX 12 at run time.

#### Device B1 at 10 000 nodes: core placement

The C ABI grid of 10 000 nodes on the iPhone 18 Pro (iOS 27.2.1) was measured again after the review fixes, on the final tree, to settle the earlier "inconclusive". Result: the higher CPU time of the after build in untraced launches comes from where the device runs the render thread (efficiency or performance cores), which varies from launch to launch and moves every section of the frame together by about 60%. It is not a defect of the change. Whether the change makes the slow placement more likely is not proven.

- **Method.** Release apps of before (0b772a0) and after (this tree; release and `dist-naga-z` libraries), with per-section CPU timers (`select_lods`, `build_draws`, sort, shadow preparation, flush, submit), installed side by side. The phone sat idle about 5 to 6 minutes before the first launch. Launches were interleaved in rotating order (each build first, middle and last equally often), with 60 s between launches and 0 failed launches. Each launch gives 9 windows of 120 frames, the first two dropped. Every window was classified by `select_lods`, code the change does not touch: below 35 µs is the fast state, above it the slow state. Then Instruments' System Trace (`xctrace record --template "System Trace"`, 3 interleaved rounds of before, after and after with the old comparison sort) recorded on which core type the render thread ran.
- **Untraced launches** (median of the per-launch medians, encode + flush + submit): before 1 252, 1 249 and 1 227 µs against after 1 554, 1 639 and 1 542 µs in three batches of 12, 12 and 8 rounds (`dist-naga-z`: 1 564 µs; the first measurement was 1 251 → 1 594 µs). The after launches were in the fast state much less often: 26 of 86, 6 of 93 and 13 of 60 windows, against 52 of 87, 55 of 95 and 49 of 59 for before. Untouched code slowed with them (`select_lods` 28 → 51 µs, submit 37 → 47 µs).
- **At equal state** after is faster: fast windows 1 224 → 1 096 µs (−10%), sort 398 → 272 µs (8-round batch; 1 229 → 1 105 µs and 396 → 273 µs in the first 12-round batch); in the slow state the sort is cheaper too (502 → 338 µs).
- **Core placement (System Trace).** The render thread's time per frame (all its work, so longer than the in-app timer) followed the share of time on efficiency cores in all 9 traced launches, whatever the build: about 2.1 ms when mostly on efficiency cores, about 1.3 ms when mostly on performance cores. At similar placement before and after cost the same: before 1 300 µs (one launch, 60% on performance cores), after 1 293 to 1 344 µs (three launches, 60 to 76%). Time waiting to run was small (runnable at most 0.4%, preempted at most 2.2%), so the thread was not starved. Under tracing, after ran mostly on performance cores in all three launches and before in only one of three, so the untraced pattern was not reproduced: tracing changes the scheduling, and the traces show the mechanism, not that the change triggers it.
- **Ruled out.** The thread pool and the compile threads' QoS (builds without the QoS hook, and with one compile thread, were as slow as after); the Apple host's frame pacing (a build with it reverted was as slow). A build of after with only the old comparison sort switched back restored before's section times and most of its fast-state share (43 of 60 windows, before 49 of 59), so the effect follows the sort.
- **Cache traffic: not supported.** The frame's CPU working set is about 4.2 MB, plus 0.6 MB of sort scratch, well inside the performance cluster's L2; allocations per frame are identical for every sort variant (71 per frame, 27.8 KB, without shadows); untouched sections are as fast after as before when both are in the same state; Time Profiler (one launch each) shows no memory-bound hot spot in the new sort. The device exports no cache-miss counters, so this rests on those indirect checks.
- **Not proven.** On the Mac, CPU Counters show the governor running the measuring thread at about 2.5 GHz with the new sort against about 2.9 GHz with the old one: a cheaper frame gets a lower clock. Whether the same response makes the iPhone's scheduler place the render thread on efficiency cores more often in untraced launches was neither confirmed nor refuted; a test that padded the frame with busy time after submit was too short (2 rounds) to tell.
- **Sort candidate, not adopted.** A variant of the compact sort with 37% less memory traffic (swapping the sorted list in instead of copying it back, or permuting in place) is the fastest on every Mac core class, but runs in the same lower-clock class as the shipped sort on the Mac, so if the placement follows the clock response it would not help. It was not measured on the device and is not part of this tree; the roadmap keeps it as a [deferred option](roadmap.md#performance-gated-or-not-scheduled).
- **How to compare device CPU from now on.** Do not compare raw CPU µs across launches on the iPhone. Compare only windows at equal core placement (classify by an untouched section such as `select_lods`, or by System Trace's core type), or measure frame pacing and wall time per frame. See [Measuring on the iPhone](performance.md#measuring-on-the-iphone).

The raw logs, traces, scripts and the sort candidate's patch are kept locally under `out/perf-bottlenecks/` (`device-regression.md`, `verification-final.md`, `sort-candidate.md`, `probes/sortc/candidate.patch`), which is not in the repository.

### Production review remediation (branch `fix/review-876bb70`, not released)

Fixes for the findings of the production review of `876bb70` (C1, H1, H2, H4, H5, H6, M1, M2, M4, M5, M6, M8, M9, M10, M11, L2, L3, L5; H3, M3, M7 and M12 were deferred at that merge, and L1 and L4 were left open; see [CHANGELOG.md](../CHANGELOG.md)), made in six parallel work packages and then merged. New permanent tests: `engine-core/tests/gltf_malformed.rs` (26 cases: malformed accessors, node hierarchies and the `GltfLimits` bounds, each asserting the message of the check that refused it; run in debug and release builds), `engine-ffi/tests/strip_restart.rs` (index 65535 in a 16-bit strip through `w3d_mesh_create`), the function and callback signature checks in `header_conformance.rs`, ray intersection sweeps in `ray.rs`, `SceneClient::admits` and admission-before-copy tests in `engine-ios` and `engine-ffi`, and Swift tests for the texture size limit, gesture errors and the XCFramework freshness check.

- **After the merge (integration), on the Mac above:** `cargo fmt --check`; `cargo clippy --workspace --all-targets --features engine-core/gltf --locked --offline -- -D warnings`; `W3D_REQUIRE_GPU=1 cargo test --workspace --features engine-core/gltf --locked --offline`: 919 tests in 54 test binaries plus 43 doctests, 0 failures (header conformance 10 tests, `gltf_malformed` 26, `strip_restart` 1); `cargo test -p engine-core --features gltf --test gltf_malformed --release`: 26 tests, 0 failures; `cargo +1.87 check --workspace --all-targets --features engine-core/gltf` clean.
- **Simulator smoke test, in the tooling work package's tree before the merge** (`tools/ci/ios-sim-smoke.sh --background-cycles 2`, iPhone 18 Pro, iOS 27.2, Xcode 27.2, debug XCFramework): `xcodebuild test` 45 tests, 0 failures; demo self-test PASS (22 steps, 18.67 s); 2 background/foreground cycles; `commitsAfterClose`, `commitsOutsideSections` and `createdAfterClose` 0; frames presented after the return.
- **Pending:** the XCFramework build, `swift test` and the simulator smoke test against the merged tree.
- **Not run:** a physical device; GitHub Actions (the new `iOS simulator` workflow has not run on hosted runners and is non-blocking until `W3D_IOS_SIM_REQUIRED` is `true`); the benchmark smoke run after the `submit_and_wait` rename.

### Production review follow-up, Phase 1

#### XCFramework freshness checks

`tools/build/source-fingerprint.sh` hashes the paths and contents of the workspace crates, shaders, headers, vendored sources, Cargo manifests and lockfile, Rust toolchain file and XCFramework build script. Standalone crate integration tests and benchmarks are excluded. The build script exports the hash as `W3D_SOURCE_FINGERPRINT`, which Cargo tracks as a build input. Each of `engine-core`, `engine-render`, `engine-ios` and `engine-ffi` embeds the hash as private data, including in fat-LTO archives.

`build-xcframework.sh` verifies each target archive with `verify-slice-fingerprint.sh`. On a marker mismatch it cleans the four workspace crates and vendored `wgpu-hal` for that target and profile, then rebuilds and verifies it once. The build verifies the assembled bundle before writing the stamp, even with `--skip-link-check`. `check-xcframework.sh` requires a valid source hash, `markers=1` and `ios_only=0` or `1` in the stamp.

The build and freshness check both use `verify-xcframework-fingerprints.sh` for the bundle. It requires `ios-arm64` and `ios-arm64_x86_64-simulator`, plus `macos-arm64` for a full build. It checks that `Info.plist` declares each expected slice once with the correct platform, variant, library path and architectures. Each expected `libWGPU3DEngineFFI.a` must be present, and archives outside the expected inventory fail the check. The slice verifier compares the actual architectures against the expected set, extracts each architecture of a universal archive with `lipo` and requires all four matching crate markers in each architecture. A local XCFramework made before embedded markers must be rebuilt.

Each Cargo target and profile directory records its last verified checkout in `<target dir>/<target>/<profile dir>/.w3d-xcframework-owner`. The `dev` profile uses the directory `debug`. Before building a target the script clears that record. If the output directory already exists and its recorded owner was missing or belonged to another checkout, the script prints a notice and cleans the five crates for that target and profile. It writes the owner again only after the target passes its checks. If a target build, clean or verification fails, the next build cleans the same five crates in that unowned target and profile directory. The cleanup covers vendored `wgpu-hal`, whose source files are hashed and whose compiled objects carry no marker. Registry dependencies are versioned separately and are outside this marker check. Use a separate `CARGO_TARGET_DIR` for each checkout when building concurrently.

- [`verify-slice-fingerprint-test.sh`](../tools/build/tests/verify-slice-fingerprint-test.sh) uses fixture archives, a `lipo` stub and plist fixtures to check markers, per-architecture extraction and the full and iOS-only inventories. It covers an unmarked architecture inside a universal archive, wrong architecture sets, invalid plist entries and a slice removed from both disk and the plist.
- [`target-owner-test.sh`](../tools/build/tests/target-owner-test.sh) uses mocked Cargo and Xcode to cover profile and target switches, an existing output directory with no owner, recovery after a failed rebuild and a successful retry after a stale target. It also checks that bundle verification runs with `--skip-link-check` and that a failed check leaves no stamp. Both fixture scripts run in the Linux CI job.
- [`shared-target-dir-test.sh`](../tools/build/tests/shared-target-dir-test.sh) builds two copies sequentially into one Cargo target directory, normalises source modification times and verifies the second checkout's fingerprints and distinctive Rust data. It checks that the owner guard prints its notice and that substituting the first checkout's device slice makes the second XCFramework stale. The script runs in the iOS simulator workflow. The local regression check passed and reproduced stale code with `W3D_SHARED_TARGET_TEST_WITHOUT_CURE=1`.
- [`source_fingerprint.rs`](../crates/engine-ffi/tests/source_fingerprint.rs) checks that the four crate marker modules are identical and compiled by each crate.

#### Ray intersections and shader helpers

The ray tests cover both arithmetic paths, near-tangent spheres and inside origins, NaN inputs, tiny or huge triangles, and the sphere fallback on extreme radii and non-unit ray directions. Regression cases include a zero-radius point and a distant sphere whose radius is comparable to the rounding error in the closest approach. See [the separately run release timing report](performance.md#ray-intersections).

The shader helpers use `inverseSqrt(max(dot, 1e-16))` for direction normalisation with the dot product of each vector and itself. `light_sample` computes the distance separately as `sqrt(dist2)`. The shader source test `no_shipped_select_divides` and [`gpu_shader_hygiene.rs`](../crates/engine-render/tests/gpu_shader_hygiene.rs) cover the shipped code and the zero-vector and coincident-light cases. The Metal before-and-after comparison found zero differences across 1 942 GPU readback images. The existing `gpu_shadow_stream::frames_match_the_reference_order_with_every_pass` test fails without all features at both `79f89ac` and the shader follow-up. It passes with all features.

#### Simulator frame timing smoke test

Run `tools/ci/ios-sim-smoke.sh --background-cycles 2` from the repository root. The demo self-test waits for `present-128` and checks that all four CPU and GPU timing values are positive. The smoke script reads `snapshot.renderStats` from `selftest.json`, prints CPU and GPU p50/p95 in µs, and writes the values to `selfTestFrameTimes` in `ios-sim-smoke.json`. With background cycles enabled, the report also records the final timings as `backgroundCycles.final.frameTimes`. Both objects use the Swift `RenderStats` field names.

One Swift and demo work package smoke run on an iPhone 18 Pro simulator (iOS 27.2, Xcode 27.2) passed 51 Swift tests, all 22 demo steps and both background and foreground cycles. The macOS Swift package run passed 42 tests. In the simulator, CPU p50/p95 was 1 001/2 133 µs during the self-test and 936/1 227 µs after the final cycle. GPU p50/p95 was 215/514 µs and 205/349 µs, respectively. `commitsAfterClose`, `commitsOutsideSections` and `createdAfterClose` were zero in both records. This is one functional verification run. See [Apple host frame timings](performance.md#apple-host-frame-timings) for the measurement definitions.

### Production review follow-up, Phase 2

Phase 2 was checked on Apple silicon with Metal and on the iPhone 18 Pro simulator (iOS 27.2, Xcode 27.2).

- **Integrated Rust and XCFramework checks.** Formatting passed. The locked offline all-feature workspace run and the separate reviewer run each passed 1,010 tests, with one ignored ray timing test that passed when run separately in release mode. The release XCFramework passed all 12 link checks and the freshness check.
- **Simulator smoke.** The Phase 1 build passed 51 package tests and the Phase 2 build passed 58. The before run and all three after runs passed all 22 demo self-test steps and two background and foreground cycles. `commitsAfterClose`, `commitsOutsideSections` and `createdAfterClose` were zero in each self-test and final cycle record, and every run presented 60 frames in the final one-second interval after returning to the foreground.
- **Metal work-package tests.** The Apple scene host passed 301 tests. The renderer's six existing deferred-upload tests also passed. The budget tests covered command order, on-demand progress, an inactive host and a dropped frame. The renderer passed 431 tests, including 14 GPU API tests. The readback tests covered same-frame synchronous and asynchronous byte equality, independent tickets, cancellation, zero timeout, repeated polling after completion, and BGRA swizzling. Hardware-loss testing remains open. See [the GPU API tests](../crates/engine-render/tests/gpu_api.rs).
- **C ABI.** All seven refusal cases returned without reading a dangling payload pointer and allocated less than 4 KiB each. The tests covered error precedence and checked the ABI 1 layouts of `W3DEngineConfig` and `W3DRenderStats`. The simulator footprint probe also measured zero peak increase for all four refused payloads. The earlier instance path peaked at about twice its payload size, outside the probe's one-copy expectation. See [the header conformance tests](../crates/engine-ffi/tests/header_conformance.rs) and [the footprint measurements](performance.md#peak-footprint-of-refused-payloads).
- **Swift.** All 15 Core Graphics image fixtures matched the scalar reference byte for byte. The image work package passed 47 macOS debug tests, five macOS release image tests and 56 simulator debug tests. The integrated macOS package passed 49 tests after consolidating `EngineConfiguration` to one initializer with `uploadBudget` defaulting to `nil`. The simulator probe recorded lower median times through `makeTexture(cgImage:)` enqueue and byte-identical pixels for all six format and build combinations. The simulator reported the [known Thread Performance Checker warning](#known-warning). See [the image conversion tests](../swift/Tests/WGPU3DEngineTests/ImageConversionTests.swift) and [the CPU and API timings](performance.md#swift-image-conversion).
- **Upload stress.** Both 16 MiB budget runs met their workload thresholds on the simulator, with no dropped frames or errors. With the budget off, both Phase 2 peaks matched the same workloads on the Phase 1 scratch build in whole KiB. See [the measured peaks and threshold calculation](performance.md#apple-host-upload-stress).
- **Frame timing comparison accepted on the matched runs.** A separate fixed three-pair run used the same before and after binaries with the upload budget off. The Phase 2 medians for CPU p50, GPU p50 and GPU p95 exceeded the historical Phase 1 spread. All four contemporary Phase 1 medians also exceeded their historical ranges, and the cause of the drift remains undetermined. See [the matched measurements](performance.md#phase-2-frame-timing-comparison).

Backgrounding during a large upload still needs a manual test on a physical device.

### Production review follow-up, Phase 3

- **Rust and XCFramework.** Formatting passed. The locked offline all-feature workspace run and the separate reviewer run each passed 1,016 tests with one ignored test. The suites exercised first-tick opening, later activation settling and the simulated lock sequence, which opened no new epoch. The ignored ray timing test passed separately in release mode. The rebuilt release XCFramework passed all 12 link checks and the freshness check.
- **Swift and simulator smoke.** The macOS Swift package passed 51 tests. On the iPhone 18 Pro simulator (iOS 27.2, Xcode 27.2), the unmodified Phase 2 build passed 58 package tests and Phase 3 passed 60. Both passed all 22 demo self-test steps and two background and foreground cycles. `commitsAfterClose`, `commitsOutsideSections` and `createdAfterClose` were zero in both self-tests and final cycle records, and each build presented 60 frames in the final one-second interval after returning to the foreground. Both emitted the [known Thread Performance Checker warning](#known-warning).
- **Startup and resume.** The Phase 3 demo recorded 95, 103 and 122 ms from configuration to epoch open, device open and first present. The first live ticks after the two resume activations were 57.53 and 54.45 ms later. The separate Release S09 startup comparison used a Phase 2 build instrumented with the new marks. Phase 3's warm median first-open and first-present marks were 42 and 45 ms earlier. After reinstall on the simulator, Phase 3's median first-present mark was 97 ms earlier with prewarm enabled, and all four off/on pairs showed an earlier first present with prewarm. See [startup conditions and clock caveats](performance.md#phase-3-simulator-startup-comparison).
- **Simulator frame timing deviation accepted.** Six clean demo runs in three alternating pairs placed Phase 3's CPU p50, CPU p95 and GPU p50 medians within both Phase 2 ranges. GPU p95 was 514 µs, above the historical range of 376–480 µs and the matched baseline range of 459–509 µs. The unmodified baseline also showed drift from its historical range. GPU p95 rose in all three pairs and missed the criterion. The project accepted the miss as a Phase 3 deviation. Fixed-scene diagnostics left the cause unresolved. See [the paired frame timings](performance.md#phase-3-frame-timing-comparison).

- **Physical iPhone prewarm comparison.** Six S09 launches on one iPhone 18 Pro (iOS 27.2.1) passed with zero lifecycle violations. In the two later pairs, first present came 4.05 and 18.80 ms earlier from process start with prewarm on. The first pair included the sole first-after-install launch and a provisional process-start observation. Steady GPU p95 rose by a paired median of 5 µs. Prewarm remains enabled by default. See [the iPhone timings and limits](performance.md#phase-3-iphone-prewarm-comparison).

A physical lock test with the Phase 3 build and repeated cold-launch measurements to inform the validation and metallib decisions remain pending.

#### Production review follow-up, Phase 3 package smoke

The Swift and benchmark work package passed 51 macOS tests, 60 iOS simulator tests and five benchmark clock tests. The simulator reported the [known Thread Performance Checker warning](#known-warning).

On the iPhone 18 Pro simulator the demo passed all 22 self-test steps. Its first-opened, device-open and first-present marks were 107, 116 and 136 ms after configuration. Two background and foreground cycles left `commitsAfterClose`, `commitsOutsideSections` and `createdAfterClose` at zero. First live ticks followed the logged activations by 54.39 and 62.32 ms.

A Release S09 startup smoke record reported 80, 634 and 1,036 ms for the three configure-relative marks. Its first observed frame was frame 2, so the process-start first-present metric was provisional. A separate record that observed frame 1 reported host marks of 75, 83 and 96 ms, and a first present 336.84 ms from process start. These work-package runs checked telemetry and lifecycle behaviour ahead of the integrated startup comparison. See [the startup clocks and historical investigation](performance.md#apple-host-startup).

### Production review follow-up, Phase 4

- **Integrated Rust and Metal.** Formatting passed. The locked all-feature workspace run passed 1,024 tests with one ignored. The initial reviewer run could not access a Metal adapter in its sandbox. The reviewer selection passed on the host with `W3D_REQUIRE_GPU=1` (1,022 tests, one ignored). The workspace run includes the viewer regression in two example targets. The ignored ray timing test passed separately in release. The integrated glTF regression suite passed all 30 cases in both debug and release, and the headless Metal viewer rerun reported one GPU mesh for two nodes with distinct transforms. The 100-node allocator test met both approved limits, with 29,083,415 bytes peak and 10,574,512 bytes retained. See [the allocator and load-time measurements](performance.md#shared-gltf-geometry).
- **Integrated Swift and simulator smoke.** The rebuilt `dist-naga-z` XCFramework passed the freshness check and all 12 link checks. The macOS Swift package passed 51 tests. Both simulator builds passed 60 package tests and completed two background and foreground cycles. Both smoke self-tests and all six paired self-tests passed 22 steps, with order-independent transparency skipped on the simulator. `commitsAfterClose`, `commitsOutsideSections` and `createdAfterClose` were zero in all self-tests and both final cycle snapshots. The final self-test scene matched across all eight launches (13 draw calls, 84 instances, 11,586 triangles, 4× MSAA, zero queued errors and dropped frames). Both smoke runs recorded 60 presentations in the final one-second interval after foregrounding.
- **Simulator GPU p95 deviation accepted.** The paired final GPU p95 median rose from 520 to 541 µs. The three final pairs all rose, while an earlier checkpoint after tiled lighting was disabled improved in each pair. See [the paired measurements, build provenance and limits](performance.md#phase-4-frame-timing-comparison).

#### Phase 4 glTF package checks

- **Loader and scene.** On macOS, the `engine-core` glTF debug and release runs each passed 190 unit tests, 30 glTF integration tests and six doctests, with one existing ignored test. The integration cases check that 100 instances fit the byte budget for one primitive, that the primitive limit still counts instances, that distinct geometry counts separately, and that two nodes share the mesh allocation while retaining distinct transforms. Three scene tests passed, including retention of the original `Arc` and equivalent validation for `add_mesh` and `add_shared_mesh`. See [the loader regression tests](../crates/engine-core/tests/gltf_malformed.rs) and [the scene tests](../crates/engine-render/src/scene/meshes.rs).
- **Mesh viewer.** The `--features gltf` build and Rust 1.87 checks passed. The headless Metal regression rendered two nodes with different transforms and the same `MeshHandle`. The scene and `renderer().resource_counts().meshes` each reported one mesh. See [the viewer regression](../examples/mesh-viewer/scene.rs).
- **Measurements.** The 100-node allocator test met the whole-loader peak and retained-byte thresholds. The median paired load-time change for the 100 000-triangle model was +0.010 ms. See [the allocation and timing measurements](performance.md#shared-gltf-geometry).

## Continuous integration

The workflow runs on `main`. The runs described here used Rust 1.87.0 for the MSRV job. See [the CI workflow](../.github/workflows/ci.yml) for the current checks. Format, Clippy, tests on macOS and Ubuntu, release builds on macOS and Ubuntu, rustdoc with warnings as errors, the platform-independent checks (Linux and `wasm32-unknown-unknown` for `engine-core`), the iOS device and simulator builds of the static library, `MSRV (Rust 1.87)` on both macOS and Ubuntu, and all four `cargo-deny` checks (`advisories`, `bans`, `licenses`, `sources`) passed. The separate GPU job passes on the hosted macOS runner with `W3D_REQUIRE_GPU=1`, so the GPU tests run there on Metal rather than skipping. On Ubuntu the GPU tests skip themselves when the runner has no adapter; whether one was present was not determined, so that job is not evidence of rendering on Linux.

For the 0.1.1 change (`dba8954`), Format, Clippy, Rustdoc, both `cargo-deny` legs, tests and release builds on Ubuntu, `MSRV (Rust 1.87)` on Ubuntu, the macOS release build, the platform-independent checks and the Apple-target builds passed. The run was then cancelled to save GitHub Actions quota, so `Tests` on macOS, `GPU tests (Metal)` and `MSRV (Rust 1.87)` on macOS did not finish there; the same checks were run locally (see [Re-run with the vendored `wgpu-hal` fix (0.1.1)](#re-run-with-the-vendored-wgpu-hal-fix-011)). Later commits are not checked by CI until the quota allows it.

Earlier runs reported `RUSTSEC-2026-0192` (`ttf-parser` 0.25.1 via `winit`'s default `wayland-csd-adwaita` feature in `examples`); switching `winit` to `wayland-csd-adwaita-notitle` removed `ttf-parser` from the dependency graph and resolved that advisory without adding an ignore rule.

## Known warning

Under `xcodebuild test` on the simulator, Xcode's Thread Performance Checker prints one priority-inversion warning for the render thread while it is idle. The render thread runs at user-interactive quality of service and parks on a semaphore between frames; the checker cannot see which thread will signal a semaphore and reports the wait. The only thread that wakes the render thread is the UI thread, and the UI thread never waits on the render thread, so no inversion exists. The warning is left visible rather than suppressed.

## Not run

- A system-generated memory warning: only the `EngineHost.memoryWarning()` API path was exercised.
- Real device loss: only simulated, on macOS.
- iPad.
- iOS versions below 27, although the binaries target iOS 15.0.
- The x86_64 simulator slice at run time.
- Intel Macs.
- Linux, Windows, Android and Web at run time.
- Rust 1.87.0 on Linux beyond `cargo check`.
- Manual background/foreground, lock/unlock and rotation sessions on the physical device after the API changes (the automated self-test and continuous run were re-run).
