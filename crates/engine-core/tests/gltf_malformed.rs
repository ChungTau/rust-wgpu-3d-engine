//! Malformed glTF documents: each one is an error, never a panic and never a silent `Ok`.
//!
//! Malformed cases are textual mutations of one valid embedded `.gltf` template, so the bytes are
//! the same on every run. Run in both profiles: the release build has `debug_assert!` and overflow
//! checks off, which shows that the result does not depend on the `gltf` crate's debug
//! assertions.
//!
//! ```text
//! cargo test -p engine-core --features gltf --test gltf_malformed --locked --offline
//! cargo test -p engine-core --features gltf --test gltf_malformed --locked --offline --release
//! ```
#![cfg(feature = "gltf")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::time::{Duration, Instant};

use engine_core::{AssetError, GltfLimits, GltfLoader, GltfResourceLimits, ModelData, ModelLoader};

/// A quad with `POSITION`, `NORMAL`, `TANGENT`, `TEXCOORD_0`, `COLOR_0` and `u16` indices, two
/// nodes and one scene. Each attribute view is 64 bytes (room for four `VEC4` floats) and the
/// index view 24 bytes, so a mutation that widens an element still passes the range checks and
/// reaches the semantic ones.
const TEMPLATE: &str = r#"{
  "asset": {"version": "2.0"},
  "scene": 0,
  "scenes": [{"nodes": [0]}],
  "nodes": [
    {"name": "parent", "translation": [10, 0, 0], "children": [1]},
    {"name": "child", "mesh": 0, "scale": [2, 2, 2]}
  ],
  "meshes": [{"name": "quad", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TANGENT": 2, "TEXCOORD_0": 3, "COLOR_0": 4}, "indices": 5}]}],
  "buffers": [{"byteLength": 344, "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAACAPwAAgD8AAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAACAPwAAAAAAAAAAAACAPwAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAIA/AACAPwAAAAAAAAAAAACAPwAAgD8AAAAAAAAAAAAAgD8AAIA/AAAAAAAAAAAAAIA/AAAAAAAAgD8AAIA/AACAPwAAgD8AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgD8AAAA/AACAPgAAgD8AAIA/AAAAPwAAgD4AAIA/AACAPwAAAD8AAIA+AACAPwAAgD8AAAA/AACAPgAAgD8AAAEAAgAAAAIAAwAAAAAAAAAAAAAAAAA="}],
  "bufferViews": [
    {"buffer": 0, "byteOffset": 0, "byteLength": 64},
    {"buffer": 0, "byteOffset": 64, "byteLength": 64},
    {"buffer": 0, "byteOffset": 128, "byteLength": 64},
    {"buffer": 0, "byteOffset": 192, "byteLength": 64},
    {"buffer": 0, "byteOffset": 256, "byteLength": 64},
    {"buffer": 0, "byteOffset": 320, "byteLength": 24}
  ],
  "accessors": [
    {"name": "POSITION", "type": "VEC3", "componentType": 5126, "count": 4, "bufferView": 0, "min": [0, 0, 0], "max": [1, 1, 0]},
    {"name": "NORMAL", "type": "VEC3", "componentType": 5126, "count": 4, "bufferView": 1},
    {"name": "TANGENT", "type": "VEC4", "componentType": 5126, "count": 4, "bufferView": 2},
    {"name": "TEXCOORD_0", "type": "VEC2", "componentType": 5126, "count": 4, "bufferView": 3},
    {"name": "COLOR_0", "type": "VEC4", "componentType": 5126, "count": 4, "bufferView": 4},
    {"name": "indices", "type": "SCALAR", "componentType": 5123, "count": 6, "bufferView": 5}
  ]
}"#;

/// The bytes one instance of the template's primitive is counted at by [`GltfLimits`]: four
/// vertices of the standard layout with a tangent (48 + 16 bytes) and six 4-byte indices.
const QUAD_ESTIMATE: u64 = 4 * (48 + 16) + 6 * 4;

/// The template with each `(from, to)` applied. Every `from` must occur exactly once, so a
/// stale needle fails the test instead of silently testing the valid template.
fn mutate(replacements: &[(&str, &str)]) -> String {
    let mut document = TEMPLATE.to_owned();
    for &(from, to) in replacements {
        let found = document.matches(from).count();
        assert_eq!(found, 1, "needle {from:?} occurs {found} times");
        document = document.replacen(from, to, 1);
    }
    document
}

/// Loads `document` with `limits` and turns a panic into a test failure that names the case.
fn load(name: &str, document: &str, limits: &GltfLimits) -> Result<ModelData, AssetError> {
    match catch_unwind(AssertUnwindSafe(|| {
        GltfLoader.load_with_limits(document.as_bytes(), limits)
    })) {
        Ok(result) => result,
        Err(_) => panic!("{name}: the loader panicked"),
    }
}

/// Asserts that `document` is `AssetError::Parse` with a message containing `expected`.
fn assert_parse_error(name: &str, document: &str, expected: &str) {
    match load(name, document, &GltfLimits::DEFAULT) {
        Err(AssetError::Parse(message)) => assert!(
            message.contains(expected),
            "{name}: the error does not mention {expected:?}: {message}"
        ),
        Err(other) => panic!("{name}: expected a parse error, got {other:?}"),
        Ok(model) => panic!(
            "{name}: expected a parse error, got a model with {} primitives",
            model.primitives.len()
        ),
    }
}

#[test]
fn the_template_loads() {
    let model = load("template", TEMPLATE, &GltfLimits::DEFAULT).unwrap();
    assert_eq!(model.primitives.len(), 1);
    let mesh = &model.primitives[0].mesh;
    assert_eq!(mesh.vertex_count, 4);
    assert_eq!(mesh.element_count(), 6);
    assert!(mesh.validate().is_ok());
    // The same document through `ModelLoader::load`, which uses the default limits.
    assert_eq!(
        GltfLoader
            .load(TEMPLATE.as_bytes())
            .unwrap()
            .primitives
            .len(),
        1
    );
    assert_eq!(GltfLimits::default(), GltfLimits::DEFAULT);
    assert_eq!(GltfLimits::DEFAULT.max_mesh_bytes, 512 << 20);
    assert_eq!(GltfLimits::DEFAULT.max_primitives, 65_536);
}

/// One `#[test]` per case, so a failure names its case.
macro_rules! parse_error_cases {
    ($($name:ident: [$(($from:expr, $to:expr $(,)?)),* $(,)?] => $expected:expr;)*) => {$(
        #[test]
        fn $name() {
            let document = mutate(&[$(($from, $to)),*]);
            assert_parse_error(stringify!($name), &document, $expected);
        }
    )*};
}

parse_error_cases! {
    // H1: accessor semantics. Each of these panicked in debug builds (count 0: a subtraction
    // overflow; a type mismatch: a debug assertion) or hit `unreachable!` in the `gltf` reader,
    // and in release builds loaded garbage or panicked.
    position_count_zero: [(
        r#""POSITION", "type": "VEC3", "componentType": 5126, "count": 4"#,
        r#""POSITION", "type": "VEC3", "componentType": 5126, "count": 0"#,
    )] => "POSITION accessor 0: count is 0";
    position_ubyte: [(
        r#""POSITION", "type": "VEC3", "componentType": 5126"#,
        r#""POSITION", "type": "VEC3", "componentType": 5121"#,
    )] => "POSITION accessor 0: component type";
    // `min` and `max` keep three elements: with two, gltf-json rejects the file first.
    position_vec2: [(r#""POSITION", "type": "VEC3""#, r#""POSITION", "type": "VEC2""#)]
        => "POSITION accessor 0: type";
    normal_vec2: [(r#""NORMAL", "type": "VEC3""#, r#""NORMAL", "type": "VEC2""#)]
        => "NORMAL accessor 1: type";
    normal_count_zero: [(
        r#""NORMAL", "type": "VEC3", "componentType": 5126, "count": 4"#,
        r#""NORMAL", "type": "VEC3", "componentType": 5126, "count": 0"#,
    )] => "NORMAL accessor 1: count is 0";
    tangent_vec3: [(r#""TANGENT", "type": "VEC4""#, r#""TANGENT", "type": "VEC3""#)]
        => "TANGENT accessor 2: type";
    texcoord_vec3: [(r#""TEXCOORD_0", "type": "VEC2""#, r#""TEXCOORD_0", "type": "VEC3""#)]
        => "TEXCOORD_0 accessor 3: type";
    texcoord_u32: [(
        r#""TEXCOORD_0", "type": "VEC2", "componentType": 5126"#,
        r#""TEXCOORD_0", "type": "VEC2", "componentType": 5125"#,
    )] => "TEXCOORD_0 accessor 3: component type";
    color_scalar: [(r#""COLOR_0", "type": "VEC4""#, r#""COLOR_0", "type": "SCALAR""#)]
        => "COLOR_0 accessor 4: type";
    // `unreachable!` in the `gltf` index reader, in release builds too.
    indices_float: [(
        r#""indices", "type": "SCALAR", "componentType": 5123"#,
        r#""indices", "type": "SCALAR", "componentType": 5126"#,
    )] => "indices accessor 5: component type";
    indices_signed: [(
        r#""indices", "type": "SCALAR", "componentType": 5123"#,
        r#""indices", "type": "SCALAR", "componentType": 5122"#,
    )] => "indices accessor 5: component type";
    indices_vec2: [(r#""indices", "type": "SCALAR""#, r#""indices", "type": "VEC2""#)]
        => "indices accessor 5: type";
    indices_count_zero: [(
        r#""indices", "type": "SCALAR", "componentType": 5123, "count": 6"#,
        r#""indices", "type": "SCALAR", "componentType": 5123, "count": 0"#,
    )] => "indices accessor 5: count is 0";
    stride_too_small: [(
        r#""byteOffset": 0, "byteLength": 64"#,
        r#""byteOffset": 0, "byteLength": 64, "byteStride": 4"#,
    )] => "POSITION accessor 0: byte stride 4";
    // A sparse block of count 0 (gltf-json accepts it): `count - 1` overflowed in debug builds.
    sparse_count_zero: [(
        r#""bufferView": 0, "min""#,
        r#""bufferView": 0, "sparse": {"count": 0, "indices": {"bufferView": 5, "componentType": 5123}, "values": {"bufferView": 0}}, "min""#,
    )] => "POSITION accessor 0: sparse count 0";
    sparse_count_over_accessor: [(
        r#""bufferView": 0, "min""#,
        r#""bufferView": 0, "sparse": {"count": 5, "indices": {"bufferView": 5, "componentType": 5123}, "values": {"bufferView": 1}}, "min""#,
    )] => "POSITION accessor 0: sparse count 5";

    // M2: each node is reached at most once.
    // The mesh node listed twice as a root loaded as two primitives (two visits, two nodes).
    roots_listed_twice: [(r#""scenes": [{"nodes": [0]}]"#, r#""scenes": [{"nodes": [1, 1]}]"#)]
        => "node 1 is reached more than once";
    // A spare node outside the scene kept the old visit counter (more visits than nodes) quiet:
    // this loaded as two primitives.
    child_with_two_parents: [
        (r#""scenes": [{"nodes": [0]}]"#, r#""scenes": [{"nodes": [0, 2]}]"#),
        (
            r#"{"name": "child", "mesh": 0, "scale": [2, 2, 2]}"#,
            r#"{"name": "child", "mesh": 0, "scale": [2, 2, 2]}, {"name": "second parent", "children": [1]}, {"name": "spare"}"#,
        ),
    ] => "node 1 is reached more than once";
    // Caught before too, with another message.
    cycle_in_scene: [(
        r#"{"name": "child", "mesh": 0, "scale": [2, 2, 2]}"#,
        r#"{"name": "child", "mesh": 0, "scale": [2, 2, 2], "children": [0]}"#,
    )] => "node 0 is reached more than once";
    // Loaded as an empty model before.
    cycle_without_scene: [
        ("  \"scene\": 0,\n  \"scenes\": [{\"nodes\": [0]}],\n", ""),
        (
            r#"{"name": "child", "mesh": 0, "scale": [2, 2, 2]}"#,
            r#"{"name": "child", "mesh": 0, "scale": [2, 2, 2], "children": [0]}"#,
        ),
    ] => "nodes form a cycle with no root";
}

/// M2 and H6: a scene that lists the mesh node 200 times, padded with 200 empty nodes so the old
/// visit counter (more visits than nodes) never fired. It loaded as 200 copies of one mesh.
#[test]
fn two_hundred_roots() {
    let roots = vec!["1"; 200].join(", ");
    let spare = vec!["{}"; 200].join(", ");
    let document = mutate(&[
        (
            r#""scenes": [{"nodes": [0]}]"#,
            &format!(r#""scenes": [{{"nodes": [{roots}]}}]"#),
        ),
        (
            r#"{"name": "child", "mesh": 0, "scale": [2, 2, 2]}"#,
            &format!(r#"{{"name": "child", "mesh": 0, "scale": [2, 2, 2]}}, {spare}"#),
        ),
    ]);
    assert_parse_error(
        "two_hundred_roots",
        &document,
        "node 1 is reached more than once",
    );
}

/// The template geometry placed by independently translated nodes.
fn instanced_quad(mesh_indices: impl IntoIterator<Item = usize>) -> String {
    let nodes: Vec<_> = mesh_indices
        .into_iter()
        .enumerate()
        .map(|(i, mesh)| format!(r#"{{"mesh": {mesh}, "translation": [{i}, 0, 0]}}"#))
        .collect();
    let roots = (0..nodes.len())
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    mutate(&[
        (
            r#""scenes": [{"nodes": [0]}]"#,
            &format!(r#""scenes": [{{"nodes": [{roots}]}}]"#),
        ),
        (
            r#"{"name": "parent", "translation": [10, 0, 0], "children": [1]},
    {"name": "child", "mesh": 0, "scale": [2, 2, 2]}"#,
            &nodes.join(", "),
        ),
    ])
}

fn assert_unsupported(name: &str, result: Result<ModelData, AssetError>, expected: &str) {
    match result {
        Err(AssetError::Unsupported(message)) => assert!(
            message.contains(expected),
            "{name}: the error does not mention {expected:?}: {message}"
        ),
        Err(other) => panic!("{name}: expected Unsupported, got {other:?}"),
        Ok(model) => panic!(
            "{name}: expected Unsupported, got a model with {} primitives",
            model.primitives.len()
        ),
    }
}

#[test]
fn shared_instances_fit_one_mesh_byte_limit() {
    let document = instanced_quad([0; 100]);
    let fits = GltfLimits::DEFAULT.with_max_mesh_bytes(QUAD_ESTIMATE);
    assert_eq!(
        load("one mesh estimate", &document, &fits)
            .unwrap()
            .primitives
            .len(),
        100
    );
    let short = fits.with_max_mesh_bytes(QUAD_ESTIMATE - 1);
    assert_unsupported(
        "one byte short",
        load("one byte short", &document, &short),
        "GltfLimits::max_mesh_bytes",
    );
}

#[test]
fn instances_over_primitive_limit() {
    let document = instanced_quad([0; 100]);
    let fits = GltfLimits::DEFAULT.with_max_primitives(100);
    assert!(load("100 instances", &document, &fits).is_ok());
    let short = fits.with_max_primitives(99);
    assert_unsupported(
        "99 instances",
        load("99 instances", &document, &short),
        "GltfLimits::max_primitives",
    );
    assert!(load("unlimited", &document, &GltfLimits::UNLIMITED).is_ok());
}

#[test]
fn unique_geometry_over_limit() {
    const QUAD: &str = r#"{"attributes": {"POSITION": 0, "NORMAL": 1, "TANGENT": 2, "TEXCOORD_0": 3, "COLOR_0": 4}, "indices": 5}"#;
    let document = instanced_quad([0, 1, 0]).replace(
        &format!(r#"{{"name": "quad", "primitives": [{QUAD}]}}"#),
        &format!(r#"{{"primitives": [{QUAD}, {QUAD}]}}, {{"primitives": [{QUAD}]}}"#),
    );
    let fits = GltfLimits::DEFAULT.with_max_mesh_bytes(3 * QUAD_ESTIMATE);
    let model = load("three mesh primitive estimates", &document, &fits).unwrap();
    let meshes: Vec<_> = model.primitives.iter().map(|part| &part.mesh).collect();
    assert_eq!(meshes.len(), 5);
    assert!(!Arc::ptr_eq(meshes[0], meshes[1]));
    assert!(!Arc::ptr_eq(meshes[0], meshes[2]));
    assert!(Arc::ptr_eq(meshes[0], meshes[3]));
    assert!(Arc::ptr_eq(meshes[1], meshes[4]));

    let short = fits.with_max_mesh_bytes(3 * QUAD_ESTIMATE - 1);
    assert_unsupported(
        "one byte short across meshes and primitives",
        load(
            "one byte short across meshes and primitives",
            &document,
            &short,
        ),
        "GltfLimits::max_mesh_bytes",
    );
}

#[test]
fn instances_share_one_allocation() {
    let document = instanced_quad([0, 0]);
    let model = GltfLoader.load(document.as_bytes()).unwrap();
    let [first, second] = model.primitives.as_slice() else {
        panic!("expected two instances");
    };
    assert!(Arc::ptr_eq(&first.mesh, &second.mesh));
    assert_ne!(first.transform, second.transform);
    assert_eq!(
        second.bounds().min - first.bounds().min,
        engine_core::glam::Vec3::X
    );
}

/// Counts requested allocation sizes on the test thread during one synchronous load.
#[derive(Clone, Copy, Default)]
struct Allocations {
    live: usize,
    peak: usize,
}

thread_local! {
    static ALLOCATIONS: Cell<Option<Allocations>> = const { Cell::new(None) };
}

fn record_allocation(allocated: usize, freed: usize) {
    let _ = ALLOCATIONS.try_with(|count| {
        if let Some(mut allocations) = count.get() {
            allocations.live = allocations
                .live
                .saturating_sub(freed)
                .saturating_add(allocated);
            allocations.peak = allocations.peak.max(allocations.live);
            count.set(Some(allocations));
        }
    });
}

struct CountingAllocator;

// SAFETY: forwards the caller's arguments to System unchanged. Const thread-local
// bookkeeping requires no allocation.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: same allocation contract as System.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            record_allocation(layout.size(), 0);
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: same allocation contract as System.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            record_allocation(layout.size(), 0);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: each successful allocation above came from System.
        unsafe { System.dealloc(ptr, layout) };
        record_allocation(0, layout.size());
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: same reallocation contract as System.
        let ptr = unsafe { System.realloc(ptr, layout, size) };
        if !ptr.is_null() {
            record_allocation(size, layout.size());
        }
        ptr
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// A GLB with roughly 10 MiB of decoded point geometry and no other resources.
fn point_instances(node_count: usize) -> Vec<u8> {
    const POINTS: usize = 220_000;
    let nodes = vec![r#"{"mesh": 0}"#; node_count].join(",");
    let bin_len = POINTS * 12;
    let mut json = format!(
        r#"{{
    "asset": {{"version": "2.0"}},
    "nodes": [{nodes}],
    "meshes": [{{"primitives": [{{"mode": 0, "attributes": {{"POSITION": 0}}}}]}}],
    "buffers": [{{"byteLength": {bin_len}}}],
    "bufferViews": [{{"buffer": 0, "byteLength": {bin_len}}}],
    "accessors": [{{"type": "VEC3", "componentType": 5126, "count": {POINTS},
                    "bufferView": 0, "min": [0, 0, 0], "max": [0, 0, 0]}}]
}}"#
    )
    .into_bytes();
    json.resize(json.len().next_multiple_of(4), b' ');

    let total_len = 12 + 8 + json.len() + 8 + bin_len;
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2_u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(&json);
    glb.extend_from_slice(&(bin_len as u32).to_le_bytes());
    glb.extend_from_slice(b"BIN\0");
    glb.resize(total_len, 0);
    glb
}

fn measure_load(node_count: usize) -> (ModelData, Allocations) {
    let glb = point_instances(node_count);
    ALLOCATIONS.set(Some(Allocations::default()));
    let model = GltfLoader.load(&glb);
    let allocations = ALLOCATIONS.take().unwrap();
    (model.unwrap(), allocations)
}

#[test]
fn hundred_instances_allocate_less_than_two_mesh_loads() {
    let (single, one) = measure_load(1);
    let (instanced, hundred) = measure_load(100);
    assert_eq!(instanced.primitives.len(), 100);
    let mesh_bytes = single.primitives[0].mesh.vertex_data.len();
    eprintln!(
        "mesh: {mesh_bytes} B; one node: {} B peak, {} B retained; 100 nodes: {} B peak, {} B retained",
        one.peak, one.live, hundred.peak, hundred.live
    );

    // A single load itself uses temporary buffers during conversion.
    assert!(one.peak >= one.live && one.live >= mesh_bytes);
    assert!(hundred.peak >= hundred.live && hundred.live >= mesh_bytes);
    assert!(hundred.peak < 2 * one.peak);
    assert!(hundred.live < 2 * mesh_bytes);
}

/// H6: a `POSITION` accessor without a buffer view and a huge count decodes to zeros plus its
/// sparse values. 50 million positions are 2.4 GB in the standard layout, from a document of a
/// few hundred bytes. The default limit refuses it before anything is decoded.
#[test]
fn sparse_without_view_bomb() {
    let document = mutate(&[
        (
            r#""POSITION": 0, "NORMAL": 1, "TANGENT": 2, "TEXCOORD_0": 3, "COLOR_0": 4"#,
            r#""POSITION": 0"#,
        ),
        (
            r#""count": 4, "bufferView": 0, "min""#,
            r#""count": 50000000, "sparse": {"count": 1, "indices": {"bufferView": 5, "componentType": 5123}, "values": {"bufferView": 0}}, "min""#,
        ),
    ]);
    let start = Instant::now();
    let result = load("sparse_without_view_bomb", &document, &GltfLimits::DEFAULT);
    let elapsed = start.elapsed();
    assert_unsupported(
        "sparse_without_view_bomb",
        result,
        "GltfLimits::max_mesh_bytes",
    );
    assert!(
        elapsed < Duration::from_secs(1),
        "refusing took {elapsed:?}: the geometry was decoded"
    );
}

#[test]
fn glb_header_bounds() {
    let glb = point_instances(1);
    for length in [0, 11, 12, glb.len() as u32 - 1, glb.len() as u32 + 1] {
        let mut bytes = glb.clone();
        bytes[8..12].copy_from_slice(&length.to_le_bytes());
        assert!(
            matches!(GltfLoader.load(&bytes), Err(AssetError::Parse(_))),
            "declared length {length}"
        );
    }
    for end in 4..12 {
        assert!(
            matches!(GltfLoader.load(&glb[..end]), Err(AssetError::Parse(_))),
            "header prefix {end}"
        );
    }
}

parse_error_cases! {
    position_reference_out_of_bounds: [(r#""POSITION": 0"#, r#""POSITION": 6"#)]
        => "POSITION accessor 6 is out of bounds";
    unselected_position_reference_out_of_bounds: [
        (
            r#""indices": 5}]}],"#,
            r#""indices": 5}]}, {"primitives": [{"attributes": {"POSITION": 99}}]}],"#,
        ),
    ] => "mesh 1 primitive 0: POSITION accessor 99 is out of bounds";
    normal_count_mismatch: [
        (
            r#""NORMAL", "type": "VEC3", "componentType": 5126, "count": 4"#,
            r#""NORMAL", "type": "VEC3", "componentType": 5126, "count": 3"#,
        ),
    ] => "NORMAL accessor 1: count 3 does not match POSITION count 4";
    tangent_count_mismatch: [
        (
            r#""TANGENT", "type": "VEC4", "componentType": 5126, "count": 4"#,
            r#""TANGENT", "type": "VEC4", "componentType": 5126, "count": 3"#,
        ),
    ] => "TANGENT accessor 2: count 3 does not match POSITION count 4";
    texcoord_count_mismatch: [
        (
            r#""TEXCOORD_0", "type": "VEC2", "componentType": 5126, "count": 4"#,
            r#""TEXCOORD_0", "type": "VEC2", "componentType": 5126, "count": 3"#,
        ),
    ] => "TEXCOORD_0 accessor 3: count 3 does not match POSITION count 4";
    color_count_mismatch: [
        (
            r#""COLOR_0", "type": "VEC4", "componentType": 5126, "count": 4"#,
            r#""COLOR_0", "type": "VEC4", "componentType": 5126, "count": 3"#,
        ),
    ] => "COLOR_0 accessor 4: count 3 does not match POSITION count 4";
}

#[test]
fn oversized_sparse_attributes_are_rejected_before_collect_or_images() {
    for (attribute, index, shape) in [
        ("NORMAL", 1, "VEC3"),
        ("TANGENT", 2, "VEC4"),
        ("TEXCOORD_0", 3, "VEC2"),
        ("COLOR_0", 4, "VEC4"),
    ] {
        let from = format!(
            r#""name": "{attribute}", "type": "{shape}", "componentType": 5126, "count": 4, "bufferView": {index}"#
        );
        let to = format!(
            r#""name": "{attribute}", "type": "{shape}", "componentType": 5126, "count": 200000, "sparse": {{"count": 1, "indices": {{"bufferView": 5, "componentType": 5123}}, "values": {{"bufferView": {index}}}}}"#
        );
        // Accessing this referenced image would surface ExternalReference.
        let document = mutate(&[
            (&from, &to),
            (r#""indices": 5"#, r#""indices": 5, "material": 0"#),
            (
                r#""buffers": ["#,
                r#""images": [{"uri": "unused.png"}], "textures": [{"source": 0}], "materials": [{"normalTexture": {"index": 0}}], "buffers": ["#,
            ),
        ]);
        ALLOCATIONS.set(Some(Allocations::default()));
        let result = GltfLoader.load(document.as_bytes());
        let usage = ALLOCATIONS.take().unwrap();
        assert!(
            matches!(result, Err(AssetError::Parse(ref msg)) if msg.contains(&format!("{attribute} accessor {index}: count 200000"))),
            "{attribute}: {result:?}"
        );
        assert!(
            usage.peak < 1 << 20,
            "{attribute}: peak {} bytes",
            usage.peak
        );
    }
}

fn sparse_quad(encoded_indices: &str, component_type: u32, byte_length: usize) -> String {
    let sparse = format!(
        r#""bufferView": 0, "sparse": {{"count": 3, "indices": {{"bufferView": 6, "componentType": {component_type}}}, "values": {{"bufferView": 1}}}}, "min""#
    );
    mutate(&[
        (r#""bufferView": 0, "min""#, &sparse),
        (
            r#"{"buffer": 0, "byteOffset": 320, "byteLength": 24}"#,
            &format!(
                r#"{{"buffer": 0, "byteOffset": 320, "byteLength": 24}}, {{"buffer": 1, "byteLength": {byte_length}}}"#
            ),
        ),
        (
            r#"AAAAAAAAAAAAAAA="}],"#,
            &format!(
                r#"AAAAAAAAAAAAAAA="}}, {{"byteLength": {byte_length}, "uri": "data:{encoded_indices}"}}],"#
            ),
        ),
    ])
}

#[test]
fn sparse_indices_are_checked_before_decode() {
    for (encoding, index_type, byte_length, expected) in [
        ("AAEB", 5121, 3, "not strictly increasing"),
        ("AAACAAEA", 5123, 6, "not strictly increasing"),
        ("AAAAAAEAAAAEAAAA", 5125, 12, "outside accessor count 4"),
    ] {
        let document = sparse_quad(encoding, index_type, byte_length);
        assert_parse_error("sparse index", &document, expected);
    }
}

#[test]
fn sparse_positions_with_normalized_uv_and_color_load() {
    let document = sparse_quad("AAED", 5121, 3)
        .replace(
            r#""TEXCOORD_0", "type": "VEC2", "componentType": 5126"#,
            r#""TEXCOORD_0", "type": "VEC2", "componentType": 5121, "normalized": true"#,
        )
        .replace(
            r#""COLOR_0", "type": "VEC4", "componentType": 5126"#,
            r#""COLOR_0", "type": "VEC4", "componentType": 5123, "normalized": true"#,
        );
    let model = load("valid sparse", &document, &GltfLimits::DEFAULT).unwrap();
    let mesh = &model.primitives[0].mesh;
    let positions: Vec<[f32; 3]> = mesh
        .read_attribute(engine_core::VertexSemantic::Position)
        .unwrap()
        .collect();
    assert_eq!(
        positions,
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ]
    );
    let uv: Vec<[f32; 2]> = mesh
        .read_attribute(engine_core::VertexSemantic::TexCoord(0))
        .unwrap()
        .collect();
    let colors: Vec<[f32; 4]> = mesh
        .read_attribute(engine_core::VertexSemantic::Color(0))
        .unwrap()
        .collect();
    let expected_uv = [
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        [128.0 / 255.0, 63.0 / 255.0],
    ];
    let expected_colors = [
        [0.0, 16256.0 / 65535.0, 0.0, 16128.0 / 65535.0],
        [0.0, 16000.0 / 65535.0, 0.0, 16256.0 / 65535.0],
        [0.0, 16256.0 / 65535.0, 0.0, 16128.0 / 65535.0],
        [0.0, 16000.0 / 65535.0, 0.0, 16256.0 / 65535.0],
    ];
    assert!(
        uv.iter()
            .flatten()
            .zip(expected_uv.iter().flatten())
            .all(|(actual, expected)| (actual - expected).abs() <= f32::EPSILON)
    );
    assert!(
        colors
            .iter()
            .flatten()
            .zip(expected_colors.iter().flatten())
            .all(|(actual, expected)| (actual - expected).abs() <= f32::EPSILON)
    );
    assert_eq!(uv.len(), expected_uv.len());
    assert_eq!(colors.len(), expected_colors.len());
}

#[test]
fn topology_expansion_obeys_renderer_element_capacity() {
    for mode in [2, 6] {
        let document = mutate(&[
            (
                r#""attributes": {"POSITION": 0, "NORMAL": 1, "TANGENT": 2, "TEXCOORD_0": 3, "COLOR_0": 4}, "indices": 5"#,
                &format!(r#""attributes": {{"POSITION": 0}}, "mode": {mode}"#),
            ),
            (
                r#""count": 4, "bufferView": 0, "min""#,
                r#""count": 4294967295, "sparse": {"count": 1, "indices": {"bufferView": 5, "componentType": 5123}, "values": {"bufferView": 0}}, "min""#,
            ),
        ]);
        assert_unsupported(
            "element capacity",
            load("element capacity", &document, &GltfLimits::UNLIMITED),
            "renderer's element count",
        );
    }
}

#[test]
fn flat_normals_do_not_bypass_source_geometry_admission() {
    let geometry = (
        r#""attributes": {"POSITION": 0, "NORMAL": 1, "TANGENT": 2, "TEXCOORD_0": 3, "COLOR_0": 4}, "indices": 5"#,
        r#""attributes": {"POSITION": 0}, "indices": 5"#,
    );
    let document = mutate(&[
        geometry,
        (
            r#""count": 4, "bufferView": 0, "min""#,
            r#""count": 12000000, "sparse": {"count": 1, "indices": {"bufferView": 5, "componentType": 5123}, "values": {"bufferView": 0}}, "min""#,
        ),
    ]);
    assert_unsupported(
        "large source with only six drawn corners",
        load("large source", &document, &GltfLimits::DEFAULT),
        "GltfLimits::max_mesh_bytes",
    );
    let document = mutate(&[
        geometry,
        (
            r#""count": 6, "bufferView": 5"#,
            r#""count": 150000000, "sparse": {"count": 1, "indices": {"bufferView": 5, "componentType": 5123}, "values": {"bufferView": 5}}"#,
        ),
    ]);
    assert_unsupported(
        "large sparse index stream",
        load("large indices", &document, &GltfLimits::DEFAULT),
        "GltfLimits::max_mesh_bytes",
    );
}

#[test]
fn flat_normals_reject_bad_source_indices_and_partial_faces() {
    let geometry = (
        r#""attributes": {"POSITION": 0, "NORMAL": 1, "TANGENT": 2, "TEXCOORD_0": 3, "COLOR_0": 4}, "indices": 5"#,
        r#""attributes": {"POSITION": 0}, "indices": 5"#,
    );
    let partial_face = mutate(&[
        geometry,
        (
            r#""count": 6, "bufferView": 5"#,
            r#""count": 5, "bufferView": 5"#,
        ),
    ]);
    let bad_index = mutate(&[
        geometry,
        (
            r#""count": 4, "bufferView": 0, "min""#,
            r#""count": 3, "bufferView": 0, "min""#,
        ),
    ]);
    for document in [partial_face, bad_index] {
        assert!(matches!(
            load("malformed flat mesh", &document, &GltfLimits::DEFAULT),
            Err(AssetError::Mesh(_))
        ));
    }
}

#[test]
fn input_limit_applies_before_parsing() {
    let mut resources = GltfResourceLimits::default();
    resources.max_input_bytes = (TEMPLATE.len() - 1) as u64;
    assert_unsupported(
        "input limit",
        GltfLoader.load_with_resource_limits(TEMPLATE.as_bytes(), &GltfLimits::DEFAULT, &resources),
        "max_input_bytes",
    );
    assert_unsupported(
        "input limit before header",
        GltfLoader.load_with_resource_limits(b"glTF", &GltfLimits::DEFAULT, &{
            let mut limits = resources;
            limits.max_input_bytes = 3;
            limits
        }),
        "max_input_bytes",
    );
    resources.max_input_bytes += 1;
    GltfLoader
        .load_with_resource_limits(TEMPLATE.as_bytes(), &GltfLimits::DEFAULT, &resources)
        .unwrap();
}

#[test]
fn buffer_limit_charges_each_inline_payload() {
    let document = mutate(&[(
        r#"AAAAAAAAAAAAAAA="}],"#,
        r#"AAAAAAAAAAAAAAA="}, {"byteLength": 3, "uri": "data:AAAA"}],"#,
    )]);
    let mut resources = GltfResourceLimits::UNLIMITED;
    resources.max_buffer_bytes = 346;
    assert_unsupported(
        "cumulative buffers",
        GltfLoader.load_with_resource_limits(document.as_bytes(), &GltfLimits::DEFAULT, &resources),
        "max_buffer_bytes",
    );
    resources.max_buffer_bytes = 347;
    GltfLoader
        .load_with_resource_limits(document.as_bytes(), &GltfLimits::DEFAULT, &resources)
        .unwrap();
}

#[test]
fn bin_budget_rejects_before_copying() {
    let glb = point_instances(1);
    let mut resources = GltfResourceLimits::UNLIMITED;
    resources.max_buffer_bytes = 1 << 20;
    ALLOCATIONS.set(Some(Allocations::default()));
    let result = GltfLoader.load_with_resource_limits(&glb, &GltfLimits::DEFAULT, &resources);
    let usage = ALLOCATIONS.take().unwrap();
    assert_unsupported("BIN budget", result, "max_buffer_bytes");
    assert!(usage.peak < 64 << 10, "peak {} bytes", usage.peak);
}

#[test]
fn views_respect_declared_bytes_and_short_payload_is_rejected() {
    let view_in_padding = br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":3,"uri":"data:AAAAAA=="}],"bufferViews":[{"buffer":0,"byteOffset":2,"byteLength":2}]}"#;
    let short_payload =
        br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":4,"uri":"data:AAAA"}]}"#;
    for (bytes, expected) in [
        (view_in_padding.as_slice(), "buffer view 0"),
        (short_payload.as_slice(), "has 3 bytes but declares 4"),
    ] {
        assert!(
            matches!(GltfLoader.load(bytes), Err(AssetError::Parse(ref msg)) if msg.contains(expected))
        );
    }
}

/// Random combinations of type, component type and count on the accessors the loader reads.
/// Unlike `mutated_documents_never_panic` in the unit tests (which mutates byte ranges and so
/// always stops in the range checks), these documents pass the range checks and reach the
/// semantic ones; the test asserts that many do.
#[test]
fn semantic_mutations_never_panic() {
    const ACCESSORS: [(&str, &str, &str, &str); 6] = [
        ("POSITION", "VEC3", "5126", "4"),
        ("NORMAL", "VEC3", "5126", "4"),
        ("TANGENT", "VEC4", "5126", "4"),
        ("TEXCOORD_0", "VEC2", "5126", "4"),
        ("COLOR_0", "VEC4", "5126", "4"),
        ("indices", "SCALAR", "5123", "6"),
    ];
    const TYPES: [&str; 4] = ["SCALAR", "VEC2", "VEC3", "VEC4"];
    const COMPONENT_TYPES: [&str; 6] = ["5120", "5121", "5122", "5123", "5125", "5126"];
    const COUNTS: [&str; 5] = ["0", "1", "3", "4", "6"];

    // A fixed-seed linear congruential generator: the same documents every run.
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = move |n: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize % n
    };
    let (mut semantic, mut ok, mut other) = (0, 0, 0);
    for case in 0..400 {
        // One or two accessors, each with one field changed.
        let mut replacements = Vec::new();
        let first = next(ACCESSORS.len());
        let second = (first + 1 + next(ACCESSORS.len() - 1)) % ACCESSORS.len();
        let targets = if next(2) == 0 {
            vec![first]
        } else {
            vec![first, second]
        };
        for target in targets {
            let (name, ty, component, count) = ACCESSORS[target];
            let (mut ty, mut component, mut count) = (ty, component, count);
            match next(3) {
                0 => ty = TYPES[next(TYPES.len())],
                1 => component = COMPONENT_TYPES[next(COMPONENT_TYPES.len())],
                _ => count = COUNTS[next(COUNTS.len())],
            }
            let header = |ty: &str, component: &str, count: &str| {
                format!(
                    r#""{name}", "type": "{ty}", "componentType": {component}, "count": {count}"#
                )
            };
            replacements.push((
                header(
                    ACCESSORS[target].1,
                    ACCESSORS[target].2,
                    ACCESSORS[target].3,
                ),
                header(ty, component, count),
            ));
        }
        let pairs: Vec<(&str, &str)> = replacements
            .iter()
            .map(|(from, to)| (from.as_str(), to.as_str()))
            .collect();
        let document = mutate(&pairs);
        match load(&format!("case {case}"), &document, &GltfLimits::DEFAULT) {
            Ok(_) => ok += 1,
            Err(AssetError::Parse(message)) if message.contains("mesh 0 primitive 0: ") => {
                semantic += 1
            }
            Err(_) => other += 1,
        }
    }
    // Measured: 241 semantic errors, 83 loads (a change the specification allows) and 76 other
    // errors (gltf-json, range checks, attribute counts) of 400.
    assert!(
        semantic >= 150,
        "only {semantic} of 400 documents reached the semantic checks ({ok} loaded, {other} other errors)"
    );
}
