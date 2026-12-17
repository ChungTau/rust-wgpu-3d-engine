//! Malformed glTF documents: each one is an error, never a panic and never a silent `Ok`.
//!
//! Every case is a textual mutation of one valid embedded `.gltf` template, so the bytes are the
//! same on every run. Run in both profiles: the release build has `debug_assert!` and overflow
//! checks off, which shows that the result does not depend on the `gltf` crate's debug
//! assertions.
//!
//! ```text
//! cargo test -p engine-core --features gltf --test gltf_malformed --locked --offline
//! cargo test -p engine-core --features gltf --test gltf_malformed --locked --offline --release
//! ```
#![cfg(feature = "gltf")]

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::{Duration, Instant};

use engine_core::{AssetError, GltfLimits, GltfLoader, MeshError, ModelData, ModelLoader};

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

/// Five nodes that share the mesh: valid glTF, and one converted primitive per node.
fn five_instances() -> String {
    mutate(&[
        (
            r#""scenes": [{"nodes": [0]}]"#,
            r#""scenes": [{"nodes": [2, 3, 4, 5, 6]}]"#,
        ),
        (
            r#"{"name": "child", "mesh": 0, "scale": [2, 2, 2]}"#,
            r#"{"name": "child", "mesh": 0, "scale": [2, 2, 2]}, {"mesh": 0}, {"mesh": 0}, {"mesh": 0}, {"mesh": 0}, {"mesh": 0}"#,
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

/// H6: `GltfLimits` bounds the geometry of instances that share a mesh.
#[test]
fn instances_over_limit() {
    let document = five_instances();
    let model = GltfLoader.load(document.as_bytes()).unwrap();
    assert_eq!(model.primitives.len(), 5);

    // The estimate is exact at the boundary: five instances fit in five estimates.
    let fits = GltfLimits::DEFAULT.with_max_mesh_bytes(5 * QUAD_ESTIMATE);
    assert_eq!(
        load("five estimates", &document, &fits)
            .unwrap()
            .primitives
            .len(),
        5
    );
    let short = GltfLimits::DEFAULT.with_max_mesh_bytes(5 * QUAD_ESTIMATE - 1);
    assert_unsupported(
        "one byte short",
        load("one byte short", &document, &short),
        "GltfLimits::max_mesh_bytes",
    );
    let two_and_a_half = GltfLimits::DEFAULT.with_max_mesh_bytes(QUAD_ESTIMATE * 5 / 2);
    assert_unsupported(
        "2.5 instances",
        load("2.5 instances", &document, &two_and_a_half),
        "GltfLimits::max_mesh_bytes",
    );

    let four = GltfLimits::DEFAULT.with_max_primitives(4);
    assert_unsupported(
        "four primitives",
        load("four primitives", &document, &four),
        "GltfLimits::max_primitives",
    );
    let five = GltfLimits::DEFAULT.with_max_primitives(5);
    assert!(load("five primitives", &document, &five).is_ok());
    assert!(load("unlimited", &document, &GltfLimits::UNLIMITED).is_ok());
}

/// H6: a `POSITION` accessor without a buffer view and a huge count decodes to zeros plus its
/// sparse values. 50 million positions are 2.4 GB in the standard layout, from a document of a
/// few hundred bytes. The default limit refuses it before anything is decoded.
#[test]
fn sparse_without_view_bomb() {
    let document = mutate(&[(
        r#""count": 4, "bufferView": 0, "min""#,
        r#""count": 50000000, "sparse": {"count": 1, "indices": {"bufferView": 5, "componentType": 5123}, "values": {"bufferView": 0}}, "min""#,
    )]);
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

/// A count mismatch between attributes is caught by `MeshBuilder`, after the semantic checks.
#[test]
fn normal_count_mismatch() {
    let document = mutate(&[(
        r#""NORMAL", "type": "VEC3", "componentType": 5126, "count": 4"#,
        r#""NORMAL", "type": "VEC3", "componentType": 5126, "count": 3"#,
    )]);
    match load("normal_count_mismatch", &document, &GltfLimits::DEFAULT) {
        Err(AssetError::Mesh(MeshError::AttributeCountMismatch { .. })) => {}
        other => panic!("expected AttributeCountMismatch, got {other:?}"),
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
