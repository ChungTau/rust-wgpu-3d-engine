//! The ownership and invalid input test uses the C entry points. Its thread becomes the UI
//! thread, and its last step makes the host fail for good.
use std::ffi::c_char;
use std::ptr::{NonNull, null, null_mut};

use super::*;
use crate::registry::with_engine;
use crate::scene::counted;

mod static_unlit;

fn last_error() -> String {
    let mut buf = [0 as c_char; 512];
    // SAFETY: a writable buffer of its length.
    let len = unsafe { w3d_last_error_message(buf.as_mut_ptr(), buf.len()) };
    let bytes: Vec<u8> = buf[..len.min(511)].iter().map(|c| *c as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Asserts a status and that a failure left a message.
#[track_caller]
fn expect(status: W3DStatus, wanted: W3DStatus) {
    assert_eq!(status, wanted, "last error: {}", last_error());
    if wanted != W3D_STATUS_OK {
        assert!(!last_error().is_empty());
    }
}

fn engine() -> W3DEngine {
    let mut engine = 0;
    // SAFETY: a valid output.
    expect(
        unsafe { w3d_engine_create(null(), &mut engine) },
        W3D_STATUS_OK,
    );
    assert_ne!(engine, 0);
    engine
}

fn cube(engine: W3DEngine) -> W3DMesh {
    let mut mesh = 0;
    // SAFETY: no parameters; a valid output.
    let status =
        unsafe { w3d_mesh_create_primitive(engine, W3D_PRIMITIVE_CUBOID, null(), 0, &mut mesh) };
    expect(status, W3D_STATUS_OK);
    mesh
}

fn lit(engine: W3DEngine) -> W3DMaterial {
    let desc = material_desc(W3D_MATERIAL_KIND_LIT);
    let mut material = 0;
    // SAFETY: a valid description and output.
    expect(
        unsafe { w3d_material_create(engine, &desc, &mut material) },
        W3D_STATUS_OK,
    );
    material
}

fn material_desc(kind: u32) -> W3DMaterialDesc {
    W3DMaterialDesc {
        kind,
        blend: W3D_BLEND_MODE_OPAQUE,
        cull: W3D_CULL_MODE_BACK,
        buffer_count: 0,
        shader: 0,
        base_color: [1.0, 0.5, 0.25, 1.0],
        textures: [0; 4],
        buffers: [0; 4],
        params: null(),
        params_len: 0,
        disable_depth_test: 0,
        disable_depth_write: 0,
        reserved: [0; 6],
    }
}

const SHADER: &str = "
struct Globals { view_proj: mat4x4<f32>, pad: array<vec4<f32>, 12> };
@group(0) @binding(0) var<uniform> globals: Globals;
struct Params { color: vec4<f32> };
@group(1) @binding(0) var<uniform> params: Params;
@vertex fn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return globals.view_proj * vec4<f32>(position, 1.0);
}
@fragment fn fs_main() -> @location(0) vec4<f32> { return params.color; }
";

/// A custom shader that uses the prelude's globals, instance input and helpers.
const PRELUDE_BODY: &str = "
struct Params { color: vec4<f32> };
@group(1) @binding(0) var<uniform> params: Params;
struct Out { @builtin(position) clip: vec4<f32>, @location(0) tint: vec4<f32> };
@vertex fn vs_main(@location(0) position: vec3<f32>, instance: InstanceInput) -> Out {
    var out: Out;
    out.clip = frame.view_proj * instance_model(instance) * vec4<f32>(position, 1.0);
    out.tint = instance.tint;
    return out;
}
@fragment fn fs_main(in: Out) -> @location(0) vec4<f32> {
    return encode_output(params.color * in.tint);
}
";

#[test]
fn host_status_maps_startup_marks_to_whole_milliseconds() {
    use engine_ios::{Halt, Nanos, StartupMarks, State, Status};

    let status = Status {
        handle: 0,
        state: State::Opening,
        halt: Halt::None,
        presented: 0,
        surface_presented: 0,
        last_present: None,
        live: false,
        admitted: false,
        drawable_unavailable: false,
        frame_times: engine_ios::FrameTimes::default(),
        startup: StartupMarks::default(),
    };

    for (startup, expected) in [
        (StartupMarks::default(), (0, 0, 0)),
        (
            StartupMarks {
                opened: Some(Nanos(0)),
                device: Some(Nanos(999_999)),
                presented: None,
            },
            (1, 1, 0),
        ),
        (
            StartupMarks {
                opened: Some(Nanos::from_millis(1)),
                device: Some(Nanos(23_999_999)),
                presented: Some(Nanos::from_millis(65_534)),
            },
            (1, 23, 65_534),
        ),
        (
            StartupMarks {
                opened: Some(Nanos::from_millis(65_535)),
                device: Some(Nanos::from_millis(65_536)),
                presented: Some(Nanos(u64::MAX)),
            },
            (u16::MAX, u16::MAX, u16::MAX),
        ),
    ] {
        let out = crate::host::host_status_to_c(Status { startup, ..status });
        assert_eq!(
            (
                out.startup_opened_ms,
                out.startup_device_ms,
                out.startup_presented_ms
            ),
            expected,
            "{startup:?}"
        );
    }
}

#[test]
fn render_stats_maps_host_frame_times_in_microseconds() {
    let counters = engine_ios::SceneStats {
        prepass_draw_calls: 11,
        transparency_draw_calls: 19,
        ..engine_ios::SceneStats::default()
    };
    let times = engine_ios::FrameTimes {
        cpu_p50_us: 125,
        cpu_p95_us: 350,
        gpu_p50_us: 910,
        gpu_p95_us: u32::MAX,
    };
    assert_eq!(
        crate::engine::render_stats(counters, times),
        W3DRenderStats {
            prepass_draw_calls: 11,
            transparency_draw_calls: 19,
            frame_cpu_p50_us: 125,
            frame_cpu_p95_us: 350,
            frame_gpu_p50_us: 910,
            frame_gpu_p95_us: u32::MAX,
            ..W3DRenderStats::default()
        }
    );
}

#[test]
fn render_stats_reports_whole_kib_and_saturates() {
    let counters = engine_ios::SceneStats {
        upload_bytes_last_frame: 1 << 10,
        upload_bytes_peak_frame: (2 << 10) + 1023,
        deferred_bytes: 1023,
        deferred_bytes_peak: u64::MAX,
        ..engine_ios::SceneStats::default()
    };
    let stats = crate::engine::render_stats(counters, engine_ios::FrameTimes::default());
    assert_eq!(stats.upload_peak_kib, 2);
    assert_eq!(stats.deferred_kib, 0);
    assert_eq!(stats.deferred_peak_kib, u32::MAX);

    let counters = engine_ios::SceneStats {
        upload_bytes_peak_frame: (u64::from(u32::MAX) + 1) * 1024,
        deferred_bytes: u64::from(u32::MAX) * 1024 + 1023,
        deferred_bytes_peak: 3 * 1024,
        ..engine_ios::SceneStats::default()
    };
    let stats = crate::engine::render_stats(counters, engine_ios::FrameTimes::default());
    assert_eq!(stats.upload_peak_kib, u32::MAX);
    assert_eq!(stats.deferred_kib, u32::MAX);
    assert_eq!(stats.deferred_peak_kib, 3);
}

#[track_caller]
fn expect_queue_refusal(operation: &str, call: impl FnOnce() -> W3DStatus) {
    let (status, allocated) = counted(call);
    let message = last_error();
    assert_eq!(status, W3D_STATUS_REFUSED, "{operation}: {message}");
    assert!(message.contains("busy"), "{operation}: {message}");
    assert!(allocated < 4096, "{operation} allocated {allocated} bytes");
}

// The test host assigns a single UI thread for the whole process. Run these cases from the
// ownership test on that thread, while the queue holds the 2 MiB texture and its limit is 1 MiB.
fn check_full_queue_payload_calls(
    engine: W3DEngine,
    buffer: W3DBuffer,
    mesh: W3DMesh,
    node: W3DNode,
) {
    let dangling = NonNull::<u8>::dangling().as_ptr().cast_const();
    let instances = NonNull::<W3DInstance>::dangling().as_ptr().cast_const();
    let mut out = 123;
    // SAFETY: each call must reject on the already-full queue before inspecting the pointer.
    // The output handle is writable, and the update handles and their ranges are valid.
    unsafe {
        expect_queue_refusal("w3d_buffer_create", || {
            w3d_buffer_create(engine, dangling.cast(), 8192, &mut out)
        });
        expect_queue_refusal("w3d_buffer_update", || {
            w3d_buffer_update(engine, buffer, 0, dangling.cast(), 4)
        });
        expect_queue_refusal("w3d_mesh_update_vertices", || {
            w3d_mesh_update_vertices(engine, mesh, 0, dangling.cast(), 12)
        });
        expect_queue_refusal("w3d_node_set_instances", || {
            w3d_node_set_instances(engine, node, instances, 128)
        });
        expect_queue_refusal("w3d_node_set_immediates", || {
            w3d_node_set_immediates(engine, node, dangling.cast(), 16)
        });
        expect_queue_refusal("w3d_shader_create", || {
            w3d_shader_create(engine, null(), dangling.cast(), 8192, &mut out)
        });
        expect_queue_refusal("w3d_shader_create_with_msl_fragment", || {
            w3d_shader_create_with_msl_fragment(
                engine,
                null(),
                dangling.cast(),
                8192,
                dangling.cast(),
                8192,
                &mut out,
            )
        });
    }
    assert_eq!(out, 123, "refused creates did not write a handle");

    // SAFETY: the invalid handle or range prevents reading the dangling payload.
    unsafe {
        expect(
            w3d_buffer_update(engine, u64::MAX, 0, dangling.cast(), 4),
            W3D_STATUS_INVALID_HANDLE,
        );
        expect(
            w3d_mesh_update_vertices(engine, u64::MAX, 0, dangling.cast(), 12),
            W3D_STATUS_INVALID_HANDLE,
        );
        expect(
            w3d_node_set_instances(engine, u64::MAX, instances, 1),
            W3D_STATUS_INVALID_HANDLE,
        );
        expect(
            w3d_node_set_immediates(engine, u64::MAX, dangling.cast(), 4),
            W3D_STATUS_INVALID_HANDLE,
        );
        expect(
            w3d_buffer_update(engine, buffer, 32, dangling.cast(), 4),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_mesh_update_vertices(engine, mesh, 3, dangling.cast(), 12),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_mesh_update_vertices(engine, mesh, 0, dangling.cast(), 4),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_node_set_immediates(engine, node, dangling.cast(), 5),
            W3D_STATUS_INVALID_ARGUMENT,
        );
    }

    let off_thread = std::thread::spawn(move || {
        // SAFETY: this thread is rejected before reading any bytes.
        unsafe {
            w3d_buffer_update(
                engine,
                buffer,
                0,
                NonNull::<u8>::dangling().as_ptr().cast(),
                4,
            )
        }
    });
    assert_eq!(off_thread.join().unwrap(), W3D_STATUS_WRONG_THREAD);

    check_payload_content_errors(engine, node, true);

    // Leave room for either source on its own, while the pair still has to be refused.
    let source_len = 6 << 10;
    with_engine(engine, |engine| {
        let queued = engine.client.stats().queued_bytes;
        engine.client.set_queue_limit(queued + (8 << 10));
        assert!(engine.client.admits(source_len).is_ok());
        assert!(engine.client.admits(2 * source_len).is_err());
        Ok(())
    })
    .unwrap();
    // SAFETY: the combined lengths force a queue refusal before either pointer is read.
    expect_queue_refusal(
        "w3d_shader_create_with_msl_fragment (combined sizes)",
        || unsafe {
            w3d_shader_create_with_msl_fragment(
                engine,
                null(),
                dangling.cast(),
                source_len,
                dangling.cast(),
                source_len,
                &mut out,
            )
        },
    );
    assert_eq!(out, 123, "a refused create did not write a handle");
}

fn check_payload_content_errors(engine: W3DEngine, node: W3DNode, full: bool) {
    let bad_wgsl = b"fn broken(";
    let bad_utf8 = [0xffu8];
    let instance = W3DInstance {
        transform: [f32::NAN; 16],
        tint: [1.0; 4],
    };
    let expected = |status| if full { W3D_STATUS_REFUSED } else { status };
    let mut out = 0;
    // SAFETY: valid buffers of the given sizes and a writable output. The MSL text is rejected
    // as invalid UTF-8 before it can be registered or sent to the GPU.
    unsafe {
        expect(
            w3d_shader_create(
                engine,
                null(),
                bad_wgsl.as_ptr().cast(),
                bad_wgsl.len(),
                &mut out,
            ),
            expected(W3D_STATUS_SHADER_ERROR),
        );
        expect(
            w3d_shader_create(
                engine,
                null(),
                bad_utf8.as_ptr().cast(),
                bad_utf8.len(),
                &mut out,
            ),
            expected(W3D_STATUS_INVALID_ARGUMENT),
        );
        expect(
            w3d_shader_create_with_msl_fragment(
                engine,
                null(),
                SHADER.as_ptr().cast(),
                SHADER.len(),
                bad_utf8.as_ptr().cast(),
                bad_utf8.len(),
                &mut out,
            ),
            expected(W3D_STATUS_INVALID_ARGUMENT),
        );
        expect(
            w3d_node_set_instances(engine, node, &instance, 1),
            expected(W3D_STATUS_INVALID_ARGUMENT),
        );
    }
    assert_eq!(out, 0);
}

#[test]
fn every_entry_point_checks_ownership_input_and_thread() {
    // The library itself, any thread.
    assert_eq!(w3d_abi_version(), W3D_ABI_VERSION);
    // SAFETY: null with capacity 0 is allowed.
    let len = unsafe { w3d_version_string(null_mut(), 0) };
    assert_eq!(len, env!("CARGO_PKG_VERSION").len());
    let mut small = [0x55 as c_char; 3];
    // SAFETY: a writable buffer of its length.
    let full = unsafe { w3d_version_string(small.as_mut_ptr(), small.len()) };
    assert_eq!(full, len);
    assert_eq!(small[2], 0, "truncated and terminated");
    assert_eq!(last_error(), "", "no failure yet on this thread");
    assert!(w3d_host_now_ns() > 0);

    // The shader prelude: the renderer's own, copied as the version string is.
    let prelude = engine_render::shader::SHADER_PRELUDE;
    // SAFETY: null with capacity 0 is allowed.
    let len = unsafe { w3d_shader_prelude(null_mut(), 0) };
    assert_eq!(len, prelude.len());
    assert!(len > 0);
    let mut copy = vec![0x55 as c_char; len + 1];
    // SAFETY: a writable buffer of its length.
    assert_eq!(
        unsafe { w3d_shader_prelude(copy.as_mut_ptr(), copy.len()) },
        len
    );
    let bytes: Vec<u8> = copy[..len].iter().map(|c| *c as u8).collect();
    assert_eq!(String::from_utf8(bytes).unwrap(), prelude);
    assert_eq!(copy[len], 0, "terminated");

    // Engines: null outputs, bad configurations, zero and unknown handles.
    // SAFETY: null output (refused before any write).
    expect(
        unsafe { w3d_engine_create(null(), null_mut()) },
        W3D_STATUS_INVALID_ARGUMENT,
    );
    let bad = W3DEngineConfig {
        sample_count: 3,
        ..W3DEngineConfig::default()
    };
    let mut out = 0;
    // SAFETY: valid pointers.
    expect(
        unsafe { w3d_engine_create(&bad, &mut out) },
        W3D_STATUS_INVALID_ARGUMENT,
    );
    assert_eq!(out, 0, "outputs are written only on success");
    let a = engine();
    let b = engine();
    assert_ne!(a, b);
    static_unlit::check(a, b);
    expect(w3d_engine_request_frame(0), W3D_STATUS_INVALID_HANDLE);
    expect(
        w3d_engine_request_frame(a ^ 1 << 40),
        W3D_STATUS_INVALID_HANDLE,
    );
    expect(w3d_engine_request_frame(a), W3D_STATUS_OK);

    // Resources belong to their engine; stale ones are refused; kinds do not mix.
    let mesh = cube(a);
    let material = lit(a);
    let mut node = 0;
    // SAFETY: null transform (identity) and a valid output.
    let status = unsafe { w3d_node_create(a, mesh, material, null(), &mut node) };
    expect(status, W3D_STATUS_OK);
    // SAFETY: as above.
    let status = unsafe { w3d_node_create(b, mesh, material, null(), &mut out) };
    expect(status, W3D_STATUS_INVALID_HANDLE);
    // SAFETY: as above.
    let status = unsafe { w3d_node_create(a, material, mesh, null(), &mut out) };
    expect(status, W3D_STATUS_INVALID_HANDLE);
    expect(w3d_mesh_destroy(b, mesh), W3D_STATUS_INVALID_HANDLE);
    expect(w3d_node_destroy(a, 0), W3D_STATUS_INVALID_HANDLE);
    let other_mesh = cube(b);
    expect(w3d_mesh_destroy(a, other_mesh), W3D_STATUS_INVALID_HANDLE);
    expect(w3d_mesh_destroy(b, other_mesh), W3D_STATUS_OK);
    expect(w3d_mesh_destroy(b, other_mesh), W3D_STATUS_INVALID_HANDLE);

    // Null pointers and out-of-range enumerations.
    // SAFETY: nulls are refused before any read.
    unsafe {
        expect(
            w3d_node_set_transform(a, node, null()),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_node_set_tint(a, node, null()),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_mesh_create(a, null(), &mut out),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_mesh_create_primitive(a, 99, null(), 0, &mut out),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_mesh_create_primitive(a, W3D_PRIMITIVE_SPHERE, null(), 2, &mut out),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        let params = [1.0f32, 2.5];
        expect(
            w3d_mesh_create_primitive(a, W3D_PRIMITIVE_SPHERE, params.as_ptr(), 2, &mut out),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        let too_many = [1.0f32; 3];
        expect(
            w3d_mesh_create_primitive(a, W3D_PRIMITIVE_QUAD, too_many.as_ptr(), 3, &mut out),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_material_set_color(a, material, null()),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_camera_look_at(a, null(), null(), null()),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_engine_poll_error(a, null_mut(), 4, &mut 0),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(w3d_host_status(null_mut()), W3D_STATUS_INVALID_ARGUMENT);
    }
    expect(w3d_host_set_render_mode(0), W3D_STATUS_INVALID_ARGUMENT);
    expect(w3d_host_set_render_mode(3), W3D_STATUS_INVALID_ARGUMENT);
    expect(w3d_host_app_phase(3), W3D_STATUS_INVALID_ARGUMENT);
    expect(w3d_node_set_visible(a, node, 2), W3D_STATUS_OK);
    let mut desc = material_desc(7);
    // SAFETY: a valid description and output.
    unsafe {
        expect(
            w3d_material_create(a, &desc, &mut out),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        desc = material_desc(W3D_MATERIAL_KIND_LIT);
        desc.blend = 5;
        expect(
            w3d_material_create(a, &desc, &mut out),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        desc = material_desc(W3D_MATERIAL_KIND_LIT);
        desc.base_color[0] = f32::NAN;
        expect(
            w3d_material_create(a, &desc, &mut out),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        desc = material_desc(W3D_MATERIAL_KIND_LIT);
        desc.textures[1] = mesh;
        expect(
            w3d_material_create(a, &desc, &mut out),
            W3D_STATUS_INVALID_HANDLE,
        );
    }

    // Sizes: vertex data, textures, buffers, parameter blocks.
    let attribute = W3DVertexAttribute {
        semantic: W3D_VERTEX_SEMANTIC_POSITION,
        semantic_index: 0,
        format: W3D_VERTEX_FORMAT_FLOAT32X3,
        offset: 0,
        shader_location: 0,
    };
    let vertices = [0.0f32; 9];
    let mut mesh_desc = W3DMeshDesc {
        vertices: vertices.as_ptr().cast(),
        vertex_bytes: 36,
        vertex_stride: 12,
        attribute_count: 1,
        attributes: &attribute,
        indices: null(),
        index_count: 0,
        index_format: W3D_INDEX_FORMAT_NONE,
        topology: W3D_TOPOLOGY_TRIANGLE_LIST,
        usage: W3D_MESH_USAGE_DYNAMIC,
    };
    let mut triangle = 0;
    // SAFETY: the description's pointers are valid for its sizes.
    unsafe {
        expect(w3d_mesh_create(a, &mesh_desc, &mut triangle), W3D_STATUS_OK);
        mesh_desc.vertex_bytes = 30;
        expect(
            w3d_mesh_create(a, &mesh_desc, &mut out),
            W3D_STATUS_INVALID_DATA,
        );
        mesh_desc.vertex_bytes = 36;
        mesh_desc.topology = 9;
        expect(
            w3d_mesh_create(a, &mesh_desc, &mut out),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        mesh_desc.topology = W3D_TOPOLOGY_TRIANGLE_LIST;
        mesh_desc.vertex_bytes = usize::MAX;
        expect(
            w3d_mesh_create(a, &mesh_desc, &mut out),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        mesh_desc.vertex_bytes = 36;
        let normal_only = W3DVertexAttribute {
            semantic: W3D_VERTEX_SEMANTIC_NORMAL,
            ..attribute
        };
        mesh_desc.attributes = &normal_only;
        expect(
            w3d_mesh_create(a, &mesh_desc, &mut out),
            W3D_STATUS_INVALID_DATA,
        );
        // Whole vertices only, inside the mesh.
        expect(
            w3d_mesh_update_vertices(a, triangle, 1, vertices.as_ptr().cast(), 24),
            W3D_STATUS_OK,
        );
        expect(
            w3d_mesh_update_vertices(a, triangle, 2, vertices.as_ptr().cast(), 24),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_mesh_update_vertices(a, mesh, 0, vertices.as_ptr().cast(), 12),
            W3D_STATUS_INVALID_ARGUMENT,
        );

        let pixels = [255u8; 16];
        let mut texture_desc = W3DTextureDesc {
            pixels: pixels.as_ptr(),
            width: 2,
            height: 2,
            srgb: 1,
            mipmaps: 1,
            reserved: [0; 2],
            filter: W3D_FILTER_NEAREST,
            address_mode: W3D_ADDRESS_MODE_CLAMP_TO_EDGE,
        };
        let mut texture = 0;
        expect(
            w3d_texture_create(a, &texture_desc, &mut texture),
            W3D_STATUS_OK,
        );
        texture_desc.width = 1 << 20;
        expect(
            w3d_texture_create(a, &texture_desc, &mut out),
            W3D_STATUS_INVALID_DATA,
        );
        texture_desc.width = 2;
        texture_desc.filter = 2;
        expect(
            w3d_texture_create(a, &texture_desc, &mut out),
            W3D_STATUS_INVALID_ARGUMENT,
        );

        let words = [0u32; 8];
        let mut buffer = 0;
        expect(
            w3d_buffer_create(a, words.as_ptr().cast(), 32, &mut buffer),
            W3D_STATUS_OK,
        );

        // The queue budget is checked before the payload is copied. The payload pointers below
        // dangle: had the copy come first (as it did before), the calls would read invalid
        // memory instead of returning W3D_STATUS_REFUSED. To fill the queue, one texture is sent
        // straight through the client, without waking anything: no surface is open, so no render
        // thread runs, and without a host nothing applies it until the next change.
        let queued = with_engine(a, |engine| {
            engine.client.set_queue_limit(u64::MAX);
            let image = engine_core::ImageData::solid(engine_core::Color::WHITE, 1024, 512)
                .expect("2 MiB of pixels");
            engine
                .client
                .create_texture(image, engine_render::TextureOptions::default())?;
            engine.client.set_queue_limit(1 << 20);
            assert!(engine.client.admits(4).is_err(), "the queue is held full");
            Ok(engine.client.stats().queued_bytes)
        })
        .unwrap();
        texture_desc.filter = W3D_FILTER_NEAREST;
        texture_desc.width = 512;
        texture_desc.height = 512;
        texture_desc.pixels = NonNull::<u8>::dangling().as_ptr();
        expect(
            w3d_texture_create(a, &texture_desc, &mut out),
            W3D_STATUS_REFUSED,
        );
        assert!(last_error().contains("busy"), "{}", last_error());
        let dangling = NonNull::<u32>::dangling().as_ptr().cast_const();
        let refused = W3DMeshDesc {
            vertices: dangling.cast(),
            vertex_bytes: 12 << 10,
            attributes: &attribute,
            indices: dangling.cast(),
            index_count: 3 << 10,
            index_format: W3D_INDEX_FORMAT_UINT32,
            ..mesh_desc
        };
        expect(w3d_mesh_create(a, &refused, &mut out), W3D_STATUS_REFUSED);
        expect(
            w3d_mesh_create_standard(
                a,
                dangling.cast(),
                1 << 10,
                dangling,
                3 << 10,
                W3D_MESH_USAGE_STATIC,
                &mut out,
            ),
            W3D_STATUS_REFUSED,
        );
        check_full_queue_payload_calls(a, buffer, triangle, node);
        let still = with_engine(a, |engine| {
            engine
                .client
                .set_queue_limit(engine_ios::DEFAULT_QUEUE_LIMIT);
            engine.changed();
            Ok(engine.client.stats().queued_bytes)
        })
        .unwrap();
        #[cfg(target_vendor = "apple")]
        assert_eq!(still, queued, "the refused calls sent nothing");
        #[cfg(not(target_vendor = "apple"))]
        assert!(still < queued, "applied once the engine changed");

        check_payload_content_errors(a, node, false);
        expect(
            w3d_buffer_create(a, words.as_ptr().cast(), 6, &mut out),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_buffer_create(a, words.as_ptr().cast(), usize::MAX & !3, &mut out),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_buffer_update(a, buffer, 28, words.as_ptr().cast(), 8),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_buffer_update(a, buffer, 4, words.as_ptr().cast(), 8),
            W3D_STATUS_OK,
        );

        // Shaders: diagnostics come back synchronously.
        let mut shader = 0;
        expect(
            w3d_shader_create(a, null(), SHADER.as_ptr().cast(), SHADER.len(), &mut shader),
            W3D_STATUS_OK,
        );
        // A shader written against the prelude that the library hands out validates.
        let mut text = vec![0 as c_char; w3d_shader_prelude(null_mut(), 0) + 1];
        let len = w3d_shader_prelude(text.as_mut_ptr(), text.len());
        let mut source: Vec<u8> = text[..len].iter().map(|c| *c as u8).collect();
        source.extend_from_slice(PRELUDE_BODY.as_bytes());
        let mut with_prelude = 0;
        expect(
            w3d_shader_create(
                a,
                null(),
                source.as_ptr().cast(),
                source.len(),
                &mut with_prelude,
            ),
            W3D_STATUS_OK,
        );
        expect(w3d_shader_destroy(a, with_prelude), W3D_STATUS_OK);
        let mut custom = material_desc(W3D_MATERIAL_KIND_CUSTOM);
        custom.shader = shader;
        let block = [0u8; 512];
        custom.params = block.as_ptr().cast();
        custom.params_len = 512;
        expect(
            w3d_material_create(a, &custom, &mut out),
            W3D_STATUS_INVALID_DATA,
        );
        custom.params_len = 8;
        expect(
            w3d_material_create(a, &custom, &mut out),
            W3D_STATUS_INVALID_DATA,
        );
        custom.params_len = 16;
        let mut custom_material = 0;
        expect(
            w3d_material_create(a, &custom, &mut custom_material),
            W3D_STATUS_OK,
        );
        custom.shader = W3D_SHADER_STANDARD;
        custom.params_len = 32;
        expect(w3d_material_create(a, &custom, &mut out), W3D_STATUS_OK);
        expect(
            w3d_material_set_params(a, custom_material, block.as_ptr().cast(), 300),
            W3D_STATUS_INVALID_DATA,
        );
        expect(
            w3d_material_set_color(a, custom_material, [1.0f32; 4].as_ptr()),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_shader_destroy(a, W3D_SHADER_UNLIT),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(w3d_shader_destroy(b, shader), W3D_STATUS_INVALID_HANDLE);
        expect(w3d_shader_destroy(a, shader), W3D_STATUS_OK);

        // Instances: count 0 returns to a single draw; a null array with a count is refused.
        let instance = W3DInstance {
            transform: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            tint: [1.0; 4],
        };
        expect(w3d_node_set_instances(a, node, &instance, 1), W3D_STATUS_OK);
        expect(
            w3d_node_set_instances(a, node, null(), 2),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(w3d_node_set_instances(a, node, null(), 0), W3D_STATUS_OK);

        // Immediate data: 4 to 256 bytes, a multiple of 4; 0 clears.
        let immediates = [0u8; 260];
        expect(
            w3d_node_set_immediates(a, node, immediates.as_ptr().cast(), 16),
            W3D_STATUS_OK,
        );
        for len in [6, 260] {
            expect(
                w3d_node_set_immediates(a, node, immediates.as_ptr().cast(), len),
                W3D_STATUS_INVALID_ARGUMENT,
            );
        }
        expect(
            w3d_node_set_immediates(a, node, null(), 8),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(w3d_node_set_immediates(a, node, null(), 0), W3D_STATUS_OK);

        // Levels of detail: distances positive and increasing, a cull distance beyond them,
        // meshes of the same engine; 0 levels and no cull distance clear them.
        let level = |mesh, distance| W3DLodLevel {
            mesh,
            distance,
            reserved: 0,
        };
        let levels = [level(mesh, 5.0), level(mesh, 10.0)];
        expect(
            w3d_node_set_lod(a, node, levels.as_ptr(), 2, 20.0, 0.05),
            W3D_STATUS_OK,
        );
        expect(
            w3d_node_set_lod(a, node, null(), 0, 3.0, 0.05),
            W3D_STATUS_OK,
        );
        expect(
            w3d_node_set_lod(a, node, null(), 0, 0.0, 0.05),
            W3D_STATUS_OK,
        );
        let unordered = [level(mesh, 10.0), level(mesh, 5.0)];
        expect(
            w3d_node_set_lod(a, node, unordered.as_ptr(), 2, 0.0, 0.05),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        for cull in [10.0, -1.0, f32::NAN] {
            expect(
                w3d_node_set_lod(a, node, levels.as_ptr(), 2, cull, 0.05),
                W3D_STATUS_INVALID_ARGUMENT,
            );
        }
        expect(
            w3d_node_set_lod(a, node, null(), 1, 0.0, 0.05),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        let many = [level(mesh, 1.0); 65];
        expect(
            w3d_node_set_lod(a, node, many.as_ptr(), 65, 0.0, 0.05),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        let foreign = [level(other_mesh, 5.0)];
        expect(
            w3d_node_set_lod(a, node, foreign.as_ptr(), 1, 0.0, 0.05),
            W3D_STATUS_INVALID_HANDLE,
        );
        expect(
            w3d_node_set_lod(a, 0, levels.as_ptr(), 2, 0.0, 0.05),
            W3D_STATUS_INVALID_HANDLE,
        );
        // Hysteresis: 0 to 0.5, refused rather than clamped.
        for hysteresis in [0.0, 0.5] {
            expect(
                w3d_node_set_lod(a, node, levels.as_ptr(), 2, 0.0, hysteresis),
                W3D_STATUS_OK,
            );
        }
        for hysteresis in [-0.01, 0.51, f32::NAN] {
            expect(
                w3d_node_set_lod(a, node, levels.as_ptr(), 2, 0.0, hysteresis),
                W3D_STATUS_INVALID_ARGUMENT,
            );
        }
        // Level-of-detail bias: positive and finite.
        expect(w3d_scene_set_lod_bias(a, 2.0), W3D_STATUS_OK);
        expect(w3d_scene_set_lod_bias(a, 1.0), W3D_STATUS_OK);
        for bias in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            expect(w3d_scene_set_lod_bias(a, bias), W3D_STATUS_INVALID_ARGUMENT);
        }
        expect(w3d_scene_set_lod_bias(0, 1.0), W3D_STATUS_INVALID_HANDLE);

        // Camera: projections are checked; screen-space calls need a tick's view size.
        expect(
            w3d_camera_set_perspective(a, 0.0, 0.1, 10.0),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(w3d_camera_set_perspective(a, 1.0, 0.1, 10.0), W3D_STATUS_OK);
        expect(w3d_orbit_pan(a, 3.0, 4.0), W3D_STATUS_REFUSED);
        let (mut origin, mut direction) = ([0.0f32; 3], [0.0f32; 3]);
        expect(
            w3d_camera_screen_ray(a, 1.0, 1.0, origin.as_mut_ptr(), direction.as_mut_ptr()),
            W3D_STATUS_REFUSED,
        );
        expect(w3d_orbit_zoom(a, -1.0), W3D_STATUS_INVALID_ARGUMENT);
        expect(w3d_orbit_zoom(a, 2.0), W3D_STATUS_OK);
        expect(
            w3d_orbit_set_limits(a, 2.0, 1.0, 0.0, 0.0),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_light_set_directional(a, [0.0f32; 3].as_ptr(), [1.0f32; 3].as_ptr(), 1.0),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_light_set_ambient(a, [1.0f32; 3].as_ptr(), -1.0),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_scene_set_clear_color(a, [0.0f32, 0.0, 0.0, 1.0].as_ptr()),
            W3D_STATUS_OK,
        );
        // Ambient occlusion: intensity 0 is off whatever the rest; otherwise checked.
        expect(
            w3d_scene_set_ambient_occlusion(a, 0.5, 1.0, 0.02),
            W3D_STATUS_OK,
        );
        expect(
            w3d_scene_set_ambient_occlusion(a, 0.0, 0.0, -1.0),
            W3D_STATUS_OK,
        );
        for (radius, intensity, bias) in [
            (0.0, 1.0, 0.0),
            (0.5, 5.0, 0.0),
            (0.5, f32::NAN, 0.0),
            (0.5, 1.0, -0.1),
            (f32::INFINITY, 1.0, 0.0),
        ] {
            expect(
                w3d_scene_set_ambient_occlusion(a, radius, intensity, bias),
                W3D_STATUS_INVALID_ARGUMENT,
            );
        }
        expect(
            w3d_scene_set_ambient_occlusion(0, 0.5, 1.0, 0.0),
            W3D_STATUS_INVALID_HANDLE,
        );

        // Render features: any mask of the known bits; unknown bits are refused.
        let all = W3D_RENDER_FEATURE_DEPTH_PREPASS
            | W3D_RENDER_FEATURE_OCCLUSION_CULLING
            | W3D_RENDER_FEATURE_TILED_LIGHTING
            | W3D_RENDER_FEATURE_ORDER_INDEPENDENT_TRANSPARENCY;
        expect(w3d_engine_set_render_features(a, all), W3D_STATUS_OK);
        expect(w3d_engine_set_render_features(a, 0), W3D_STATUS_OK);
        expect(
            w3d_engine_set_render_features(a, 16),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_engine_set_render_features(0, 0),
            W3D_STATUS_INVALID_HANDLE,
        );
        let mut render = W3DRenderStats {
            frame_cpu_p50_us: 1,
            frame_cpu_p95_us: 2,
            frame_gpu_p50_us: 3,
            frame_gpu_p95_us: 4,
            upload_peak_kib: 9,
            deferred_kib: 10,
            deferred_peak_kib: 11,
            ..W3DRenderStats::default()
        };
        expect(w3d_engine_render_stats(a, &mut render), W3D_STATUS_OK);
        assert_eq!(render, W3DRenderStats::default(), "no surface is attached");
        expect(
            w3d_engine_render_stats(a, null_mut()),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_engine_render_stats(0, &mut render),
            W3D_STATUS_INVALID_HANDLE,
        );

        // Effective render features: no frame was drawn, so the request is pending and echoed,
        // with what the build alone decides.
        expect(w3d_engine_set_render_features(a, all), W3D_STATUS_OK);
        let mut report = W3DRenderFeatureReport {
            frame: 9,
            effective: 9,
            reserved: [9; 7],
            ..W3DRenderFeatureReport::default()
        };
        expect(
            w3d_engine_effective_render_features(a, &mut report),
            W3D_STATUS_OK,
        );
        assert_eq!((report.requested, report.pending), (all, 1));
        assert_eq!((report.frame, report.resolved, report.effective), (0, 0, 0));
        assert_eq!((report.requested_sample_count, report.sample_count), (4, 0));
        let oit = if w3d_library_capabilities() & W3D_CAPABILITY_ORDER_INDEPENDENT_TRANSPARENCY != 0
        {
            W3D_FEATURE_STATUS_OFF
        } else {
            W3D_FEATURE_STATUS_UNSUPPORTED_BUILD
        };
        assert_eq!(report.status, [0, 0, 0, oit, 0, 0, 0, 0]);
        assert_eq!(report.reserved, [0; 7]);
        expect(w3d_engine_set_render_features(a, 0), W3D_STATUS_OK);
        expect(
            w3d_engine_effective_render_features(a, &mut report),
            W3D_STATUS_OK,
        );
        assert_eq!(
            (report.requested, report.pending, report.status),
            (0, 1, [0; 8])
        );
        let before = report;
        expect(
            w3d_engine_effective_render_features(a, null_mut()),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_engine_effective_render_features(0, &mut report),
            W3D_STATUS_INVALID_HANDLE,
        );
        expect(
            w3d_engine_effective_render_features(a.wrapping_add(1 << 40), &mut report),
            W3D_STATUS_INVALID_HANDLE,
        );
        assert_eq!(report, before, "nothing written on failure");
        let foreign = std::thread::spawn(move || {
            let mut report = W3DRenderFeatureReport::default();
            w3d_engine_effective_render_features(a, &mut report)
        })
        .join()
        .unwrap();
        assert_eq!(foreign, W3D_STATUS_WRONG_THREAD);

        // Local lights: checked descriptions; handles of the engine that made them.
        let point = W3DLightDesc {
            kind: W3D_LIGHT_KIND_POINT,
            position: [1.0, 2.0, 3.0],
            color: [1.0, 0.8, 0.6],
            intensity: 2.0,
            range: 5.0,
            ..W3DLightDesc::default()
        };
        let spot = W3DLightDesc {
            kind: W3D_LIGHT_KIND_SPOT,
            direction: [0.0, -3.0, 0.0],
            inner_angle: 0.2,
            outer_angle: std::f32::consts::FRAC_PI_2,
            reserved: [7; 4],
            ..point
        };
        let mut light: W3DLight = 0;
        expect(w3d_light_create(a, &point, &mut light), W3D_STATUS_OK);
        assert_ne!(light, 0);
        let mut cone: W3DLight = 0;
        expect(w3d_light_create(a, &spot, &mut cone), W3D_STATUS_OK);
        assert_ne!(cone, light);
        expect(w3d_light_update(a, light, &spot), W3D_STATUS_OK);
        expect(w3d_light_update(a, cone, &point), W3D_STATUS_OK);
        let refused = [
            W3DLightDesc { kind: 2, ..point },
            W3DLightDesc {
                position: [f32::NAN, 0.0, 0.0],
                ..point
            },
            W3DLightDesc {
                color: [-1.0, 0.0, 0.0],
                ..point
            },
            W3DLightDesc {
                intensity: -1.0,
                ..point
            },
            W3DLightDesc {
                range: 0.0,
                ..point
            },
            W3DLightDesc {
                range: f32::INFINITY,
                ..point
            },
            W3DLightDesc {
                direction: [0.0; 3],
                ..spot
            },
            W3DLightDesc {
                inner_angle: 0.5,
                outer_angle: 0.4,
                ..spot
            },
            W3DLightDesc {
                outer_angle: 1.6,
                ..spot
            },
            W3DLightDesc {
                inner_angle: -0.1,
                ..spot
            },
        ];
        for desc in &refused {
            let mut out = 5;
            expect(
                w3d_light_create(a, desc, &mut out),
                W3D_STATUS_INVALID_ARGUMENT,
            );
            assert_eq!(out, 5, "nothing written");
            expect(
                w3d_light_update(a, light, desc),
                W3D_STATUS_INVALID_ARGUMENT,
            );
        }
        expect(
            w3d_light_create(a, null(), &mut light),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_light_create(a, &point, null_mut()),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_light_update(a, light, null()),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(
            w3d_light_create(0, &point, &mut light),
            W3D_STATUS_INVALID_HANDLE,
        );
        expect(w3d_light_update(a, 0, &point), W3D_STATUS_INVALID_HANDLE);
        expect(
            w3d_light_update(b, light, &point),
            W3D_STATUS_INVALID_HANDLE,
        );
        expect(w3d_light_update(a, node, &point), W3D_STATUS_INVALID_HANDLE);
        expect(w3d_light_destroy(b, light), W3D_STATUS_INVALID_HANDLE);
        expect(w3d_light_destroy(a, 0), W3D_STATUS_INVALID_HANDLE);
        expect(w3d_light_destroy(a, cone), W3D_STATUS_OK);
        expect(w3d_light_destroy(a, cone), W3D_STATUS_INVALID_HANDLE);
        expect(w3d_light_update(a, cone, &point), W3D_STATUS_INVALID_HANDLE);
        expect(w3d_light_destroy(a, light), W3D_STATUS_OK);
        let mut len = 7;
        let mut buf = [0 as c_char; 8];
        expect(
            w3d_engine_poll_error(a, buf.as_mut_ptr(), buf.len(), &mut len),
            W3D_STATUS_OK,
        );
        assert_eq!(len, 0, "nothing failed on the render thread");

        // Surfaces: unknown ones are refused.
        let mut result = 9;
        expect(w3d_surface_detach(0), W3D_STATUS_INVALID_HANDLE);
        expect(
            w3d_surface_destroy(0, &mut result),
            W3D_STATUS_INVALID_HANDLE,
        );
        expect(
            w3d_surface_destroy(12_345, null_mut()),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        assert_eq!(result, 9);
    }

    // Another thread: refused, with its own message, and nothing changed.
    let foreign = std::thread::spawn(move || {
        let status = w3d_node_destroy(a, node);
        let message = last_error();
        let engine_status = w3d_engine_destroy(a);
        let mut created = 0;
        // SAFETY: valid pointers.
        let create = unsafe { w3d_engine_create(null(), &mut created) };
        (status, message, engine_status, create, created)
    })
    .join()
    .unwrap();
    assert_eq!(foreign.0, W3D_STATUS_WRONG_THREAD);
    assert!(foreign.1.contains("UI thread"), "{}", foreign.1);
    assert_eq!(foreign.2, W3D_STATUS_WRONG_THREAD);
    assert_eq!((foreign.3, foreign.4), (W3D_STATUS_WRONG_THREAD, 0));
    assert!(
        !last_error().contains("UI thread"),
        "each thread has its own message"
    );
    expect(w3d_node_destroy(a, node), W3D_STATUS_OK);

    // Engines: destroyed once; their handles and resources are dead afterwards.
    let mut stats = W3DEngineStats::default();
    // SAFETY: a valid output.
    expect(unsafe { w3d_engine_stats(a, &mut stats) }, W3D_STATUS_OK);
    expect(w3d_engine_destroy(b), W3D_STATUS_OK);
    expect(w3d_engine_destroy(b), W3D_STATUS_INVALID_HANDLE);
    expect(w3d_mesh_destroy(b, other_mesh), W3D_STATUS_INVALID_HANDLE);
    expect(w3d_engine_destroy(a), W3D_STATUS_OK);
    expect(w3d_material_destroy(a, material), W3D_STATUS_INVALID_HANDLE);
    // SAFETY: a valid output.
    expect(
        unsafe { w3d_engine_stats(a, &mut stats) },
        W3D_STATUS_INVALID_HANDLE,
    );
    let c = engine();
    assert!(c != a && c != b, "engine handles are never reused");
    expect(w3d_mesh_destroy(c, mesh), W3D_STATUS_INVALID_HANDLE);

    #[cfg(target_vendor = "apple")]
    {
        let mut status = W3DHostStatus {
            startup_opened_ms: u16::MAX,
            startup_device_ms: u16::MAX,
            startup_presented_ms: u16::MAX,
            ..W3DHostStatus::default()
        };
        // SAFETY: a valid output. No tick has opened an epoch.
        expect(unsafe { w3d_host_status(&mut status) }, W3D_STATUS_OK);
        assert_eq!(status.startup_opened_ms, 0);
        assert_eq!(status.startup_device_ms, 0);
        assert_eq!(status.startup_presented_ms, 0);
    }

    // Last: a panic is contained, reported, and (on Apple platforms) fails the host for good.
    crate::guard::PANIC_NEXT.with(|next| next.set(true));
    expect(w3d_engine_request_frame(c), W3D_STATUS_PANIC);
    assert!(last_error().contains("panic"));
    #[cfg(target_vendor = "apple")]
    {
        let mut status = W3DHostStatus::default();
        // SAFETY: a valid output.
        expect(unsafe { w3d_host_status(&mut status) }, W3D_STATUS_OK);
        assert_eq!(status.halt, W3D_HALT_FAILED);
    }
    expect(w3d_engine_request_frame(c), W3D_STATUS_OK);
}
