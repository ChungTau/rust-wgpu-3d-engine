//! `w3d_mesh_create` refuses index 65535 in a 16-bit strip, which the GPU would read as a
//! primitive restart, and accepts the same strip with 32-bit indices.
//!
//! Its own test binary with one test function, because the first thread that calls the library
//! becomes its UI thread. No GPU is needed: nothing here ticks.

use std::ffi::c_char;
use std::ptr::null;

use engine_ffi::*;

fn last_error() -> String {
    let mut buf = [0 as c_char; 512];
    // SAFETY: a writable buffer of its length.
    let len = unsafe { w3d_last_error_message(buf.as_mut_ptr(), buf.len()) };
    let bytes: Vec<u8> = buf[..len.min(511)].iter().map(|c| *c as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[test]
fn sixteen_bit_strip_with_restart_index_is_invalid_data() {
    let mut engine = 0;
    // SAFETY: null configuration (defaults) and a valid output.
    let status = unsafe { w3d_engine_create(null(), &mut engine) };
    assert_eq!(status, W3D_STATUS_OK, "{}", last_error());

    // 65 536 positions, so index 65 535 is in range.
    let vertices = vec![0.0f32; 3 << 16];
    let attribute = W3DVertexAttribute {
        semantic: W3D_VERTEX_SEMANTIC_POSITION,
        semantic_index: 0,
        format: W3D_VERTEX_FORMAT_FLOAT32X3,
        offset: 0,
        shader_location: 0,
    };
    let indices16: [u16; 3] = [0, 1, 65535];
    let indices32: [u32; 3] = [0, 1, 65535];
    let mut desc = W3DMeshDesc {
        vertices: vertices.as_ptr().cast(),
        vertex_bytes: vertices.len() * 4,
        vertex_stride: 12,
        attribute_count: 1,
        attributes: &attribute,
        indices: indices16.as_ptr().cast(),
        index_count: 3,
        index_format: W3D_INDEX_FORMAT_UINT16,
        topology: W3D_TOPOLOGY_TRIANGLE_STRIP,
        usage: W3D_MESH_USAGE_STATIC,
    };

    for topology in [W3D_TOPOLOGY_TRIANGLE_STRIP, W3D_TOPOLOGY_LINE_STRIP] {
        desc.topology = topology;
        desc.indices = indices16.as_ptr().cast();
        desc.index_format = W3D_INDEX_FORMAT_UINT16;
        let mut mesh = 0;
        // SAFETY: the description's pointers are valid for its sizes.
        let status = unsafe { w3d_mesh_create(engine, &desc, &mut mesh) };
        assert_eq!(status, W3D_STATUS_INVALID_DATA, "topology {topology}");
        assert_eq!(mesh, 0, "outputs are written only on success");
        let message = last_error();
        assert!(message.contains("restart"), "message: {message}");

        desc.indices = indices32.as_ptr().cast();
        desc.index_format = W3D_INDEX_FORMAT_UINT32;
        // SAFETY: as above.
        let status = unsafe { w3d_mesh_create(engine, &desc, &mut mesh) };
        assert_eq!(status, W3D_STATUS_OK, "{}", last_error());
        assert_ne!(mesh, 0);
        assert_eq!(w3d_mesh_destroy(engine, mesh), W3D_STATUS_OK);
    }

    // A 16-bit list keeps 65 535 as an ordinary index.
    desc.topology = W3D_TOPOLOGY_TRIANGLE_LIST;
    desc.indices = indices16.as_ptr().cast();
    desc.index_format = W3D_INDEX_FORMAT_UINT16;
    let mut mesh = 0;
    // SAFETY: as above.
    let status = unsafe { w3d_mesh_create(engine, &desc, &mut mesh) };
    assert_eq!(status, W3D_STATUS_OK, "{}", last_error());
    assert_eq!(w3d_mesh_destroy(engine, mesh), W3D_STATUS_OK);

    assert_eq!(w3d_engine_destroy(engine), W3D_STATUS_OK);
}
