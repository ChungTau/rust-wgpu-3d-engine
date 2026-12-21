#![cfg(test)]

use std::ffi::c_void;
use std::mem::{size_of, size_of_val};

use super::*;
use crate::read::SCOPED_READS;
use crate::scene::MAX_MESH_BYTES;

const STANDARD: usize = 48;
const SENTINEL_MESH: W3DMesh = 0x1122_3344_5566_7788;
const SENTINEL_STRIDE: u32 = 0x99aa_bbcc;

#[repr(align(8))]
struct Aligned<const N: usize>([u8; N]);

fn standard_triangle() -> [f32; STANDARD * 3 / size_of::<f32>()] {
    [
        // Position, normal, UV and RGBA.
        0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, // Second vertex.
        1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, // Third vertex.
        0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0,
    ]
}

#[track_caller]
unsafe fn expect_refusal(
    engine: W3DEngine,
    vertices: *const c_void,
    len: usize,
    indices: *const u32,
    count: u32,
    expected: W3DStatus,
    reads: usize,
) -> usize {
    let mut mesh = SENTINEL_MESH;
    let mut stride = SENTINEL_STRIDE;
    let before = SCOPED_READS.get();
    // SAFETY: the live inputs obey the contract when structurally valid, and the outputs are
    // writable and disjoint.
    let (status, allocated) = counted(|| unsafe {
        w3d_mesh_create_static_unlit(
            engine,
            vertices,
            len,
            indices,
            count,
            &mut mesh,
            &mut stride,
        )
    });
    expect(status, expected);
    assert_eq!(mesh, SENTINEL_MESH);
    assert_eq!(stride, SENTINEL_STRIDE);
    assert_eq!(SCOPED_READS.get() - before, reads);
    allocated
}

fn check_rejections(engine: W3DEngine) {
    let mut vertices = standard_triangle();
    let len = size_of_val(&vertices);
    let vertex_ptr = vertices.as_mut_ptr();
    let mut indices = [0u32, 1, 2];
    let index_ptr = indices.as_mut_ptr();

    // SAFETY: inputs that pass size checks are initialized arrays of the stated lengths.
    unsafe {
        // Pointer/size checks have priority and both outputs stay untouched.
        let oversized_vertices = (MAX_MESH_BYTES / STANDARD + 1) * STANDARD;
        let oversized_indices = (MAX_MESH_BYTES / size_of::<u32>() + 1) as u32;
        for (ptr, size, idx, count) in [
            (null(), len, null(), 0),
            (vertex_ptr.cast(), 0, null(), 0),
            (vertex_ptr.cast(), len - 1, null(), 0),
            (vertex_ptr.cast(), oversized_vertices, null(), 0),
            (vertex_ptr.cast(), usize::MAX, null(), 0),
            (vertex_ptr.cast(), len, null(), 3),
            (vertex_ptr.cast(), len, index_ptr.cast_const(), 0),
            (
                vertex_ptr.cast(),
                len,
                index_ptr.cast_const(),
                oversized_indices,
            ),
            (vertex_ptr.cast(), len, index_ptr.cast_const(), u32::MAX),
        ] {
            expect_refusal(
                engine,
                ptr,
                size,
                idx,
                count,
                W3D_STATUS_INVALID_ARGUMENT,
                0,
            );
        }
        expect_refusal(
            engine ^ (1 << 40),
            vertex_ptr.cast(),
            len,
            index_ptr,
            3,
            W3D_STATUS_INVALID_HANDLE,
            0,
        );
    }

    let mut output = [SENTINEL_MESH; 2];
    let mesh_out = output.as_mut_ptr();
    let overlapping_stride = mesh_out.cast::<u8>().wrapping_add(4).cast();
    let mut stride = SENTINEL_STRIDE;
    let before = SCOPED_READS.get();
    // SAFETY: all addresses are within the live arrays. Structural overlap is rejected before
    // a payload borrow or a write.
    unsafe {
        for (mesh_out, stride_out) in [
            (null_mut(), &raw mut stride),
            (mesh_out, null_mut()),
            (mesh_out, overlapping_stride),
            (vertex_ptr.cast(), &raw mut stride),
            (mesh_out, index_ptr),
        ] {
            expect(
                w3d_mesh_create_static_unlit(
                    engine,
                    vertex_ptr.cast(),
                    len,
                    index_ptr,
                    3,
                    mesh_out,
                    stride_out,
                ),
                W3D_STATUS_INVALID_ARGUMENT,
            );
        }
    }
    assert_eq!(output, [SENTINEL_MESH; 2]);
    assert_eq!(stride, SENTINEL_STRIDE);
    assert_eq!(vertices, standard_triangle());
    assert_eq!(indices, [0, 1, 2]);
    assert_eq!(SCOPED_READS.get(), before);

    vertices[3] = f32::NAN;
    let bad_indices = [0u32, 3, 1];
    let valid = standard_triangle();
    // SAFETY: initialized input arrays of the stated lengths.
    unsafe {
        for (source, len, indices, count) in [
            (vertices.as_ptr(), len, null(), 0),
            (valid.as_ptr(), 2 * STANDARD, null(), 0),
            (valid.as_ptr(), len, bad_indices.as_ptr(), 3),
            (valid.as_ptr(), len, bad_indices.as_ptr(), 2),
        ] {
            expect_refusal(
                engine,
                source.cast(),
                len,
                indices,
                count,
                W3D_STATUS_INVALID_DATA,
                1,
            );
        }
    }
}

fn check_source_admission(engine: W3DEngine) {
    let mut vertices = standard_triangle().repeat(8192);
    vertices[3] = f32::NAN;
    let source_len = size_of_val(vertices.as_slice());
    let indices = [0u32, 1, 2];
    let packed_len = source_len / STANDARD * 12 + size_of_val(&indices);
    let initial = with_engine(engine, |engine| {
        engine.client.create_buffer(vec![0; 4])?;
        let stats = engine.client.stats();
        let command_overhead = size_of::<engine_ios::SceneCommand>();
        engine
            .client
            .set_queue_limit(stats.queued_bytes + (command_overhead + packed_len) as u64);
        assert!(engine.client.admits(packed_len).is_ok());
        assert!(
            engine
                .client
                .admits(source_len + size_of_val(&indices))
                .is_err()
        );
        Ok(stats)
    })
    .unwrap();

    // SAFETY: both arrays are live and fully initialized, including the invalid float.
    let allocated = unsafe {
        expect_refusal(
            engine,
            vertices.as_ptr().cast(),
            source_len,
            indices.as_ptr(),
            3,
            W3D_STATUS_REFUSED,
            0,
        )
    };
    assert!(last_error().contains("busy"));
    assert!(allocated < 4096, "a refusal allocated {allocated} bytes");
    with_engine(engine, |engine| {
        assert_eq!(engine.client.stats(), initial);
        engine
            .client
            .set_queue_limit(engine_ios::DEFAULT_QUEUE_LIMIT);
        Ok(())
    })
    .unwrap();

    // The same payload reaches validation once the queue admits its source bytes.
    // SAFETY: the source and index arrays are unchanged and live.
    unsafe {
        expect_refusal(
            engine,
            vertices.as_ptr().cast(),
            source_len,
            indices.as_ptr(),
            3,
            W3D_STATUS_INVALID_DATA,
            1,
        );
    }
    assert!(last_error().contains("not finite"));

    vertices[3] = 0.0;
    let (mut mesh, mut stride) = (SENTINEL_MESH, SENTINEL_STRIDE);
    // SAFETY: the arrays are readable and the outputs are writable and disjoint.
    let (status, allocated) = counted(|| unsafe {
        w3d_mesh_create_static_unlit(
            engine,
            vertices.as_ptr().cast(),
            source_len,
            indices.as_ptr(),
            3,
            &mut mesh,
            &mut stride,
        )
    });
    expect(status, W3D_STATUS_OK);
    assert_eq!(stride, 12);
    assert_ne!(mesh, SENTINEL_MESH);
    assert!(
        (packed_len..packed_len + 4096).contains(&allocated),
        "{allocated} bytes allocated for {packed_len} bytes of packed data"
    );
    with_engine(engine, |engine| {
        let final_stats = engine.client.stats();
        #[cfg(target_vendor = "apple")]
        {
            assert_eq!(final_stats.queued_commands, initial.queued_commands + 1);
            assert_eq!(
                final_stats.queued_bytes,
                initial.queued_bytes + (size_of::<engine_ios::SceneCommand>() + packed_len) as u64,
            );
        }
        #[cfg(not(target_vendor = "apple"))]
        assert_eq!(
            final_stats.commands_applied,
            initial.commands_applied + initial.queued_commands + 1,
        );
        Ok(())
    })
    .unwrap();
    expect(w3d_mesh_destroy(engine, mesh), W3D_STATUS_OK);
}

fn check_layouts(engine: W3DEngine, other: W3DEngine) {
    let mut unlit = 0;
    let desc = material_desc(W3D_MATERIAL_KIND_UNLIT);
    let lit = lit(engine);
    // SAFETY: valid description and output.
    expect(
        unsafe { w3d_material_create(engine, &desc, &mut unlit) },
        W3D_STATUS_OK,
    );

    for (with_uv, with_color, expected_stride) in [
        (false, false, 12),
        (true, false, 20),
        (false, true, 28),
        (true, true, 36),
    ] {
        let mesh = {
            let mut vertices = standard_triangle();
            if with_uv {
                vertices[6] = -0.0;
            }
            if with_color {
                vertices[35] = 0.5;
            }
            let mut bytes = Aligned([0u8; 1 + 3 * STANDARD]);
            for (dst, value) in bytes.0[1..].as_chunks_mut::<4>().0.iter_mut().zip(vertices) {
                *dst = value.to_ne_bytes();
            }
            let mut indices = Aligned([0u8; 13]);
            for (dst, value) in indices.0[1..]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip([2u32, 0, 1])
            {
                *dst = value.to_ne_bytes();
            }
            let (idx, count) = if with_uv {
                (indices.0[1..].as_ptr().cast(), 3)
            } else {
                (null(), 0)
            };
            let mut mesh = Aligned([0x55u8; 9]);
            let mut stride = Aligned([0x55u8; 5]);
            // SAFETY: arrays are initialized and the outputs writable and disjoint. The ABI
            // accepts unaligned byte addresses for both arrays and outputs.
            expect(
                unsafe {
                    w3d_mesh_create_static_unlit(
                        engine,
                        bytes.0[1..].as_ptr().cast(),
                        3 * STANDARD,
                        idx,
                        count,
                        mesh.0[1..].as_mut_ptr().cast(),
                        stride.0[1..].as_mut_ptr().cast(),
                    )
                },
                W3D_STATUS_OK,
            );
            assert_eq!(stride.0[0], 0x55);
            assert_eq!(mesh.0[0], 0x55);
            assert_eq!(
                u32::from_ne_bytes(stride.0[1..].try_into().unwrap()),
                expected_stride
            );
            W3DMesh::from_ne_bytes(mesh.0[1..].try_into().unwrap())
        };

        let mut node = 0;
        // SAFETY: null transform and a valid output, with no caller mesh data retained.
        unsafe {
            expect(
                w3d_node_create(engine, mesh, lit, null(), &mut node),
                W3D_STATUS_INVALID_ARGUMENT,
            );
            assert_eq!(node, 0);
            expect(
                w3d_node_create(engine, mesh, unlit, null(), &mut node),
                W3D_STATUS_OK,
            );
            expect(
                w3d_mesh_update_vertices(engine, mesh, 0, null(), 0),
                W3D_STATUS_INVALID_ARGUMENT,
            );
        }
        expect(
            w3d_node_set_material(engine, node, lit),
            W3D_STATUS_INVALID_ARGUMENT,
        );
        expect(w3d_mesh_destroy(other, mesh), W3D_STATUS_INVALID_HANDLE);
        expect(w3d_node_destroy(engine, node), W3D_STATUS_OK);
        expect(w3d_mesh_destroy(engine, mesh), W3D_STATUS_OK);
    }

    let source = standard_triangle();
    let mut old_mesh = 0;
    let mut old_node = 0;
    // SAFETY: valid standard vertices, no indices, and writable disjoint outputs.
    unsafe {
        expect(
            w3d_mesh_create_standard(
                engine,
                source.as_ptr().cast(),
                3,
                null(),
                0,
                W3D_MESH_USAGE_DYNAMIC,
                &mut old_mesh,
            ),
            W3D_STATUS_OK,
        );
        expect(
            w3d_mesh_update_vertices(
                engine,
                old_mesh,
                0,
                source.as_ptr().cast(),
                size_of_val(&source),
            ),
            W3D_STATUS_OK,
        );
        expect(
            w3d_node_create(engine, old_mesh, lit, null(), &mut old_node),
            W3D_STATUS_OK,
        );
    }
    expect(w3d_node_destroy(engine, old_node), W3D_STATUS_OK);
    expect(w3d_mesh_destroy(engine, old_mesh), W3D_STATUS_OK);
    expect(w3d_material_destroy(engine, unlit), W3D_STATUS_OK);
    expect(w3d_material_destroy(engine, lit), W3D_STATUS_OK);
}

pub(super) fn check(engine: W3DEngine, other: W3DEngine) {
    check_rejections(engine);
    std::thread::spawn(move || {
        let source = standard_triangle();
        // SAFETY: the source is a valid, live array and there are no indices.
        unsafe {
            expect_refusal(
                engine,
                source.as_ptr().cast(),
                size_of_val(&source),
                null(),
                0,
                W3D_STATUS_WRONG_THREAD,
                0,
            );
        }
    })
    .join()
    .unwrap();
    check_source_admission(engine);
    check_layouts(engine, other);
}
