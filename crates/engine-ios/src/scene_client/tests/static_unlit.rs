#![cfg(test)]

use super::super::client::MeshMeta;
use super::super::command::queued;
use super::{CUSTOM, pair, translation};
use crate::{
    ClientError, LodLevelSpec, LodSpec, MaskMaterialSpec, MaterialSpec, NodeId, PbrMaterialSpec,
    SceneClient, StaticUnlitError, StaticUnlitMesh,
};
use engine_core::glam::{Mat4, Vec2};
use engine_core::{
    Color, Indices, MeshData, MeshError, PrimitiveTopology, StandardVertex, VertexFormat,
    VertexSemantic, primitives,
};
use engine_render::{InstanceTransform, MeshUsage, NoHooks, Scene, ShaderHandle};

fn standard(uv: [f32; 2], color: [f32; 4], indices: Option<Indices>) -> MeshData {
    MeshData::from_standard_vertices(
        vec![
            StandardVertex::new([1.0, -0.0, -2.0], [1.0, 0.0, 0.0], [0.0; 2], [1.0; 4]),
            StandardVertex::new([0.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0; 2], [1.0; 4]),
            StandardVertex::new([-1.0, 0.0, 3.0], [0.0, 0.0, 1.0], uv, color),
        ],
        indices,
    )
    .unwrap()
}

fn packed() -> StaticUnlitMesh {
    let standard = standard([0.0; 2], [1.0; 4], None);
    StaticUnlitMesh::from_standard_bytes(&standard.vertex_data, None).unwrap()
}

#[test]
fn four_layouts_preserve_all_significant_bytes_and_bounds() {
    for (uv, color, stride, indices) in [
        ([0.0; 2], [1.0; 4], 12, None),
        ([-0.0, 0.0], [1.0; 4], 20, Some(Indices::U16(vec![2, 0, 1]))),
        (
            [0.0; 2],
            [4.0, -0.0, 2.0, 0.0],
            28,
            Some(Indices::U32(vec![2, 0, 1])),
        ),
        ([1.25, -0.5], [0.0, 1.0, 3.0, 0.4], 36, None),
    ] {
        let original = standard(uv, color, indices.clone());
        let mut unaligned = Vec::with_capacity(original.vertex_data.len() + 1);
        let prefix = usize::from((unaligned.as_ptr() as usize).is_multiple_of(align_of::<f32>()));
        unaligned.resize(prefix, 0xff);
        unaligned.extend_from_slice(&original.vertex_data);
        let source = &unaligned[prefix..];
        assert!(!(source.as_ptr() as usize).is_multiple_of(align_of::<f32>()));

        let index_bytes = indices.as_ref().map_or(0, |i| i.as_bytes().len());
        let index_ptr = indices.as_ref().map(|i| i.as_bytes().as_ptr());
        let mesh = StaticUnlitMesh::from_standard_bytes(source, indices).unwrap();
        drop(unaligned);
        assert_eq!(mesh.stride(), stride);
        assert_eq!(mesh.vertex_count(), 3);
        assert_eq!(mesh.vertex_bytes(), 3 * stride as usize);
        assert_eq!(mesh.index_bytes(), index_bytes);

        let (mut inbox, mut client) = pair();
        let id = client.create_static_unlit_mesh(mesh).unwrap();
        assert_eq!(inbox.apply(usize::MAX), 1);
        let handle = inbox.mesh_handle(id).unwrap();
        let scene: &Scene = inbox.scene();
        let shader = scene.shader_info(ShaderHandle::UNLIT).unwrap();
        assert_eq!(
            shader
                .vertex_inputs
                .iter()
                .filter(|input| input.location < 11)
                .map(|input| (input.location, input.components))
                .collect::<Vec<_>>(),
            [(0, 3), (2, 2), (3, 4)]
        );
        let actual = scene.mesh(handle).unwrap();
        let info = scene.mesh_info(handle).unwrap();
        assert_eq!(info.usage, MeshUsage::Static);
        assert_eq!(info.bounds, original.bounds());
        assert_eq!(actual.topology, PrimitiveTopology::TriangleList);
        assert_eq!(actual.indices, original.indices);
        assert_eq!(
            actual.indices.as_ref().map(|i| i.as_bytes().as_ptr()),
            index_ptr,
            "the original indices move through without reallocation"
        );
        assert_eq!(actual.vertex_data.capacity(), 3 * stride as usize);
        let position = actual.layout.find(VertexSemantic::Position).unwrap();
        assert_eq!((position.offset, position.shader_location), (0, 0));
        assert_eq!(position.format, VertexFormat::Float32x3);
        assert!(actual.layout.find(VertexSemantic::Normal).is_none());
        let uv = actual.layout.find(VertexSemantic::TexCoord(0));
        let color = actual.layout.find(VertexSemantic::Color(0));
        assert_eq!(uv.is_some(), matches!(stride, 20 | 36));
        assert_eq!(color.is_some(), matches!(stride, 28 | 36));
        for (full, compact) in original
            .vertex_data
            .as_chunks::<48>()
            .0
            .iter()
            .zip(actual.vertex_data.chunks_exact(stride as usize))
        {
            assert_eq!(&compact[..12], &full[..12]);
            if let Some(uv) = uv {
                assert_eq!((uv.offset, uv.shader_location), (12, 2));
                assert_eq!(uv.format, VertexFormat::Float32x2);
                assert_eq!(&compact[12..20], &full[24..32]);
            }
            if let Some(color) = color {
                assert_eq!(color.offset, if uv.is_some() { 20 } else { 12 });
                assert_eq!(color.shader_location, 3);
                assert_eq!(color.format, VertexFormat::Float32x4);
                assert_eq!(&compact[color.offset as usize..], &full[32..48]);
            }
        }
        assert_eq!(client.poll_error(), None);
    }
}

#[test]
fn refuses_malformed_standard_bytes_indices_and_all_nonfinite_components() {
    use StaticUnlitError::{Mesh, NonFinite};
    assert_eq!(
        StaticUnlitMesh::from_standard_bytes(&[], None).unwrap_err(),
        Mesh(MeshError::EmptyMesh)
    );
    let standard = standard([0.0; 2], [1.0; 4], None);
    assert_eq!(
        StaticUnlitMesh::from_standard_bytes(&standard.vertex_data[1..], None).unwrap_err(),
        Mesh(MeshError::VertexDataNotMultipleOfStride {
            len: 143,
            stride: 48
        })
    );
    assert_eq!(
        StaticUnlitMesh::from_standard_bytes(&standard.vertex_data[..96], None).unwrap_err(),
        Mesh(MeshError::InvalidElementCount {
            topology: PrimitiveTopology::TriangleList,
            count: 2
        })
    );
    for (indices, expected) in [
        (Indices::U16(vec![]), MeshError::EmptyMesh),
        (
            Indices::U32(vec![0, 1]),
            MeshError::InvalidElementCount {
                topology: PrimitiveTopology::TriangleList,
                count: 2,
            },
        ),
        (
            Indices::U16(vec![0, 1, 3]),
            MeshError::IndexOutOfRange {
                index: 3,
                vertex_count: 3,
            },
        ),
        (
            Indices::U32(vec![0, 1, u32::MAX]),
            MeshError::IndexOutOfRange {
                index: u32::MAX,
                vertex_count: 3,
            },
        ),
    ] {
        assert_eq!(
            StaticUnlitMesh::from_standard_bytes(&standard.vertex_data, Some(indices)).unwrap_err(),
            Mesh(expected)
        );
    }
    for component in 0..12 {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bytes = standard.vertex_data.clone();
            let offset = 96 + component * 4;
            bytes[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
            assert_eq!(
                StaticUnlitMesh::from_standard_bytes(&bytes, None).unwrap_err(),
                NonFinite {
                    vertex: 2,
                    component: component as u8
                }
            );
        }
    }
}

#[test]
fn queues_only_packed_bytes_and_rejected_creates_leave_no_state() {
    let (mut inbox, mut client) = pair();
    let standard = standard([0.0; 2], [1.0; 4], Some(Indices::U16(vec![0, 2, 1])));
    let make = || {
        StaticUnlitMesh::from_standard_bytes(&standard.vertex_data, standard.indices.clone())
            .unwrap()
    };
    client.request_frame();
    let initial = client.stats();
    let expected = queued(42);
    client.set_queue_limit(initial.queued_bytes + expected);
    assert!(matches!(client.admits(150), Err(ClientError::Busy { .. })));
    let mesh = client.create_static_unlit_mesh(make()).unwrap();
    let ready = client.stats();
    assert_eq!(ready.queued_bytes - initial.queued_bytes, expected);
    assert_eq!(ready.requested - initial.requested, 1);
    assert_eq!(ready.queued_commands - initial.queued_commands, 1);
    assert!(matches!(
        client.create_static_unlit_mesh(make()),
        Err(ClientError::Busy { .. })
    ));
    assert_eq!(client.stats(), ready);
    assert_eq!(client.meshes.len(), 1);
    assert!(client.has_mesh(mesh));
    assert_eq!(inbox.apply(usize::MAX), 2);
    client.set_queue_limit(1);
    assert!(
        client.create_static_unlit_mesh(make()).is_ok(),
        "an empty queue admits one oversized payload"
    );
    assert_eq!(inbox.apply(usize::MAX), 1);
    assert_eq!(client.poll_error(), None);
}

#[test]
fn requires_builtin_unlit_even_when_shared_and_preserves_ordinary_dynamic_meshes() {
    let (mut inbox, mut client) = pair();
    let (mut foreign_inbox, mut foreign) = pair();
    // Use the exact same bytes and stride with the ordinary entry point. Restrictions follow
    // the opt-in entry point and not a guess about any particular vertex layout.
    let ordinary = client
        .create_mesh(packed().into_mesh(), MeshUsage::Dynamic)
        .unwrap();
    let compact = client.create_static_unlit_mesh(packed()).unwrap();
    let white = client
        .create_material(MaterialSpec::unlit(Color::WHITE))
        .unwrap();
    let green = client
        .create_material(MaterialSpec::unlit(Color::GREEN))
        .unwrap();
    let lit = client
        .create_material(MaterialSpec::lit(Color::RED))
        .unwrap();
    let masked = client
        .create_mask_material(MaskMaterialSpec::new(Color::WHITE, 0.5))
        .unwrap();
    let pbr = client
        .create_pbr_material(PbrMaterialSpec::new(Color::WHITE))
        .unwrap();
    let shader = client.create_shader("Unlit", CUSTOM).unwrap();
    let mut custom = MaterialSpec::custom(shader);
    custom.params = vec![0; 32];
    let custom = client.create_material(custom).unwrap();
    let foreign_material = foreign
        .create_material(MaterialSpec::unlit(Color::WHITE))
        .unwrap();
    let foreign_mesh = foreign.create_static_unlit_mesh(packed()).unwrap();

    assert_eq!(size_of::<NodeId>(), 8);
    assert_eq!(size_of::<(NodeId, ())>(), 8);
    assert_eq!(size_of::<(NodeId, bool)>(), 16);
    assert_eq!(size_of::<MeshMeta>(), 12);
    assert_eq!(client.unlit_nodes.capacity(), 0);
    eprintln!(
        "Static Unlit bookkeeping adds {} bytes per client and allocates no set buckets for ordinary nodes",
        size_of_val(&client.unlit_nodes)
    );
    let ordinary_node = client.create_node(ordinary, lit, Mat4::IDENTITY).unwrap();
    assert_eq!(client.unlit_nodes.capacity(), 0);
    let first = client.create_node(compact, white, Mat4::IDENTITY).unwrap();
    let second = client
        .create_node(compact, white, translation(2.0))
        .unwrap();
    assert_eq!(client.unlit_nodes.len(), 2);

    let before = client.stats();
    let foreign_before = foreign.stats();
    for material in [lit, masked, pbr, custom] {
        assert!(matches!(
            client.create_node(compact, material, Mat4::IDENTITY),
            Err(ClientError::InvalidArgument(_))
        ));
        for node in [first, second] {
            assert!(matches!(
                client.set_node_material(node, material),
                Err(ClientError::InvalidArgument(_))
            ));
        }
    }
    assert_eq!(
        client.create_node(foreign_mesh, white, Mat4::IDENTITY),
        Err(ClientError::InvalidHandle("mesh"))
    );
    assert_eq!(
        client.create_node(compact, foreign_material, Mat4::IDENTITY),
        Err(ClientError::InvalidHandle("material"))
    );
    assert_eq!(
        client.set_node_material(first, foreign_material),
        Err(ClientError::InvalidHandle("material"))
    );
    assert_eq!(
        foreign.set_node_material(first, foreign_material),
        Err(ClientError::InvalidHandle("node"))
    );
    assert_eq!(
        foreign.create_node(compact, foreign_material, Mat4::IDENTITY),
        Err(ClientError::InvalidHandle("mesh"))
    );
    for bytes in [vec![], vec![0; 12]] {
        assert!(matches!(
            client.update_mesh_vertices(compact, 0, bytes),
            Err(ClientError::InvalidArgument(_))
        ));
    }
    assert!(matches!(
        client.set_material_params(white, vec![0; 32]),
        Err(ClientError::InvalidArgument(_))
    ));
    assert_eq!(client.stats(), before);
    assert_eq!(foreign.stats(), foreign_before);
    assert_eq!(client.nodes.len(), 3);

    let updated_position = [9.0_f32, 0.0, 2.0]
        .map(f32::to_ne_bytes)
        .as_flattened()
        .to_vec();
    client
        .update_mesh_vertices(ordinary, 0, updated_position.clone())
        .unwrap();
    client.set_node_material(ordinary_node, custom).unwrap();
    client.set_node_material(first, green).unwrap();
    client.set_node_tint(first, Color::RED).unwrap();
    client.set_node_transform(first, translation(1.0)).unwrap();
    client.set_node_casts_shadows(first, false).unwrap();
    client.set_node_visible(first, false).unwrap();
    client
        .set_node_instances(first, Some(vec![InstanceTransform::new(Mat4::IDENTITY)]))
        .unwrap();
    client.set_material_color(green, Color::BLUE).unwrap();
    client.set_frame_hooks(Some(Box::new(NoHooks)));

    inbox.apply(usize::MAX);
    foreign_inbox.apply(usize::MAX);
    let scene = inbox.scene();
    let ordinary = scene.mesh(inbox.mesh_handle(ordinary).unwrap()).unwrap();
    assert_eq!(&ordinary.vertex_data[..12], updated_position);
    let first = scene.node(inbox.node_handle(first).unwrap()).unwrap();
    let second = scene.node(inbox.node_handle(second).unwrap()).unwrap();
    assert_eq!(first.mesh, second.mesh);
    assert_eq!(first.material, inbox.material_handle(green).unwrap());
    assert_eq!(second.material, inbox.material_handle(white).unwrap());
    assert_eq!(first.tint, Color::RED);
    assert_eq!(first.transform, translation(1.0));
    assert!(!first.cast_shadows && !first.visible);
    assert_eq!(first.instance_count(), 1);
    let params = scene
        .material(first.material)
        .unwrap()
        .standard_params()
        .unwrap();
    assert_eq!(params.base_color, Color::BLUE.to_array());
    assert_eq!(client.poll_error(), None);
    assert_eq!(foreign.poll_error(), None);
}

#[test]
fn lod_and_resource_lifetimes_never_clear_the_base_restriction() {
    let (mut inbox, mut client) = pair();
    let ordinary = client
        .create_mesh(primitives::quad(Vec2::ONE), MeshUsage::Static)
        .unwrap();
    let base = client.create_static_unlit_mesh(packed()).unwrap();
    let level = client.create_static_unlit_mesh(packed()).unwrap();
    let white = client
        .create_material(MaterialSpec::unlit(Color::WHITE))
        .unwrap();
    let lit = client
        .create_material(MaterialSpec::lit(Color::RED))
        .unwrap();
    let normal_node = client.create_node(ordinary, white, Mat4::IDENTITY).unwrap();
    let node = client.create_node(base, white, Mat4::IDENTITY).unwrap();
    let ordinary_lod = || LodSpec::new(vec![LodLevelSpec::new(ordinary, 10.0)]);
    let mixed_lod = || {
        LodSpec::new(vec![
            LodLevelSpec::new(ordinary, 5.0),
            LodLevelSpec::new(level, 10.0),
        ])
        .with_cull_distance(20.0)
        .with_hysteresis(0.25)
    };
    client
        .set_node_lod(normal_node, Some(ordinary_lod()))
        .unwrap();
    let before = client.stats();
    assert!(matches!(
        client.set_node_lod(normal_node, Some(mixed_lod())),
        Err(ClientError::InvalidArgument(_))
    ));
    assert!(matches!(
        client.set_node_lod(node, Some(mixed_lod().with_cull_distance(3.0))),
        Err(ClientError::InvalidArgument(_))
    ));
    assert_eq!(client.stats(), before);

    client.set_node_lod(node, Some(mixed_lod())).unwrap();
    inbox.apply(usize::MAX);
    let old_mesh_handle = inbox.mesh_handle(base).unwrap();
    let node_handle = inbox.node_handle(node).unwrap();
    let applied = inbox
        .scene()
        .node(node_handle)
        .unwrap()
        .lod
        .as_ref()
        .unwrap();
    assert_eq!(
        applied.levels()[0].mesh,
        inbox.mesh_handle(ordinary).unwrap()
    );
    assert_eq!(applied.levels()[1].mesh, inbox.mesh_handle(level).unwrap());
    assert_eq!(applied.cull_distance(), Some(20.0));
    assert_eq!(applied.hysteresis(), 0.25);
    let fallback = inbox
        .scene()
        .node(inbox.node_handle(normal_node).unwrap())
        .unwrap()
        .lod
        .as_ref()
        .unwrap();
    assert_eq!(fallback.levels().len(), 1);
    assert_eq!(fallback.levels()[0].distance, 10.0);

    client.destroy_material(white).unwrap();
    client.destroy_mesh(base).unwrap();
    let restored_white = client
        .create_material(MaterialSpec::unlit(Color::WHITE))
        .unwrap();
    let restored_mesh = client
        .create_mesh(primitives::quad(Vec2::ONE), MeshUsage::Static)
        .unwrap();
    assert_ne!(restored_mesh, base);
    assert_ne!(restored_white, white);
    let replacement = client
        .create_node(restored_mesh, lit, Mat4::IDENTITY)
        .unwrap();
    assert_eq!(client.unlit_nodes.len(), 1);

    let refused_switch = |client: &mut SceneClient| {
        let before = client.stats();
        assert!(matches!(
            client.set_node_material(node, lit),
            Err(ClientError::InvalidArgument(_))
        ));
        assert_eq!(
            client.set_node_material(node, white),
            Err(ClientError::InvalidHandle("material"))
        );
        assert_eq!(client.stats(), before);
    };
    refused_switch(&mut client);
    client.set_node_material(node, restored_white).unwrap();
    client.set_node_lod(node, Some(ordinary_lod())).unwrap();
    refused_switch(&mut client);
    client.set_node_lod(node, None).unwrap();
    refused_switch(&mut client);
    client.set_node_lod(node, Some(mixed_lod())).unwrap();
    client.destroy_mesh(level).unwrap();
    refused_switch(&mut client);
    let before = client.stats();
    assert_eq!(
        client.set_node_lod(node, Some(mixed_lod())),
        Err(ClientError::InvalidHandle("mesh"))
    );
    assert_eq!(client.stats(), before);

    inbox.apply(usize::MAX);
    let applied = inbox.scene().node(node_handle).unwrap();
    assert_eq!(applied.mesh, old_mesh_handle);
    assert_ne!(applied.mesh, inbox.mesh_handle(restored_mesh).unwrap());
    assert!(inbox.scene().mesh_info(applied.mesh).is_none());
    assert_eq!(
        applied.material,
        inbox.material_handle(restored_white).unwrap()
    );
    let levels = applied.lod.as_ref().unwrap().levels();
    assert_eq!(Some(levels[0].mesh), inbox.mesh_handle(ordinary));
    assert_eq!(levels[0].distance, 5.0);
    assert_eq!(levels[1].distance, 10.0);
    assert!(inbox.scene().mesh_info(levels[1].mesh).is_none());
    assert_eq!(
        inbox
            .scene()
            .node(inbox.node_handle(replacement).unwrap())
            .unwrap()
            .material,
        inbox.material_handle(lit).unwrap()
    );
    assert_eq!(client.poll_error(), None);

    client.destroy_node(node).unwrap();
    assert!(client.unlit_nodes.is_empty());
    assert_eq!(
        client.set_node_material(node, lit),
        Err(ClientError::InvalidHandle("node"))
    );
    assert_eq!(
        client.create_node(base, restored_white, Mat4::IDENTITY),
        Err(ClientError::InvalidHandle("mesh"))
    );
    let fresh = client.create_static_unlit_mesh(packed()).unwrap();
    assert!(matches!(
        client.create_node(fresh, lit, Mat4::IDENTITY),
        Err(ClientError::InvalidArgument(_))
    ));
    let fresh_node = client
        .create_node(fresh, restored_white, Mat4::IDENTITY)
        .unwrap();
    assert_ne!(fresh_node, node);
    assert_eq!(client.unlit_nodes.len(), 1);
    inbox.apply(usize::MAX);
    assert_eq!(client.poll_error(), None);
}

#[cfg(feature = "experimental-metal")]
#[test]
fn custom_msl_fragment_does_not_qualify_as_builtin_unlit() {
    let (mut inbox, mut client) = pair();
    let compact = client.create_static_unlit_mesh(packed()).unwrap();
    let white = client
        .create_material(MaterialSpec::unlit(Color::WHITE))
        .unwrap();
    let node = client.create_node(compact, white, Mat4::IDENTITY).unwrap();
    let msl = "#include <metal_stdlib>\nusing namespace metal;\nfragment float4 fs_main() { return float4(1.0); }";
    // SAFETY: the fragment consumes no stage inputs or bound resources.
    let shader = unsafe { client.create_shader_with_msl_fragment("Unlit", CUSTOM, msl) }.unwrap();
    let mut spec = MaterialSpec::custom(shader);
    spec.params = vec![0; 32];
    let material = client.create_material(spec).unwrap();
    let before = client.stats();
    assert!(matches!(
        client.create_node(compact, material, Mat4::IDENTITY),
        Err(ClientError::InvalidArgument(_))
    ));
    assert!(matches!(
        client.set_node_material(node, material),
        Err(ClientError::InvalidArgument(_))
    ));
    assert_eq!(client.stats(), before);
    inbox.apply(usize::MAX);
    let actual = inbox
        .scene()
        .node(inbox.node_handle(node).unwrap())
        .unwrap();
    assert_eq!(Some(actual.material), inbox.material_handle(white));
    assert_eq!(client.poll_error(), None);
}
