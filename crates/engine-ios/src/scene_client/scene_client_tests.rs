//! The client and the inbox together: ids, validation, ordering, the error queue and requests.
use super::ids::KIND_SHIFT;
use super::shared::Queued;
use super::*;
use engine_core::glam::{Mat4, Vec2, Vec3};
use engine_core::{
    Camera, Color, ImageData, LocalLight, MeshData, PixelFormat, Projection, SpotCone,
    VertexFormat, VertexLayout, VertexSemantic, primitives,
};
use engine_render::{
    AmbientOcclusion, ImmediateData, InstanceTransform, MeshUsage, RenderSettings,
    ResourceRetention, TextureOptions,
};
use std::f32::consts::FRAC_PI_2;
use std::mem::{size_of, size_of_val};
use std::sync::atomic::Ordering;

fn pair() -> (SceneInbox, SceneClient) {
    scene_channel(ResourceRetention::KeepCpuCopies)
}

const CUSTOM: &str = r"
struct Globals { view_proj: mat4x4<f32>, pad: array<vec4<f32>, 12> };
@group(0) @binding(0) var<uniform> globals: Globals;
struct Params { color: vec4<f32>, extra: vec4<f32> };
@group(1) @binding(0) var<uniform> params: Params;
@vertex fn vs_main(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return globals.view_proj * vec4<f32>(position, 1.0);
}
@fragment fn fs_main() -> @location(0) vec4<f32> { return params.color; }
";

fn translation(x: f32) -> Mat4 {
    Mat4::from_translation(Vec3::new(x, 0.0, 0.0))
}

#[test]
fn ids_are_typed_unique_and_never_zero() {
    let (_, mut client) = pair();
    let a = client
        .create_mesh(primitives::cube(1.0), MeshUsage::Static)
        .unwrap();
    let b = client
        .create_mesh(primitives::cube(1.0), MeshUsage::Static)
        .unwrap();
    let t = client
        .create_texture(
            ImageData::solid(Color::WHITE, 2, 2).unwrap(),
            TextureOptions::default(),
        )
        .unwrap();
    assert_ne!(a, b);
    assert!(a.get() != 0 && t.get() != 0);
    assert_ne!(a.get() >> KIND_SHIFT, t.get() >> KIND_SHIFT, "kinds differ");
    assert!(!ShaderId::from_raw(a.get()).is_builtin());
    assert!(ShaderId::UNLIT.is_builtin() && ShaderId::STANDARD.is_builtin());
    // A texture id is not a mesh, and another client's mesh is not this client's.
    assert!(!client.has_mesh(MeshId::from_raw(t.get())));
    let (_, mut other) = pair();
    assert_eq!(
        other.destroy_mesh(a),
        Err(ClientError::InvalidHandle("mesh"))
    );
    client.destroy_mesh(a).unwrap();
    assert_eq!(
        client.destroy_mesh(a),
        Err(ClientError::InvalidHandle("mesh")),
        "stale"
    );
}

#[test]
fn invalid_input_is_refused_synchronously_and_nothing_is_sent() {
    let (mut inbox, mut client) = pair();
    let sent = |client: &SceneClient| client.stats().requested;
    let before = sent(&client);
    // A mesh attribute at a location reserved for instance data.
    let layout = VertexLayout::builder()
        .attribute(VertexSemantic::Position, VertexFormat::Float32x3)
        .attribute_at(VertexSemantic::Custom(0), VertexFormat::Float32, 11)
        .build()
        .unwrap();
    let reserved = MeshData::new(
        layout,
        vec![0; 16 * 3],
        None,
        engine_core::PrimitiveTopology::TriangleList,
    )
    .unwrap();
    assert!(matches!(
        client.create_mesh(reserved, MeshUsage::Static),
        Err(ClientError::InvalidData(_))
    ));
    let huge = ImageData {
        width: MAX_TEXTURE_SIZE + 1,
        height: 1,
        format: PixelFormat::Rgba8Unorm,
        pixels: vec![0; (MAX_TEXTURE_SIZE as usize + 1) * 4],
    };
    assert!(matches!(
        client.create_texture(huge, TextureOptions::default()),
        Err(ClientError::InvalidData(_))
    ));
    let short = ImageData {
        width: 2,
        height: 2,
        format: PixelFormat::Rgba8Unorm,
        pixels: vec![0; 3],
    };
    assert!(matches!(
        client.create_texture(short, TextureOptions::default()),
        Err(ClientError::InvalidData(_))
    ));
    assert!(matches!(
        client.create_shader("bad", "fn nope("),
        Err(ClientError::Shader(_))
    ));
    assert!(matches!(
        client.create_buffer(vec![0; 6]),
        Err(ClientError::InvalidArgument(_))
    ));
    assert!(matches!(
        client.create_buffer(Vec::new()),
        Err(ClientError::InvalidArgument(_))
    ));
    let mut params = MaterialSpec::custom(ShaderId::UNLIT);
    params.params = vec![0; 17];
    assert!(matches!(
        client.create_material(params),
        Err(ClientError::InvalidData(_))
    ));
    let mut missing = MaterialSpec::lit(Color::RED);
    missing.textures[0] = Some(TextureId::from_raw(42));
    assert_eq!(
        client.create_material(missing),
        Err(ClientError::InvalidHandle("texture"))
    );
    assert_eq!(
        client.destroy_shader(ShaderId::STANDARD),
        Err(ClientError::InvalidArgument(
            "the built-in shaders cannot be destroyed".to_owned()
        ))
    );
    let camera = Camera {
        projection: Projection::Perspective {
            fov_y: 0.0,
            near: 0.1,
            far: 10.0,
        },
        ..Camera::default()
    };
    assert!(client.set_camera(camera).is_err());
    assert!(
        client
            .set_clear_color(Color::new(f32::NAN, 0.0, 0.0, 1.0))
            .is_err()
    );

    // A static mesh takes no vertex updates; a dynamic one takes whole vertices in range.
    let quad = primitives::quad(Vec2::ONE);
    let stride = quad.layout.stride as usize;
    let fixed = client.create_mesh(quad.clone(), MeshUsage::Static).unwrap();
    let dynamic = client.create_mesh(quad, MeshUsage::Dynamic).unwrap();
    let after_creation = sent(&client);
    assert!(
        client
            .update_mesh_vertices(fixed, 0, vec![0; stride])
            .is_err()
    );
    assert!(
        client
            .update_mesh_vertices(dynamic, 0, vec![0; stride - 4])
            .is_err()
    );
    assert!(
        client
            .update_mesh_vertices(dynamic, 4, vec![0; stride])
            .is_err()
    );
    assert_eq!(
        sent(&client),
        after_creation,
        "nothing sent for refused changes"
    );
    assert_eq!(after_creation, before + 2);
    client
        .update_mesh_vertices(dynamic, 3, vec![0; stride])
        .unwrap();
    assert_eq!(inbox.apply(usize::MAX), 3);
    assert!(client.poll_error().is_none(), "{:?}", client.poll_error());
}

#[test]
fn commands_apply_in_order_and_map_ids_to_handles() {
    let (mut inbox, mut client) = pair();
    let mesh = client
        .create_mesh(primitives::cube(1.0), MeshUsage::Static)
        .unwrap();
    let texture = client
        .create_texture(
            ImageData::solid(Color::WHITE, 4, 4).unwrap(),
            TextureOptions::default(),
        )
        .unwrap();
    let buffer = client.create_buffer(vec![1; 32]).unwrap();
    let shader = client.create_shader("custom", CUSTOM).unwrap();
    let mut lit = MaterialSpec::lit(Color::RED);
    lit.textures[0] = Some(texture);
    let lit = client.create_material(lit).unwrap();
    let mut custom = MaterialSpec::custom(shader);
    assert!(
        client.create_material(custom.clone()).is_err(),
        "too few parameter bytes for the shader"
    );
    custom.params = vec![0; 32];
    custom.buffers.push(buffer);
    let custom = client.create_material(custom).unwrap();
    let node = client.create_node(mesh, lit, translation(1.0)).unwrap();
    client.set_material_color(lit, Color::BLUE).unwrap();
    assert!(client.set_material_color(custom, Color::BLUE).is_err());
    assert!(client.set_material_params(lit, vec![0; 32]).is_err());
    client.set_material_params(custom, vec![7; 32]).unwrap();
    client.set_node_tint(node, Color::GREEN).unwrap();
    client.set_node_visible(node, false).unwrap();
    client.set_node_material(node, custom).unwrap();
    client
        .set_node_instances(
            node,
            Some(vec![InstanceTransform::new(translation(2.0)); 3]),
        )
        .unwrap();
    let immediates = ImmediateData::new(vec![5; 16]).unwrap();
    client
        .set_node_immediates(node, Some(immediates.clone()))
        .unwrap();
    client.update_buffer(buffer, 4, vec![9; 4]).unwrap();
    assert!(client.update_buffer(buffer, 30, vec![9; 4]).is_err());

    // Nothing is applied until the inbox applies it; then in order, bounded per call.
    assert_eq!(inbox.scene().node_count(), 0);
    assert_eq!(inbox.apply(3), 3);
    assert_eq!(inbox.scene().mesh_count(), 1);
    assert_eq!(inbox.scene().material_count(), 0);
    let rest = inbox.apply(usize::MAX);
    assert_eq!(inbox.received(), 3 + rest as u64);
    assert_eq!(client.stats().commands_applied, inbox.received());
    assert!(client.poll_error().is_none());

    let scene = inbox.scene();
    let handle = inbox.node_handle(node).unwrap();
    let drawn = scene.node(handle).unwrap();
    assert_eq!(drawn.mesh, inbox.mesh_handle(mesh).unwrap());
    assert_eq!(drawn.material, inbox.material_handle(custom).unwrap());
    assert_eq!(drawn.transform, translation(1.0));
    assert_eq!(drawn.tint, Color::GREEN);
    assert!(!drawn.visible);
    assert_eq!(drawn.instance_count(), 3);
    assert_eq!(drawn.immediates.as_ref(), Some(&immediates));
    let material = scene.material(inbox.material_handle(lit).unwrap()).unwrap();
    assert_eq!(
        material.standard_params().unwrap().base_color,
        Color::BLUE.to_array()
    );
    assert_eq!(material.textures[0], inbox.texture_handle(texture));
    let custom_material = scene
        .material(inbox.material_handle(custom).unwrap())
        .unwrap();
    assert_eq!(custom_material.params, vec![7; 32]);
    assert_eq!(custom_material.shader, inbox.shader_handle(shader).unwrap());
    assert_eq!(
        custom_material.buffers,
        vec![inbox.buffer_handle(buffer).unwrap()]
    );
    let bytes = scene
        .buffer_data(inbox.buffer_handle(buffer).unwrap())
        .unwrap();
    assert_eq!(&bytes[..8], &[1, 1, 1, 1, 9, 9, 9, 9]);
}

#[test]
fn a_burst_of_a_thousand_commands_is_applied_in_order() {
    let (mut inbox, mut client) = pair();
    let mesh = client
        .create_mesh(primitives::cube(1.0), MeshUsage::Static)
        .unwrap();
    let material = client
        .create_material(MaterialSpec::lit(Color::RED))
        .unwrap();
    let node = client.create_node(mesh, material, Mat4::IDENTITY).unwrap();
    inbox.apply(usize::MAX);
    let mut churn = Vec::new();
    for i in 0..1000 {
        match i % 4 {
            // Creations and destructions interleaved: out of order, a destroy would miss.
            0 => churn.push(client.create_node(mesh, material, Mat4::IDENTITY).unwrap()),
            1 => client.destroy_node(churn.pop().unwrap()).unwrap(),
            _ => client
                .set_node_transform(node, translation(i as f32))
                .unwrap(),
        }
    }
    assert_eq!(inbox.apply(usize::MAX), 1000);
    assert!(client.poll_error().is_none(), "{:?}", client.poll_error());
    let handle = inbox.node_handle(node).unwrap();
    assert_eq!(
        inbox.scene().node(handle).unwrap().transform,
        translation(999.0),
        "the last transform wins"
    );
    assert_eq!(inbox.scene().node_count(), 1);
}

#[test]
fn churn_leaves_the_scene_and_the_maps_flat() {
    let (mut inbox, mut client) = pair();
    let round = |client: &mut SceneClient| {
        let mesh = client
            .create_mesh(primitives::cube(1.0), MeshUsage::Static)
            .unwrap();
        let texture = client
            .create_texture(
                ImageData::solid(Color::WHITE, 2, 2).unwrap(),
                TextureOptions::default(),
            )
            .unwrap();
        let mut spec = MaterialSpec::unlit(Color::WHITE);
        spec.textures[0] = Some(texture);
        let material = client.create_material(spec).unwrap();
        let node = client.create_node(mesh, material, Mat4::IDENTITY).unwrap();
        client.destroy_node(node).unwrap();
        client.destroy_material(material).unwrap();
        client.destroy_texture(texture).unwrap();
        client.destroy_mesh(mesh).unwrap();
    };
    for _ in 0..200 {
        round(&mut client);
        inbox.apply(usize::MAX);
    }
    let scene = inbox.scene();
    assert_eq!(
        (
            scene.mesh_count(),
            scene.texture_count(),
            scene.material_count(),
            scene.node_count()
        ),
        (0, 0, 0, 0)
    );
    assert!(inbox.meshes.is_empty() && inbox.textures.is_empty());
    assert!(inbox.materials.is_empty() && inbox.nodes.is_empty());
    assert!(client.meshes.is_empty() && client.nodes.is_empty());
    assert!(client.poll_error().is_none());
}

#[test]
fn render_thread_errors_are_queued_bounded_and_never_wait() {
    let (mut inbox, mut client) = pair();
    // Commands that only the render thread can find wrong: ids it never saw.
    for raw in 0..(MAX_QUEUED_ERRORS as u64 + 10) {
        client.send(SceneCommand::DestroyMesh(MeshId::from_raw(raw + 1)));
    }
    // While the UI thread holds the queue, the render thread keeps its errors for later.
    let held = client.shared.errors.lock().unwrap();
    inbox.apply(4);
    assert_eq!(client.shared.errors_queued.load(Ordering::Relaxed), 0);
    drop(held);
    inbox.apply(usize::MAX);
    let stats = client.stats();
    assert_eq!(stats.errors_queued, MAX_QUEUED_ERRORS as u64);
    assert_eq!(stats.errors_dropped, 10);
    let first = client.poll_error().unwrap();
    assert!(first.starts_with("destroying a mesh"), "{first}");
    let mut left = 1;
    while client.poll_error().is_some() {
        left += 1;
    }
    assert_eq!(left, MAX_QUEUED_ERRORS);
}

#[test]
fn requests_count_until_a_frame_covers_them() {
    let (mut inbox, mut client) = pair();
    assert!(client.enable_queue_pressure());
    assert!(client.is_idle(), "nothing was asked yet");
    client.request_frame();
    client.set_clear_color(Color::BLACK).unwrap();
    assert!(!client.is_idle());
    for covered in [1, 2] {
        assert_eq!(inbox.apply(1), 1);
        assert_eq!(
            client.queue_pressure().unwrap().queued_envelopes,
            2 - covered
        );
        assert_eq!(client.stats().satisfied, covered - 1);
        assert!(!client.is_idle(), "applied is not drawn");
        // What a painter publishes when the admitted frame covers this prefix.
        inbox
            .shared()
            .satisfied
            .store(inbox.received(), Ordering::Release);
        assert_eq!(client.stats().satisfied, covered);
        assert_eq!(client.is_idle(), covered == 2);
    }
    assert_eq!(inbox.scene().clear_color(), Color::BLACK);
}

#[test]
fn a_dropped_inbox_takes_nothing_and_the_client_stays_usable() {
    let (inbox, mut client) = pair();
    drop(inbox);
    let mesh = client
        .create_mesh(primitives::cube(1.0), MeshUsage::Static)
        .unwrap();
    client.destroy_mesh(mesh).unwrap();
    assert!(!client.is_idle(), "nothing will draw it");
}

#[test]
fn levels_of_detail_map_mesh_ids_and_are_validated_first() {
    let (mut inbox, mut client) = pair();
    let fine = client
        .create_mesh(primitives::uv_sphere(0.5, 32, 16), MeshUsage::Static)
        .unwrap();
    let coarse = client
        .create_mesh(primitives::uv_sphere(0.5, 8, 4), MeshUsage::Static)
        .unwrap();
    let material = client
        .create_material(MaterialSpec::lit(Color::WHITE))
        .unwrap();
    let node = client.create_node(fine, material, Mat4::IDENTITY).unwrap();
    let sent = client.stats().requested;

    // Refused on the UI thread, nothing sent.
    let level = |distance| LodLevelSpec::new(coarse, distance);
    let refused = [
        LodSpec::new(vec![level(0.0)]),
        LodSpec::new(vec![level(f32::NAN)]),
        LodSpec::new(vec![level(5.0), level(5.0)]),
        LodSpec::new(vec![level(5.0)]).with_cull_distance(5.0),
        LodSpec::new(vec![]).with_cull_distance(f32::INFINITY),
    ];
    for lod in refused {
        assert!(
            matches!(
                client.set_node_lod(node, Some(lod.clone())),
                Err(ClientError::InvalidArgument(_))
            ),
            "{lod:?}"
        );
    }
    let unknown = LodSpec::new(vec![LodLevelSpec::new(
        MeshId::from_raw(fine.get() + 99),
        1.0,
    )]);
    assert_eq!(
        client.set_node_lod(node, Some(unknown)),
        Err(ClientError::InvalidHandle("mesh"))
    );
    assert_eq!(
        client.set_node_lod(NodeId::from_raw(node.get() + 99), None),
        Err(ClientError::InvalidHandle("node"))
    );
    assert_eq!(client.stats().requested, sent);

    // Applied in order, with the meshes' scene handles.
    let lod = LodSpec::new(vec![level(10.0)])
        .with_cull_distance(40.0)
        .with_hysteresis(0.2);
    client.set_node_lod(node, Some(lod)).unwrap();
    inbox.apply(usize::MAX);
    assert!(client.poll_error().is_none());
    let handle = inbox.node_handle(node).unwrap();
    let applied = inbox.scene().node(handle).unwrap().lod.clone().unwrap();
    assert_eq!(applied.levels().len(), 1);
    assert_eq!(applied.levels()[0].mesh, inbox.mesh_handle(coarse).unwrap());
    assert_eq!(applied.levels()[0].distance, 10.0);
    assert_eq!(applied.cull_distance(), Some(40.0));
    assert_eq!(applied.hysteresis(), 0.2);

    // A cull distance alone, then cleared.
    client
        .set_node_lod(node, Some(LodSpec::new(vec![]).with_cull_distance(3.0)))
        .unwrap();
    inbox.apply(usize::MAX);
    let applied = inbox.scene().node(handle).unwrap().lod.clone().unwrap();
    assert!(applied.levels().is_empty());
    assert_eq!(applied.cull_distance(), Some(3.0));
    client.set_node_lod(node, None).unwrap();
    inbox.apply(usize::MAX);
    assert!(inbox.scene().node(handle).unwrap().lod.is_none());
    assert!(client.poll_error().is_none());
}

#[test]
fn ambient_occlusion_lod_bias_and_render_settings_reach_the_render_thread() {
    let (mut inbox, mut client) = pair();
    let sent = client.stats().requested;
    let bad = [
        AmbientOcclusion {
            radius: 0.0,
            ..AmbientOcclusion::default()
        },
        AmbientOcclusion {
            radius: f32::INFINITY,
            ..AmbientOcclusion::default()
        },
        AmbientOcclusion {
            intensity: 4.5,
            ..AmbientOcclusion::default()
        },
        AmbientOcclusion {
            intensity: f32::NAN,
            ..AmbientOcclusion::default()
        },
        AmbientOcclusion {
            bias: -0.1,
            ..AmbientOcclusion::default()
        },
    ];
    for occlusion in bad {
        assert!(
            client.set_ambient_occlusion(Some(occlusion)).is_err(),
            "{occlusion:?}"
        );
    }
    let zero = RenderSettings {
        sample_count: 0,
        ..RenderSettings::default()
    };
    assert!(client.set_render_settings(zero).is_err());
    for bias in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(client.set_lod_bias(bias).is_err(), "{bias}");
    }
    assert_eq!(client.stats().requested, sent);

    let occlusion = AmbientOcclusion {
        radius: 0.8,
        intensity: 1.5,
        bias: 0.05,
    };
    client.set_ambient_occlusion(Some(occlusion)).unwrap();
    let first = RenderSettings {
        depth_prepass: true,
        ..RenderSettings::default()
    };
    let second = RenderSettings {
        occlusion_culling: true,
        tiled_lighting: true,
        order_independent_transparency: true,
        ..RenderSettings::default()
    };
    client.set_render_settings(first).unwrap();
    client.set_render_settings(second).unwrap();
    assert_eq!(client.stats().requested, sent + 3);
    assert!(
        inbox.take_render_settings().is_none(),
        "nothing applied yet"
    );
    inbox.apply(usize::MAX);
    assert_eq!(inbox.scene().ambient_occlusion(), Some(&occlusion));
    assert_eq!(
        inbox.take_render_settings(),
        Some(second),
        "the last one wins"
    );
    assert!(inbox.take_render_settings().is_none(), "taken once");
    client.set_ambient_occlusion(None).unwrap();
    assert_eq!(inbox.scene().lod_bias(), 1.0);
    client.set_lod_bias(2.5).unwrap();
    inbox.apply(usize::MAX);
    assert!(inbox.scene().ambient_occlusion().is_none());
    assert_eq!(inbox.scene().lod_bias(), 2.5);
    assert!(client.poll_error().is_none());
}

#[test]
fn local_lights_are_validated_first_and_mapped_to_scene_handles() {
    let (mut inbox, mut client) = pair();
    let sent = client.stats().requested;
    let point = LocalLight::point(Vec3::new(1.0, 2.0, 3.0), Color::rgb(1.0, 0.5, 0.25), 4.0)
        .with_range(6.0);
    let spot = LocalLight::spot(
        Vec3::ZERO,
        Vec3::new(0.0, -2.0, 0.0),
        Color::WHITE,
        2.0,
        0.2,
        0.5,
    )
    .with_range(10.0);

    // Refused on the UI thread, nothing sent.
    let cone = |direction, inner, outer| {
        let mut light = spot;
        light.spot = Some(SpotCone {
            direction,
            inner_angle: inner,
            outer_angle: outer,
        });
        light
    };
    let refused = [
        LocalLight {
            position: Vec3::new(f32::NAN, 0.0, 0.0),
            ..point
        },
        LocalLight {
            range: 0.0,
            ..point
        },
        LocalLight {
            range: f32::INFINITY,
            ..point
        },
        LocalLight {
            intensity: -1.0,
            ..point
        },
        LocalLight {
            intensity: f32::NAN,
            ..point
        },
        LocalLight {
            color: Color::rgb(-0.1, 0.0, 0.0),
            ..point
        },
        cone(Vec3::ZERO, 0.1, 0.2),
        cone(Vec3::new(0.0, f32::INFINITY, 0.0), 0.1, 0.2),
        cone(Vec3::NEG_Y, -0.1, 0.2),
        cone(Vec3::NEG_Y, 0.3, 0.2),
        cone(Vec3::NEG_Y, 0.1, 1.6),
        cone(Vec3::NEG_Y, f32::NAN, 0.2),
    ];
    for light in refused {
        assert!(
            matches!(
                client.create_light(light),
                Err(ClientError::InvalidArgument(_))
            ),
            "{light:?}"
        );
    }
    let unknown = LightId::from_raw(42);
    assert_eq!(
        client.set_light(unknown, point),
        Err(ClientError::InvalidHandle("light"))
    );
    assert_eq!(
        client.destroy_light(unknown),
        Err(ClientError::InvalidHandle("light"))
    );
    assert_eq!(client.stats().requested, sent);

    // Applied in order; the spot direction arrives normalised.
    let a = client.create_light(point).unwrap();
    let b = client
        .create_light(cone(Vec3::new(0.0, -2.0, 0.0), 0.0, FRAC_PI_2))
        .unwrap();
    assert!(client.has_light(a) && client.has_light(b));
    assert_eq!(a.get() >> KIND_SHIFT, super::ids::Kind::Light as u64);
    assert!(
        matches!(
            client.set_light(
                a,
                LocalLight {
                    range: -1.0,
                    ..point
                }
            ),
            Err(ClientError::InvalidArgument(_))
        ),
        "an update is checked too"
    );
    inbox.apply(usize::MAX);
    assert!(client.poll_error().is_none());
    assert_eq!(inbox.scene().light_count(), 2);
    let handle_a = inbox.light_handle(a).unwrap();
    let handle_b = inbox.light_handle(b).unwrap();
    assert_eq!(inbox.scene().light(handle_a), Some(&point));
    let applied = inbox.scene().light(handle_b).unwrap().spot.unwrap();
    assert_eq!(applied.direction, Vec3::NEG_Y);
    assert_eq!((applied.inner_angle, applied.outer_angle), (0.0, FRAC_PI_2));

    // Updated, then removed.
    let moved = LocalLight {
        position: Vec3::new(-1.0, 0.0, 0.0),
        ..point
    };
    client.set_light(a, moved).unwrap();
    client.destroy_light(b).unwrap();
    assert!(!client.has_light(b));
    assert_eq!(
        client.destroy_light(b),
        Err(ClientError::InvalidHandle("light")),
        "stale"
    );
    inbox.apply(usize::MAX);
    assert!(client.poll_error().is_none());
    assert_eq!(inbox.scene().light(handle_a), Some(&moved));
    assert_eq!(inbox.scene().light_count(), 1);
    assert!(inbox.light_handle(b).is_none());
    let (_, mut other) = pair();
    assert_eq!(
        other.destroy_light(a),
        Err(ClientError::InvalidHandle("light")),
        "another client's light"
    );
}

/// `count` instances, each a translation by its index.
fn instances(count: usize) -> Vec<InstanceTransform> {
    (0..count)
        .map(|i| InstanceTransform {
            transform: translation(i as f32),
            tint: Color::WHITE,
        })
        .collect()
}

#[test]
fn queued_bytes_follow_send_and_apply() {
    let (mut inbox, mut client) = pair();
    assert_eq!(
        (client.stats().queued_commands, client.stats().queued_bytes),
        (0, 0)
    );
    let mesh = primitives::cube(1.0);
    let mesh_payload = SceneCommand::CreateMesh {
        id: MeshId::from_raw(1),
        mesh: mesh.clone(),
        usage: MeshUsage::Static,
    }
    .payload_bytes();
    assert!(mesh_payload > 0);
    client.create_mesh(mesh, MeshUsage::Static).unwrap();
    client.set_clear_color(Color::BLACK).unwrap();
    let one = std::mem::size_of::<SceneCommand>() as u64;
    let stats = client.stats();
    assert_eq!(stats.queued_commands, 2);
    assert_eq!(stats.queued_bytes, 2 * one + mesh_payload);
    assert_eq!(stats.peak_queued_bytes, stats.queued_bytes);
    assert_eq!(inbox.apply(1), 1);
    assert_eq!(client.stats().queued_commands, 1);
    assert_eq!(client.stats().queued_bytes, one);
    inbox.apply(usize::MAX);
    let stats = client.stats();
    assert_eq!((stats.queued_commands, stats.queued_bytes), (0, 0));
    assert_eq!(
        stats.peak_queued_bytes,
        2 * one + mesh_payload,
        "the peak stays"
    );
}

#[test]
fn pressure_uses_capacity_without_changing_admission_or_the_upload_budget() {
    let (mut inbox, mut client) = pair();
    assert_eq!(client.queue_pressure(), None);
    let buffer = client.create_buffer(vec![0; 4]).unwrap();
    assert!(
        !client.enable_queue_pressure(),
        "a command is already waiting"
    );
    inbox.apply(1);
    assert!(client.enable_queue_pressure());
    assert_eq!(client.queue_pressure(), Some(SceneQueuePressure::default()));
    let logical = size_of::<SceneCommand>() as u64 + 4;
    let envelope = size_of::<Queued>() as u64;
    client.set_queue_limit(2 * logical);
    let mut expected = 0;
    for value in [1u8, 2] {
        let mut bytes = Vec::with_capacity(512 * 1024);
        bytes.extend_from_slice(&[value; 4]);
        expected += envelope + bytes.capacity() as u64;
        client.update_buffer(buffer, 0, bytes).unwrap();
    }
    assert!(client.enable_queue_pressure(), "already enabled");
    assert!(matches!(
        client.update_buffer(buffer, 0, vec![3; 4]),
        Err(ClientError::Busy { queued, limit }) if queued == 2 * logical && limit == queued
    ));
    assert_eq!(client.stats().queued_bytes, 2 * logical);
    assert_eq!(
        client.queue_pressure().unwrap(),
        SceneQueuePressure {
            queued_envelopes: 2,
            peak_queued_envelopes: 2,
            queued_owned_bytes: expected,
            peak_queued_owned_bytes: expected,
        }
    );
    assert_eq!(
        inbox.apply_within(100, 8),
        2,
        "budget uses both 4-byte writes"
    );
    let pressure = client.queue_pressure().unwrap();
    assert_eq!(
        (pressure.queued_envelopes, pressure.queued_owned_bytes),
        (0, 0)
    );
    assert_eq!(
        (
            pressure.peak_queued_envelopes,
            pressure.peak_queued_owned_bytes
        ),
        (2, expected)
    );
}

#[test]
fn queue_pressure_can_start_as_the_consumer_empties_the_queue() {
    for _ in 0..128 {
        let (mut inbox, mut client) = pair();
        client.request_frame();
        assert!(!client.enable_queue_pressure());
        let consumer = std::thread::spawn(move || {
            assert_eq!(inbox.apply(1), 1);
            inbox
        });
        while !client.enable_queue_pressure() {
            std::thread::yield_now();
        }
        assert_eq!(client.queue_pressure(), Some(SceneQueuePressure::default()));
        client.request_frame();
        assert_eq!(client.queue_pressure().unwrap().queued_envelopes, 1);
        let mut inbox = consumer.join().unwrap();
        assert_eq!(inbox.apply(1), 1);
        assert_eq!(
            client.queue_pressure(),
            Some(SceneQueuePressure {
                queued_envelopes: 0,
                peak_queued_envelopes: 1,
                queued_owned_bytes: 0,
                peak_queued_owned_bytes: size_of::<Queued>() as u64,
            })
        );
    }
}

#[test]
fn pressure_keeps_accepted_commands_in_order_after_a_paused_consumer() {
    let (mut inbox, mut client) = pair();
    let shader = client.create_shader("pressure", CUSTOM).unwrap();
    let mesh = client
        .create_mesh(primitives::cube(1.0), MeshUsage::Static)
        .unwrap();
    let mut spec = MaterialSpec::custom(shader);
    spec.params.resize(32, 0);
    let material = client.create_material(spec).unwrap();
    let node = client.create_node(mesh, material, Mat4::IDENTITY).unwrap();
    inbox.apply(usize::MAX);
    let node_handle = inbox.node_handle(node).unwrap();
    let material_handle = inbox.material_handle(material).unwrap();
    let base = client.stats().commands_applied;
    assert!(client.enable_queue_pressure());
    client.set_queue_limit(1);

    const ROUNDS: u32 = 256;
    let envelope = size_of::<Queued>() as u64;
    let mut expected = 0;
    for i in 1..=ROUNDS {
        let mut params = Vec::with_capacity(4096);
        params.resize(32, i as u8);
        expected += params.capacity() as u64;
        client.set_material_params(material, params).unwrap();
        let mut levels = Vec::with_capacity(64);
        levels.push(LodLevelSpec::new(mesh, i as f32));
        expected += (levels.capacity() * size_of::<LodLevelSpec>()) as u64;
        client
            .set_node_lod(node, Some(LodSpec::new(levels)))
            .unwrap();
        client
            .set_node_transform(node, translation(i as f32))
            .unwrap();
        client.request_frame();
        expected += 4 * envelope;
    }
    let count = u64::from(ROUNDS) * 4;
    let pressure = client.queue_pressure().unwrap();
    assert_eq!(
        pressure,
        SceneQueuePressure {
            queued_envelopes: count,
            peak_queued_envelopes: count,
            queued_owned_bytes: expected,
            peak_queued_owned_bytes: expected,
        }
    );
    assert_eq!(client.stats().requested, base + count);
    assert_eq!(client.stats().commands_applied, base);
    assert!(!client.is_idle());

    // Model the observed state at each prefix, including the otherwise foldable requests.
    for i in 1..=ROUNDS {
        assert_eq!(inbox.apply(3), 3);
        assert!(!inbox.take_frame_request());
        assert_eq!(
            inbox.scene().node(node_handle).unwrap().transform,
            translation(i as f32)
        );
        assert_eq!(
            inbox.scene().material(material_handle).unwrap().params,
            [i as u8; 32]
        );
        assert_eq!(inbox.apply(1), 1);
        assert!(inbox.take_frame_request());
        assert_eq!(client.stats().commands_applied, base + u64::from(i) * 4);
    }
    assert_eq!(inbox.received(), client.stats().requested);
    assert_eq!(client.poll_error(), None);
    let drained = client.queue_pressure().unwrap();
    assert_eq!(
        (drained.queued_envelopes, drained.queued_owned_bytes),
        (0, 0)
    );
    assert_eq!(drained.peak_queued_owned_bytes, expected);

    client.destroy_node(node).unwrap();
    client.destroy_material(material).unwrap();
    client.destroy_mesh(mesh).unwrap();
    client.destroy_shader(shader).unwrap();
    assert_eq!(
        client.set_node_transform(node, Mat4::IDENTITY),
        Err(ClientError::InvalidHandle("node"))
    );
    // Inject render-thread errors after their corresponding destroys to check the
    // consumer's ordering independently of the client's synchronous validation.
    client.send(SceneCommand::SetMaterialParams {
        id: material,
        params: vec![0; 32],
    });
    client.send(SceneCommand::DestroyMesh(mesh));
    assert_eq!(inbox.apply(6), 6);
    assert!(inbox.node_handle(node).is_none());
    assert_eq!(client.stats().commands_applied, base + count + 6);
    assert_eq!(
        client.poll_error().as_deref(),
        Some("setting material parameters: no such material")
    );
    assert!(
        client
            .poll_error()
            .unwrap()
            .starts_with("destroying a mesh")
    );
    assert_eq!(client.poll_error(), None);
}

#[test]
fn pressure_unwinds_hook_ownership_in_fifo_order_and_on_disconnect() {
    use std::sync::{Arc, Mutex};

    struct Hook {
        id: u8,
        released: Arc<Mutex<Vec<u8>>>,
    }

    impl engine_render::FrameHooks for Hook {}

    impl Drop for Hook {
        fn drop(&mut self) {
            self.released.lock().unwrap().push(self.id);
        }
    }

    let (mut inbox, mut client) = pair();
    assert!(client.enable_queue_pressure());
    let released = Arc::new(Mutex::new(Vec::new()));
    let hook = |id| {
        Box::new(Hook {
            id,
            released: Arc::clone(&released),
        })
    };
    let first = hook(1);
    let per_hook = (size_of::<Queued>() + size_of_val(&*first)) as u64;
    client.set_frame_hooks(Some(first));
    client.set_frame_hooks(Some(hook(2)));
    client.set_frame_hooks(Some(hook(3)));
    assert_eq!(
        client.queue_pressure().unwrap().queued_owned_bytes,
        3 * per_hook
    );
    assert_eq!(inbox.apply(1), 1);
    assert!(released.lock().unwrap().is_empty());
    assert_eq!(inbox.apply(1), 1);
    assert_eq!(*released.lock().unwrap(), [1]);
    drop(inbox.take_frame_hooks());
    assert_eq!(*released.lock().unwrap(), [1, 2]);
    drop(inbox); // The third hook is still enqueued.
    client.set_frame_hooks(Some(hook(4))); // The receiver has gone.
    assert_eq!(*released.lock().unwrap(), [1, 2, 3, 4]);
    let pressure = client.queue_pressure().unwrap();
    assert_eq!(
        (pressure.queued_envelopes, pressure.queued_owned_bytes),
        (0, 0)
    );
    assert_eq!(
        (
            pressure.peak_queued_envelopes,
            pressure.peak_queued_owned_bytes
        ),
        (3, 3 * per_hook)
    );
}

#[cfg(target_vendor = "apple")]
#[test]
fn pressure_stays_at_the_painters_budget_frontier_without_an_admitted_frame() {
    use crate::painter::Painter;

    let (mut painter, mut client) = crate::ScenePainter::new(ScenePainterConfig::default());
    assert!(client.enable_queue_pressure());
    client.set_upload_budget(Some(12));
    let first = client.create_buffer(vec![0; 8]).unwrap();
    let crossing = client.create_buffer(vec![0; 8]).unwrap();
    for _ in 0..2048 {
        client.request_frame();
    }
    let tail = client.create_buffer(vec![0; 8]).unwrap();
    let initial = client.queue_pressure().unwrap();
    assert_eq!(initial.queued_envelopes, 2052);
    assert!(!painter.service());
    assert!(painter.inbox().buffer_handle(first).is_some());
    assert!(painter.inbox().buffer_handle(crossing).is_some());
    assert!(painter.inbox().buffer_handle(tail).is_none());
    let blocked = client.queue_pressure().unwrap();
    assert_eq!(blocked.queued_envelopes, 2049);
    assert_eq!(blocked.peak_queued_owned_bytes, initial.queued_owned_bytes);
    for _ in 0..10 {
        assert!(!painter.service());
        assert_eq!(client.queue_pressure(), Some(blocked));
    }
    let stats = client.stats();
    assert_eq!(
        (stats.commands_applied, stats.requested, stats.satisfied),
        (3, 2052, 0)
    );
    assert!(!client.is_idle());
    drop(painter);
    let pressure = client.queue_pressure().unwrap();
    assert_eq!(
        (pressure.queued_envelopes, pressure.queued_owned_bytes),
        (0, 0)
    );
}

#[test]
fn a_full_queue_refuses_payloads_before_changing_the_client() {
    let (mut inbox, mut client) = pair();
    assert_eq!(client.queue_limit(), DEFAULT_QUEUE_LIMIT);
    client.set_queue_limit(4096);
    let mesh = client
        .create_mesh(primitives::cube(1.0), MeshUsage::Dynamic)
        .unwrap();
    let material = client
        .create_material(MaterialSpec::lit(Color::RED))
        .unwrap();
    let node = client.create_node(mesh, material, Mat4::IDENTITY).unwrap();
    inbox.apply(usize::MAX);
    // More than the limit waits now: the payload was accepted into an empty queue.
    client.create_buffer(vec![0; 8192]).unwrap();
    let full = client.stats();
    assert!(full.queued_bytes > 4096);
    let busy = Err(ClientError::Busy {
        queued: full.queued_bytes,
        limit: 4096,
    });
    assert_eq!(client.create_buffer(vec![0; 16]).map(drop), busy);
    assert_eq!(
        client
            .create_mesh(primitives::cube(1.0), MeshUsage::Static)
            .map(drop),
        busy
    );
    assert_eq!(
        client
            .create_texture(
                ImageData::solid(Color::WHITE, 2, 2).unwrap(),
                TextureOptions::default()
            )
            .map(drop),
        busy
    );
    assert_eq!(client.create_shader("custom", CUSTOM).map(drop), busy);
    assert_eq!(client.set_node_instances(node, Some(instances(4))), busy);
    let immediates = ImmediateData::new(vec![0; 16]).unwrap();
    assert_eq!(client.set_node_immediates(node, Some(immediates)), busy);
    let stride = primitives::cube(1.0).layout.stride as usize;
    assert_eq!(client.update_mesh_vertices(mesh, 0, vec![0; stride]), busy);
    assert!(busy.as_ref().unwrap_err().to_string().contains("busy"));
    // Nothing was sent, and no resource was recorded.
    assert_eq!(client.stats().queued_bytes, full.queued_bytes);
    assert_eq!(client.stats().requested, full.requested);
    assert_eq!(client.stats().queued_commands, full.queued_commands);
    // Once the render thread applied what waits, the same call succeeds.
    inbox.apply(usize::MAX);
    let buffer = client.create_buffer(vec![0; 16]).unwrap();
    assert!(client.has_buffer(buffer));
    inbox.apply(usize::MAX);
    assert!(inbox.buffer_handle(buffer).is_some());
    assert_eq!(client.poll_error(), None);
}

#[test]
fn admits_answers_as_the_payload_calls_would() {
    let (mut inbox, mut client) = pair();
    client.set_queue_limit(1 << 20);
    // An empty queue admits a payload of any size, as the calls do.
    assert_eq!(client.admits(64 << 20), Ok(()));
    let texture = |width, height| ImageData::solid(Color::WHITE, width, height).unwrap();
    // Admitted, then accepted: 2 MiB into the empty queue.
    assert_eq!(client.admits(2 << 20), Ok(()));
    client
        .create_texture(texture(1024, 512), TextureOptions::default())
        .unwrap();
    let full = client.stats();
    let busy = Err(ClientError::Busy {
        queued: full.queued_bytes,
        limit: 1 << 20,
    });
    // Refused, with the counts the payload calls report.
    assert_eq!(client.admits(4 << 20), busy);
    assert_eq!(
        client
            .create_texture(texture(1024, 1024), TextureOptions::default())
            .map(drop),
        busy
    );
    let mesh = primitives::cube(1.0);
    assert_eq!(client.admits(16), busy);
    assert_eq!(
        client
            .create_mesh(mesh.clone(), MeshUsage::Static)
            .map(drop),
        busy
    );
    // Asking changes nothing.
    assert_eq!(client.stats().queued_bytes, full.queued_bytes);
    assert_eq!(client.stats().queued_commands, full.queued_commands);
    // Once applied, both agree again.
    inbox.apply(usize::MAX);
    assert_eq!(client.admits(4 << 20), Ok(()));
    client
        .create_texture(texture(1024, 1024), TextureOptions::default())
        .unwrap();
    assert_eq!(
        client.admits(16).is_err(),
        client.create_mesh(mesh, MeshUsage::Static).is_err()
    );
}

#[test]
fn update_admission_checks_match_the_payload_calls() {
    let (mut inbox, mut client) = pair();
    let cube = primitives::cube(1.0);
    let stride = cube.layout.stride as usize;
    let mesh_end = cube.vertex_count;
    let mesh = client
        .create_mesh(cube.clone(), MeshUsage::Dynamic)
        .unwrap();
    let fixed = client.create_mesh(cube, MeshUsage::Static).unwrap();
    let buffer = client.create_buffer(vec![0; 16]).unwrap();
    let material = client
        .create_material(MaterialSpec::lit(Color::RED))
        .unwrap();
    let node = client.create_node(mesh, material, Mat4::IDENTITY).unwrap();
    inbox.apply(usize::MAX);

    client.set_queue_limit(1024);
    client.create_buffer(vec![0; 2048]).unwrap();
    let full = client.stats();
    let busy = Err(ClientError::Busy {
        queued: full.queued_bytes,
        limit: 1024,
    });

    let unknown_buffer = BufferId::from_raw(0);
    let unknown_mesh = MeshId::from_raw(0);
    let unknown_node = NodeId::from_raw(0);
    assert_eq!(
        client.check_update_buffer(unknown_buffer, 0, 4),
        Err(ClientError::InvalidHandle("buffer"))
    );
    assert_eq!(
        client.check_update_mesh_vertices(unknown_mesh, 0, stride),
        Err(ClientError::InvalidHandle("mesh"))
    );
    assert_eq!(
        client.check_set_node_instances(unknown_node, 1),
        Err(ClientError::InvalidHandle("node"))
    );
    assert_eq!(
        client.check_set_node_immediates(unknown_node, 4),
        Err(ClientError::InvalidHandle("node"))
    );

    for (id, offset, len) in [
        (unknown_buffer, 0, 4),
        (buffer, 16, 4),
        (buffer, u64::MAX - 3, 4),
        (buffer, 0, 3),
        (buffer, 16, 0),
        (buffer, 0, 4),
    ] {
        assert_eq!(
            client.check_update_buffer(id, offset, len),
            client.update_buffer(id, offset, vec![0; len])
        );
    }
    for (id, first, len) in [
        (unknown_mesh, 0, stride),
        (fixed, 0, stride),
        (mesh, mesh_end, stride),
        (mesh, 0, stride - 4),
        (mesh, mesh_end, 0),
        (mesh, 0, stride),
    ] {
        assert_eq!(
            client.check_update_mesh_vertices(id, first, len),
            client.update_mesh_vertices(id, first, vec![0; len])
        );
    }
    for id in [unknown_node, node] {
        assert_eq!(
            client.check_set_node_instances(id, 1),
            client.set_node_instances(id, Some(instances(1)))
        );
        let data = ImmediateData::new(vec![0; 4]).unwrap();
        assert_eq!(
            client.check_set_node_immediates(id, data.len()),
            client.set_node_immediates(id, Some(data))
        );
    }
    assert_eq!(client.check_update_buffer(buffer, 0, 4), busy);
    assert_eq!(client.check_update_mesh_vertices(mesh, 0, stride), busy);
    assert_eq!(client.check_set_node_instances(node, 1), busy);
    assert_eq!(client.check_set_node_immediates(node, 4), busy);
    assert!(matches!(
        client.check_set_node_immediates(node, 3),
        Err(ClientError::InvalidArgument(_))
    ));
    assert!(matches!(
        client.check_set_node_instances(node, usize::MAX),
        Err(ClientError::InvalidArgument(_))
    ));
    assert_eq!(client.stats(), full);

    assert_eq!(client.check_update_buffer(buffer, 16, 0), Ok(()));
    assert_eq!(client.check_update_mesh_vertices(mesh, mesh_end, 0), Ok(()));
    assert_eq!(client.check_set_node_instances(node, 0), Ok(()));
    assert_eq!(client.check_set_node_immediates(node, 0), Ok(()));
    client.set_node_instances(node, None).unwrap();
    client.set_node_immediates(node, None).unwrap();
}

#[test]
fn inbox_applies_the_crossing_command_and_keeps_the_rest_in_order() {
    let (mut inbox, mut client) = pair();
    let a = client.create_buffer(vec![0; 8]).unwrap();
    let b = client.create_buffer(vec![0; 8]).unwrap();
    client.destroy_buffer(a).unwrap();

    assert_eq!(inbox.apply_within(0, 1), 0);
    assert_eq!(inbox.apply_within(10, 12), 2);
    assert!(inbox.buffer_handle(a).is_some());
    assert!(inbox.buffer_handle(b).is_some());
    assert_eq!(client.stats().queued_commands, 1);
    assert_eq!(inbox.apply_within(10, 12), 1);
    assert!(inbox.buffer_handle(a).is_none());
    assert_eq!(client.poll_error(), None);
}

#[test]
fn inbox_applies_one_oversized_command() {
    let (mut inbox, mut client) = pair();
    let a = client.create_buffer(vec![0; 32]).unwrap();
    let b = client.create_buffer(vec![0; 4]).unwrap();

    assert_eq!(inbox.apply_within(10, 8), 1);
    assert!(inbox.buffer_handle(a).is_some());
    assert!(inbox.buffer_handle(b).is_none());
    assert_eq!(client.stats().queued_commands, 1);
    assert_eq!(inbox.apply_within(10, 8), 1);
    assert!(inbox.buffer_handle(b).is_some());
}

#[test]
fn destroys_are_accepted_when_the_queue_is_full() {
    let (mut inbox, mut client) = pair();
    let mesh = client
        .create_mesh(primitives::cube(1.0), MeshUsage::Static)
        .unwrap();
    let material = client
        .create_material(MaterialSpec::lit(Color::RED))
        .unwrap();
    let node = client.create_node(mesh, material, Mat4::IDENTITY).unwrap();
    let buffer = client.create_buffer(vec![0; 64]).unwrap();
    inbox.apply(usize::MAX);
    client.set_queue_limit(1024);
    client.create_buffer(vec![0; 4096]).unwrap();
    assert!(matches!(
        client.create_buffer(vec![0; 4]),
        Err(ClientError::Busy { .. })
    ));
    // Removals, small changes, requests and hooks are never refused.
    client.set_node_transform(node, translation(1.0)).unwrap();
    client.set_node_instances(node, None).unwrap();
    client.set_frame_hooks(None);
    client.request_frame();
    client.destroy_node(node).unwrap();
    client.destroy_material(material).unwrap();
    client.destroy_mesh(mesh).unwrap();
    client.destroy_buffer(buffer).unwrap();
    inbox.apply(usize::MAX);
    assert_eq!(client.poll_error(), None);
    assert_eq!(inbox.scene().node_count(), 0);
    assert_eq!(client.stats().queued_bytes, 0);
}

#[test]
fn an_oversized_payload_is_accepted_into_an_empty_queue() {
    let (mut inbox, mut client) = pair();
    client.set_queue_limit(64);
    let buffer = client.create_buffer(vec![7; 4096]).unwrap();
    assert!(client.stats().queued_bytes > 64);
    assert!(matches!(
        client.create_buffer(vec![7; 4096]),
        Err(ClientError::Busy { queued, limit: 64 }) if queued > 64
    ));
    inbox.apply(usize::MAX);
    assert!(inbox.buffer_handle(buffer).is_some());
    client.create_buffer(vec![7; 4096]).unwrap();
    // No limit at all.
    client.set_queue_limit(u64::MAX);
    for _ in 0..4 {
        client.create_buffer(vec![7; 4096]).unwrap();
    }
}

#[test]
fn superseded_instances_are_released_when_applied() {
    let (mut inbox, mut client) = pair();
    let mesh = client
        .create_mesh(primitives::cube(1.0), MeshUsage::Static)
        .unwrap();
    let material = client
        .create_material(MaterialSpec::lit(Color::RED))
        .unwrap();
    let node = client.create_node(mesh, material, Mat4::IDENTITY).unwrap();
    inbox.apply(usize::MAX);
    for count in 1..=50 {
        client
            .set_node_instances(node, Some(instances(count * 10)))
            .unwrap();
    }
    let peak = client.stats().queued_bytes;
    assert!(peak >= 50 * std::mem::size_of::<InstanceTransform>() as u64 * 10);
    inbox.apply(usize::MAX);
    let stats = client.stats();
    assert_eq!((stats.queued_commands, stats.queued_bytes), (0, 0));
    assert_eq!(stats.peak_queued_bytes, peak);
    let handle = inbox.node_handle(node).unwrap();
    let kept = inbox.scene().node(handle).unwrap().instances.as_ref();
    assert_eq!(kept.map(Vec::len), Some(500), "only the last one is kept");
}

#[test]
fn a_dropped_inbox_counts_nothing_as_waiting() {
    let (inbox, mut client) = pair();
    client.create_buffer(vec![0; 1024]).unwrap();
    assert!(client.stats().queued_bytes > 0);
    drop(inbox);
    assert_eq!(client.stats().queued_bytes, 0, "dropped with the inbox");
    client.set_queue_limit(16);
    client.create_buffer(vec![0; 1024]).unwrap();
    client.create_buffer(vec![0; 1024]).unwrap();
    let stats = client.stats();
    assert_eq!((stats.queued_commands, stats.queued_bytes), (0, 0));
}

#[test]
fn a_command_sent_while_the_inbox_drops_is_not_left_counted() {
    // The window the inbox's own drain cannot close: a command that reaches the channel after
    // the drain and is dropped with the receiver.
    let (mut inbox, mut client) = pair();
    let (_keep, stand_in) = std::sync::mpsc::channel();
    let receiver = std::mem::replace(&mut inbox.receiver, stand_in);
    drop(inbox);
    client.create_buffer(vec![0; 1024]).unwrap();
    client.request_frame();
    assert!(client.stats().queued_bytes > 1024, "in the channel");
    drop(receiver);
    let stats = client.stats();
    assert_eq!((stats.queued_commands, stats.queued_bytes), (0, 0));
    // And the limit sees nothing waiting: no spurious `Busy`.
    client.set_queue_limit(16);
    client.create_buffer(vec![0; 1024]).unwrap();
    client.create_buffer(vec![0; 1024]).unwrap();
}

#[test]
fn sends_racing_the_inbox_drop_leave_nothing_counted() {
    for _ in 0..200 {
        let (inbox, mut client) = pair();
        assert!(client.enable_queue_pressure());
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let wait = std::sync::Arc::clone(&barrier);
        let dropper = std::thread::spawn(move || {
            wait.wait();
            drop(inbox);
        });
        barrier.wait();
        for _ in 0..64 {
            client.create_buffer(vec![0; 64]).unwrap();
        }
        dropper.join().unwrap();
        let stats = client.stats();
        assert_eq!((stats.queued_commands, stats.queued_bytes), (0, 0));
        let pressure = client.queue_pressure().unwrap();
        assert_eq!(
            (pressure.queued_envelopes, pressure.queued_owned_bytes),
            (0, 0)
        );
    }
}

#[test]
fn a_frame_request_is_taken_once_and_equal_values_change_no_revision() {
    let (mut inbox, mut client) = pair();
    let mesh = client
        .create_mesh(primitives::cube(1.0), MeshUsage::Static)
        .unwrap();
    let material = client
        .create_material(MaterialSpec::lit(Color::RED))
        .unwrap();
    let node = client.create_node(mesh, material, Mat4::IDENTITY).unwrap();
    inbox.apply(usize::MAX);
    assert!(!inbox.take_frame_request());
    client.request_frame();
    inbox.apply(usize::MAX);
    assert!(inbox.take_frame_request());
    assert!(!inbox.take_frame_request(), "taken once");
    // Every setter with the value the scene already has: no revision moves.
    let revision = inbox.scene().revision();
    let clear = inbox.scene().clear_color();
    client.set_clear_color(clear).unwrap();
    client.set_node_transform(node, Mat4::IDENTITY).unwrap();
    client.set_node_tint(node, Color::WHITE).unwrap();
    client.set_node_visible(node, true).unwrap();
    client.set_node_material(node, material).unwrap();
    client.set_node_instances(node, None).unwrap();
    client.set_node_immediates(node, None).unwrap();
    client.set_material_color(material, Color::RED).unwrap();
    inbox.apply(usize::MAX);
    assert_eq!(client.poll_error(), None);
    assert_eq!(inbox.scene().revision(), revision, "nothing changed");
    assert!(!inbox.take_frame_request());
    client.set_node_tint(node, Color::BLACK).unwrap();
    inbox.apply(usize::MAX);
    assert!(inbox.scene().revision() > revision);
}

#[test]
fn typed_materials_reject_forged_resources_and_invalid_factors_before_enqueue() {
    let (mut inbox, mut client) = pair();
    let mut pbr = PbrMaterialSpec::new(Color::WHITE);
    assert!(client.destroy_shader(ShaderId::PBR).is_err());
    assert!(
        client
            .create_material(MaterialSpec::custom(ShaderId::PBR))
            .is_err()
    );
    pbr.roughness = f32::NAN;
    assert!(client.create_pbr_material(pbr).is_err());
    pbr.roughness = 0.5;
    pbr.textures[0] = Some(TextureId::from_raw(1));
    assert!(matches!(
        client.create_pbr_material(pbr),
        Err(ClientError::InvalidHandle("texture"))
    ));
    pbr.textures[0] = None;
    assert!(
        client
            .create_mask_material(MaskMaterialSpec::new(Color::WHITE, 0.0))
            .is_err()
    );
    let mut wrong_blend = MaskMaterialSpec::new(Color::WHITE, 0.5);
    wrong_blend.render_state.blend = engine_render::BlendMode::AlphaBlend;
    assert!(client.create_mask_material(wrong_blend).is_err());
    assert_eq!(client.stats().queued_commands, 0);

    let pbr = client.create_pbr_material(pbr).unwrap();
    assert!(client.set_material_params(pbr, vec![0; 64]).is_err());
    let mask = client
        .create_mask_material(MaskMaterialSpec::new(Color::WHITE, 0.25))
        .unwrap();
    assert!(
        client
            .set_material_color(mask, Color::new(1.0, 1.0, 1.0, 2.0))
            .is_err()
    );
    assert_eq!(inbox.apply(usize::MAX), 2);
    let material = |id| {
        inbox
            .scene()
            .material(inbox.material_handle(id).unwrap())
            .unwrap()
    };
    assert_eq!(material(mask).standard_params().unwrap().alpha_cutoff, 0.25);
    assert_eq!(material(pbr).pbr_params().unwrap().roughness, 0.5);
}

#[path = "tests/static_unlit.rs"]
mod static_unlit;
