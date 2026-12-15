//! GPU tests of the built-in PBR shader: shading matches a CPU reference of the same model for
//! dielectrics and metals, the metallic-roughness texture scales the factors, normal maps tilt the
//! normal with and without mesh tangents, occlusion darkens only ambient light, and emission adds
//! to the result.

mod common;

use common::*;
use engine_core::color::linear_to_srgb;
use engine_core::image::PixelFormat;
use engine_core::{AmbientLight, DirectionalLight};
use engine_render::prelude::*;
use engine_render::{PbrMaterial, RenderSettings};

/// Odd, so the centre pixel's centre is exactly on the view axis.
const SIZE: u32 = 15;
const PI: f32 = std::f32::consts::PI;

fn pbr_engine() -> Option<Engine> {
    engine_with(
        SIZE,
        SIZE,
        RenderSettings {
            sample_count: 1,
            ..RenderSettings::default()
        },
    )
}

struct Light {
    /// Unit vector towards the light.
    to_light: Vec3,
    /// Colour × intensity.
    direct: Vec3,
    ambient: Vec3,
}

fn light(engine: &mut Engine, light: &Light) {
    let scene = engine.scene_mut();
    let intensity = light.direct.max_element();
    let color = if intensity > 0.0 {
        light.direct / intensity
    } else {
        Vec3::ONE
    };
    scene.set_directional(DirectionalLight::new(
        -light.to_light,
        Color::rgb(color.x, color.y, color.z),
        intensity,
    ));
    let ambient = light.ambient.max_element();
    let color = if ambient > 0.0 {
        light.ambient / ambient
    } else {
        Vec3::ONE
    };
    scene.set_ambient(AmbientLight::new(
        Color::rgb(color.x, color.y, color.z),
        ambient,
    ));
}

/// A quad facing the orthographic camera, filling the view.
fn quad_mesh(tangents: bool) -> MeshData {
    let quad = primitives::quad(Vec2::splat(4.0));
    if !tangents {
        return quad;
    }
    let mut mesh = quad.with_tangent_attribute().expect("tangent attribute");
    mesh.compute_tangents().expect("tangents");
    mesh
}

fn centre_pixel(engine: &mut Engine, mesh: MeshData, material: Material) -> [u8; 4] {
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    let mesh = scene.add_mesh(mesh).expect("mesh");
    let material = scene.add_material(material).expect("material");
    let node = scene.add_node(Node::new(mesh, material));
    let image = render(engine);
    let errors = engine.take_errors();
    assert!(errors.is_empty(), "{errors:?}");
    let scene = engine.scene_mut();
    scene.remove_node(node).expect("remove node");
    px(&image, SIZE / 2, SIZE / 2)
}

fn data_texture(engine: &mut Engine, rgba: [u8; 4]) -> TextureHandle {
    let image = ImageData::new(1, 1, PixelFormat::Rgba8Unorm, rgba.to_vec()).expect("image");
    engine
        .scene_mut()
        .add_texture(image, TextureOptions::NEAREST)
        .expect("texture")
}

/// The shader's model, on the CPU: Lambert diffuse plus GGX specular for the direct light, the
/// split-sum fit for ambient light, then emission.
#[allow(clippy::too_many_arguments)]
fn reference(
    base: Vec3,
    metallic: f32,
    roughness: f32,
    n: Vec3,
    light: &Light,
    occlusion: f32,
    emissive: Vec3,
) -> Vec3 {
    let v = Vec3::Z;
    let l = light.to_light;
    let h = (v + l).normalize();
    let roughness = roughness.clamp(0.045, 1.0);
    let n_dot_v = n.dot(v).max(1e-4);
    let n_dot_l = n.dot(l).max(0.0);
    let n_dot_h = n.dot(h).max(0.0);
    let v_dot_h = v.dot(h).max(0.0);
    let a = roughness * roughness;
    let a2 = a * a;
    let f0 = Vec3::splat(0.04).lerp(base, metallic);
    let diffuse_color = base * (1.0 - metallic);
    let f = f0 + (Vec3::ONE - f0) * (1.0 - v_dot_h).powi(5);
    let d = {
        let x = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
        a2 / (PI * x * x)
    };
    let vis = {
        let gv = n_dot_l * (n_dot_v * n_dot_v * (1.0 - a2) + a2).sqrt();
        let gl = n_dot_v * (n_dot_l * n_dot_l * (1.0 - a2) + a2).sqrt();
        0.5 / (gv + gl).max(1e-5)
    };
    let direct = (diffuse_color * (Vec3::ONE - f) + PI * f * (d * vis)) * light.direct * n_dot_l;
    let env = {
        let c0 = [-1.0, -0.0275, -0.572, 0.022];
        let c1 = [1.0, 0.0425, 1.04, -0.04];
        let r: Vec<f32> = (0..4).map(|i| roughness * c0[i] + c1[i]).collect();
        let a004 = (r[0] * r[0]).min((-9.28 * n_dot_v).exp2()) * r[0] + r[1];
        let (x, y) = (-1.04 * a004 + r[2], 1.04 * a004 + r[3]);
        f0 * x + Vec3::splat(y)
    };
    let ambient = light.ambient * occlusion * (diffuse_color + env);
    direct + ambient + emissive
}

fn to_bytes(c: Vec3) -> [u8; 3] {
    c.to_array()
        .map(|v| (linear_to_srgb(v.clamp(0.0, 1.0)) * 255.0).round() as u8)
}

#[track_caller]
fn assert_close(pixel: [u8; 4], expected: Vec3, tolerance: u8) {
    let expected = to_bytes(expected);
    assert!(
        near(pixel, expected, tolerance),
        "{pixel:?}, expected ~{expected:?}"
    );
}

fn tilted_light() -> Light {
    Light {
        to_light: Vec3::new(0.6, 0.0, 0.8),
        direct: Vec3::splat(0.9),
        ambient: Vec3::splat(0.1),
    }
}

#[test]
fn shading_matches_a_cpu_reference() {
    let light = tilted_light();
    let cases = [
        (Vec3::new(0.8, 0.1, 0.1), 0.0, 1.0),
        (Vec3::new(0.8, 0.1, 0.1), 0.0, 0.3),
        (Vec3::new(1.0, 0.77, 0.34), 1.0, 0.3),
        (Vec3::new(0.9, 0.9, 0.9), 1.0, 0.6),
        (Vec3::new(0.5, 0.5, 0.5), 0.5, 0.05),
    ];
    for (base, metallic, roughness) in cases {
        let Some(mut engine) = pbr_engine() else {
            return;
        };
        self::light(&mut engine, &light);
        let material = PbrMaterial {
            metallic,
            roughness,
            ..PbrMaterial::new(Color::rgb(base.x, base.y, base.z))
        };
        let pixel = centre_pixel(&mut engine, quad_mesh(false), material.into_material());
        let expected = reference(base, metallic, roughness, Vec3::Z, &light, 1.0, Vec3::ZERO);
        assert_close(pixel, expected, 2);
    }
}

#[test]
fn rough_dielectrics_look_like_lambert() {
    let light = Light {
        to_light: Vec3::Z,
        direct: Vec3::splat(0.8),
        ambient: Vec3::ZERO,
    };
    let Some(mut engine) = pbr_engine() else {
        return;
    };
    self::light(&mut engine, &light);
    let color = Color::rgb(0.6, 0.4, 0.2);
    let pbr = centre_pixel(
        &mut engine,
        quad_mesh(false),
        PbrMaterial {
            roughness: 1.0,
            ..PbrMaterial::new(color)
        }
        .into_material(),
    );
    let lambert = centre_pixel(&mut engine, quad_mesh(false), Material::lit(color));
    assert!(
        near(pbr, [lambert[0], lambert[1], lambert[2]], 6),
        "{pbr:?} vs {lambert:?}"
    );
}

#[test]
fn the_metallic_roughness_texture_scales_the_factors() {
    let light = tilted_light();
    let base = Color::rgb(0.9, 0.6, 0.3);
    let Some(mut engine) = pbr_engine() else {
        return;
    };
    self::light(&mut engine, &light);
    // Green = roughness 0.4 (102/255), blue = metalness 1.
    let texture = data_texture(&mut engine, [0, 102, 255, 255]);
    let textured = centre_pixel(
        &mut engine,
        quad_mesh(false),
        PbrMaterial {
            metallic: 1.0,
            roughness: 1.0,
            metallic_roughness_texture: Some(texture),
            ..PbrMaterial::new(base)
        }
        .into_material(),
    );
    let factors = centre_pixel(
        &mut engine,
        quad_mesh(false),
        PbrMaterial {
            metallic: 1.0,
            roughness: 0.4,
            ..PbrMaterial::new(base)
        }
        .into_material(),
    );
    assert!(
        near(textured, [factors[0], factors[1], factors[2]], 1),
        "{textured:?} vs {factors:?}"
    );
}

#[test]
fn normal_maps_tilt_the_normal_with_and_without_tangents() {
    // A light off both of the quad's axes, so the normal's x and y (and the
    // signs of the tangent and bitangent) all show.
    let light = Light {
        to_light: Vec3::new(0.48, 0.6, 0.64),
        direct: Vec3::splat(0.9),
        ambient: Vec3::ZERO,
    };
    // Tangent-space normal tilted towards +tangent and -bitangent.
    let encoded = [204u8, 77, 204, 255];
    let decoded =
        Vec3::new(encoded[0] as f32, encoded[1] as f32, encoded[2] as f32) / 255.0 * 2.0 - 1.0;
    // On the quad the tangent (increasing u) is +X and the bitangent
    // (increasing v, which runs down the texture) is -Y.
    let n = Vec3::new(decoded.x, -decoded.y, decoded.z).normalize();
    let base = Vec3::splat(0.8);
    let expected = reference(base, 0.0, 1.0, n, &light, 1.0, Vec3::ZERO);
    let flat = reference(base, 0.0, 1.0, Vec3::Z, &light, 1.0, Vec3::ZERO);
    assert_ne!(to_bytes(expected), to_bytes(flat), "the tilt must show");
    for tangents in [true, false] {
        let Some(mut engine) = pbr_engine() else {
            return;
        };
        self::light(&mut engine, &light);
        let normal = data_texture(&mut engine, encoded);
        let material = PbrMaterial {
            roughness: 1.0,
            normal_texture: Some(normal),
            ..PbrMaterial::new(Color::rgb(base.x, base.y, base.z))
        };
        let pixel = centre_pixel(&mut engine, quad_mesh(tangents), material.into_material());
        assert_close(pixel, expected, 2);
        // The same material without the normal texture is flat.
        let plain = PbrMaterial {
            normal_texture: None,
            ..material
        };
        let pixel = centre_pixel(&mut engine, quad_mesh(tangents), plain.into_material());
        assert_close(pixel, flat, 2);
    }
}

#[test]
fn occlusion_darkens_only_ambient_light() {
    let light = tilted_light();
    let base = Vec3::new(0.7, 0.7, 0.7);
    let Some(mut engine) = pbr_engine() else {
        return;
    };
    self::light(&mut engine, &light);
    let occlusion = data_texture(&mut engine, [64, 0, 0, 255]);
    let material = PbrMaterial {
        roughness: 0.8,
        occlusion_strength: 0.75,
        occlusion_texture: Some(occlusion),
        ..PbrMaterial::new(Color::rgb(base.x, base.y, base.z))
    };
    let pixel = centre_pixel(&mut engine, quad_mesh(false), material.into_material());
    let ao = 1.0 + (64.0 / 255.0 - 1.0) * 0.75;
    assert_close(
        pixel,
        reference(base, 0.0, 0.8, Vec3::Z, &light, ao, Vec3::ZERO),
        2,
    );
}

#[test]
fn emission_adds_light() {
    let dark = Light {
        to_light: Vec3::Z,
        direct: Vec3::ZERO,
        ambient: Vec3::ZERO,
    };
    let Some(mut engine) = pbr_engine() else {
        return;
    };
    self::light(&mut engine, &dark);
    let emissive = Vec3::new(0.25, 0.5, 0.0);
    let material = PbrMaterial {
        emissive: Color::rgb(emissive.x, emissive.y, emissive.z),
        ..PbrMaterial::new(Color::BLACK)
    };
    let pixel = centre_pixel(&mut engine, quad_mesh(false), material.into_material());
    assert_close(pixel, emissive, 1);
}

#[test]
fn pbr_nodes_are_frustum_culled() {
    let Some(mut engine) = pbr_engine() else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    let mesh = scene.add_mesh(quad_mesh(false)).expect("mesh");
    let material = scene
        .add_material(Material::pbr(Color::WHITE))
        .expect("material");
    scene.add_node(Node::new(mesh, material));
    scene.add_node(
        Node::new(mesh, material).with_transform(Mat4::from_translation(Vec3::new(50.0, 0.0, 0.0))),
    );
    let target = OffscreenTarget::new(
        engine.device(),
        SIZE,
        SIZE,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .expect("target");
    let stats = engine.render_to(&target).expect("render");
    assert_eq!((stats.nodes_drawn, stats.nodes_culled), (1, 1));
}
