//! GPU tests of image-based lighting: a uniform environment lights Lambert and PBR surfaces as the
//! CPU references predict, the skybox shows the source in the documented directions (gradients and
//! equirectangular images, including high-dynamic-range ones), surfaces facing up and down get the
//! spherical-harmonic irradiance, mirrors reflect the zenith, blended draws cover the sky, the sky
//! can be turned off, custom shaders can read the environment, and baking happens only when the
//! environment changes.

mod common;

use common::*;
use engine_core::color::linear_to_srgb;
use engine_core::environment::{equirect_direction, split_sum_brdf};
use engine_core::image::PixelFormat;
use engine_core::{AmbientLight, Camera, DirectionalLight, ShIrradiance, SkyGradient};
use engine_render::prelude::*;
use engine_render::shader::SHADER_PRELUDE;
use engine_render::{
    Environment, EnvironmentSource, OffscreenTarget, PbrMaterial, RenderSettings, RenderStats,
    ResourceRetention,
};

/// Odd, so the centre pixel's centre is exactly on the view axis.
const SIZE: u32 = 15;
const CENTRE: u32 = SIZE / 2;

fn env_engine(settings: RenderSettings) -> Option<Engine> {
    let mut engine = engine_with(SIZE, SIZE, settings)?;
    let scene = engine.scene_mut();
    // Only the environment lights the scene.
    scene.set_directional(DirectionalLight::new(Vec3::NEG_Y, Color::WHITE, 0.0));
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.0));
    scene.set_clear_color(Color::rgb(1.0, 0.0, 1.0));
    Some(engine)
}

fn single_sample() -> RenderSettings {
    RenderSettings {
        sample_count: 1,
        ..RenderSettings::default()
    }
}

fn uniform(c: Color) -> SkyGradient {
    SkyGradient {
        zenith: c,
        horizon: c,
        ground: c,
    }
}

fn sky() -> SkyGradient {
    SkyGradient {
        zenith: Color::rgb(0.1, 0.3, 0.9),
        horizon: Color::rgb(0.8, 0.7, 0.5),
        ground: Color::rgb(0.15, 0.1, 0.05),
    }
}

fn set_env(engine: &mut Engine, environment: Environment) {
    assert!(engine.scene_mut().set_environment(Some(environment)));
}

fn add(engine: &mut Engine, mesh: MeshData, material: Material, transform: Mat4) -> NodeHandle {
    let scene = engine.scene_mut();
    let mesh = scene.add_mesh(mesh).expect("mesh");
    let material = scene.add_material(material).expect("material");
    scene.add_node(Node::new(mesh, material).with_transform(transform))
}

/// A quad facing the orthographic camera, filling the view.
fn add_quad(engine: &mut Engine, material: Material) -> NodeHandle {
    engine.scene_mut().set_camera(ortho_camera());
    add(
        engine,
        primitives::quad(Vec2::splat(4.0)),
        material,
        Mat4::IDENTITY,
    )
}

/// A perspective camera at the origin looking along `forward`.
fn looking(forward: Vec3) -> Camera {
    let up = if forward.y.abs() > 0.9 {
        Vec3::NEG_Z
    } else {
        Vec3::Y
    };
    Camera::perspective(20f32.to_radians(), 0.1, 100.0).looking_at(Vec3::ZERO, forward, up)
}

fn render_stats(engine: &mut Engine) -> (RenderStats, ImageData) {
    let target = OffscreenTarget::new(
        engine.device(),
        SIZE,
        SIZE,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .expect("target");
    let stats = engine.render_to(&target).expect("render");
    let image = target
        .read_pixels(engine.device(), engine.queue())
        .expect("pixels");
    assert!(engine.take_errors().is_empty());
    (stats, image)
}

fn centre(engine: &mut Engine) -> [u8; 4] {
    let image = render(engine);
    assert!(engine.take_errors().is_empty());
    px(&image, CENTRE, CENTRE)
}

fn to_bytes(c: Vec3) -> [u8; 3] {
    c.to_array()
        .map(|v| (linear_to_srgb(v.clamp(0.0, 1.0)) * 255.0).round() as u8)
}

fn rgb(c: Color) -> Vec3 {
    Vec3::new(c.r, c.g, c.b)
}

#[track_caller]
fn assert_close(pixel: [u8; 4], expected: Vec3, tolerance: u8) {
    let expected = to_bytes(expected);
    assert!(
        near(pixel, expected, tolerance),
        "{pixel:?}, expected ~{expected:?}"
    );
}

/// Scale and bias of the split-sum BRDF as the GPU table returns them at
/// n·v = 1 (the table's last column is at n·v = 1 - 0.5 / 64).
fn split_sum(roughness: f32) -> (f32, f32) {
    split_sum_brdf(1.0 - 0.5 / 64.0, roughness, 1024)
}

#[test]
fn environment_is_off_by_default() {
    let Some(mut engine) = env_engine(single_sample()) else {
        return;
    };
    assert!(engine.scene().environment().is_none());
    add_quad(&mut engine, Material::lit(Color::WHITE));
    let (stats, image) = render_stats(&mut engine);
    assert_eq!(stats.environment_bakes, 0);
    assert_close(px(&image, CENTRE, CENTRE), Vec3::ZERO, 0);
}

#[test]
fn a_uniform_environment_lights_lambert_surfaces_by_its_radiance() {
    let Some(mut engine) = env_engine(single_sample()) else {
        return;
    };
    let light = Color::rgb(0.5, 0.4, 0.3);
    set_env(
        &mut engine,
        Environment::new(EnvironmentSource::Gradient(uniform(light))),
    );
    let base = Color::rgb(0.9, 0.6, 0.8);
    add_quad(&mut engine, Material::lit(base));
    assert_close(centre(&mut engine), rgb(base) * rgb(light), 2);
}

#[test]
fn pbr_surfaces_match_the_split_sum_reference() {
    let light = Color::rgb(0.6, 0.5, 0.4);
    let base = Color::rgb(0.8, 0.5, 0.3);
    for (metallic, roughness) in [(0.0, 0.5), (0.0, 1.0), (1.0, 0.3), (1.0, 0.8)] {
        let Some(mut engine) = env_engine(single_sample()) else {
            return;
        };
        set_env(
            &mut engine,
            Environment::new(EnvironmentSource::Gradient(uniform(light))),
        );
        let material = PbrMaterial {
            metallic,
            roughness,
            ..PbrMaterial::new(base)
        };
        add_quad(&mut engine, material.into_material());
        let (a, b) = split_sum(roughness);
        let f0 = Vec3::splat(0.04).lerp(rgb(base), metallic);
        let diffuse = rgb(base) * (1.0 - metallic);
        let expected = rgb(light) * (diffuse + f0 * a + Vec3::splat(b));
        let pixel = centre(&mut engine);
        assert!(
            near(pixel, to_bytes(expected), 3),
            "metallic {metallic}, roughness {roughness}: {pixel:?}, expected ~{:?}",
            to_bytes(expected)
        );
    }
}

#[test]
fn the_skybox_shows_the_gradient() {
    // 4× MSAA (the default) and an intensity of 0.5.
    let Some(mut engine) = env_engine(RenderSettings::default()) else {
        return;
    };
    let sky = sky();
    set_env(
        &mut engine,
        Environment {
            intensity: 0.5,
            ..Environment::new(EnvironmentSource::Gradient(sky))
        },
    );
    // Away from the zenith and nadir, where the gradient peaks and filtering
    // rounds the peak off.
    let up = Vec3::new(1.0, 1.0, 0.0).normalize();
    let down = Vec3::new(0.0, -1.0, -1.0).normalize();
    for forward in [up, down, Vec3::X, Vec3::NEG_Z] {
        engine.scene_mut().set_camera(looking(forward));
        let expected = sky.radiance(forward) * 0.5;
        let pixel = centre(&mut engine);
        assert!(
            near(pixel, to_bytes(expected), 2),
            "{forward}: {pixel:?}, expected ~{:?}",
            to_bytes(expected)
        );
    }
}

/// An equirectangular image coloured by which of six axis directions each
/// texel's direction is nearest, with high-dynamic-range values.
fn axis_image() -> (ImageData, [(Vec3, Vec3); 6]) {
    let axes = [
        (Vec3::X, Vec3::new(4.0, 0.0, 0.0)),
        (Vec3::NEG_X, Vec3::new(0.0, 4.0, 0.0)),
        (Vec3::Y, Vec3::new(0.0, 0.0, 4.0)),
        (Vec3::NEG_Y, Vec3::new(4.0, 4.0, 0.0)),
        (Vec3::Z, Vec3::new(0.0, 4.0, 4.0)),
        (Vec3::NEG_Z, Vec3::new(4.0, 0.0, 4.0)),
    ];
    let (w, h) = (128, 64);
    let mut pixels = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let d = equirect_direction((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
            let (_, c) = axes
                .iter()
                .max_by(|a, b| a.0.dot(d).total_cmp(&b.0.dot(d)))
                .expect("axes");
            pixels.push([c.x, c.y, c.z, 1.0]);
        }
    }
    (
        ImageData::from_rgba_f32(w, h, &pixels).expect("image"),
        axes,
    )
}

#[test]
fn equirect_images_appear_in_the_documented_directions() {
    let Some(mut engine) = env_engine(single_sample()) else {
        return;
    };
    let (image, axes) = axis_image();
    assert_eq!(image.format, PixelFormat::Rgba16Float);
    let texture = engine
        .scene_mut()
        .add_texture(image, TextureOptions::default())
        .expect("texture");
    set_env(
        &mut engine,
        Environment {
            intensity: 0.25,
            ..Environment::new(EnvironmentSource::Equirect(texture))
        },
    );
    for (axis, colour) in axes {
        engine.scene_mut().set_camera(looking(axis));
        assert_close(centre(&mut engine), colour * 0.25, 2);
    }
}

#[test]
fn surfaces_facing_up_and_down_get_the_sh_irradiance() {
    let sky = sky();
    let sh = ShIrradiance::from_fn(128, 64, |d| sky.radiance(d));
    let base = Color::rgb(0.9, 0.9, 0.9);
    for up in [true, false] {
        let Some(mut engine) = env_engine(single_sample()) else {
            return;
        };
        set_env(
            &mut engine,
            Environment::new(EnvironmentSource::Gradient(sky)),
        );
        let (normal, eye) = if up {
            (Vec3::Y, Vec3::new(0.0, 5.0, 0.0))
        } else {
            (Vec3::NEG_Y, Vec3::new(0.0, -5.0, 0.0))
        };
        engine
            .scene_mut()
            .set_camera(Camera::orthographic(2.0, 0.1, 100.0).looking_at(
                eye,
                Vec3::ZERO,
                Vec3::NEG_Z,
            ));
        // The plane faces +Y; turned over for the camera below.
        let flip = if up {
            Mat4::IDENTITY
        } else {
            Mat4::from_rotation_x(std::f32::consts::PI)
        };
        add(
            &mut engine,
            primitives::plane(Vec2::splat(4.0), 1),
            Material::lit(base),
            flip,
        );
        let expected = rgb(base) * sh.irradiance(normal);
        assert_close(centre(&mut engine), expected, 2);
    }
}

#[test]
fn mirrors_reflect_the_sky() {
    let Some(mut engine) = env_engine(single_sample()) else {
        return;
    };
    let sky = sky();
    set_env(
        &mut engine,
        Environment::new(EnvironmentSource::Gradient(sky)),
    );
    let mirror = PbrMaterial {
        metallic: 1.0,
        roughness: 0.0,
        ..PbrMaterial::new(Color::WHITE)
    };
    // Tilted up by 22.5°, so the camera's view reflects 45° above the
    // horizon.
    let tilt = std::f32::consts::FRAC_PI_8;
    let node = add_quad(&mut engine, mirror.into_material());
    engine
        .scene_mut()
        .set_node_transform(node, Mat4::from_rotation_x(-tilt))
        .expect("transform");
    let reflected = Vec3::new(0.0, 1.0, 1.0).normalize();
    // Roughness is clamped to 0.045 by the shader.
    let (a, b) = split_sum_brdf(tilt.cos(), 0.045, 1024);
    assert_close(centre(&mut engine), sky.radiance(reflected) * (a + b), 3);
}

#[test]
fn without_skybox_the_clear_colour_stays_but_surfaces_are_lit() {
    let Some(mut engine) = env_engine(single_sample()) else {
        return;
    };
    let light = Color::rgb(0.5, 0.5, 0.5);
    set_env(
        &mut engine,
        Environment {
            skybox: false,
            ..Environment::new(EnvironmentSource::Gradient(uniform(light)))
        },
    );
    // A small quad: the corners show the background.
    engine.scene_mut().set_camera(ortho_camera());
    add(
        &mut engine,
        primitives::quad(Vec2::splat(1.0)),
        Material::lit(Color::WHITE),
        Mat4::IDENTITY,
    );
    let image = render(&mut engine);
    assert_close(px(&image, 0, 0), Vec3::new(1.0, 0.0, 1.0), 0);
    assert_close(px(&image, CENTRE, CENTRE), rgb(light), 2);
}

#[test]
fn the_sky_is_behind_everything() {
    // Without a depth buffer as well as with one.
    for depth_format in [Some(wgpu::TextureFormat::Depth32Float), None] {
        let Some(mut engine) = env_engine(RenderSettings {
            depth_format,
            ..single_sample()
        }) else {
            return;
        };
        let light = Color::rgb(0.2, 0.4, 0.6);
        set_env(
            &mut engine,
            Environment::new(EnvironmentSource::Gradient(uniform(light))),
        );
        engine.scene_mut().set_camera(ortho_camera());
        // Opaque on the left, alpha blended on the right.
        add(
            &mut engine,
            primitives::quad(Vec2::new(1.0, 2.0)),
            Material::unlit(Color::rgb(1.0, 0.0, 0.0)),
            Mat4::from_translation(Vec3::new(-0.5, 0.0, 0.0)),
        );
        add(
            &mut engine,
            primitives::quad(Vec2::new(1.0, 2.0)),
            Material::unlit(Color::new(0.0, 1.0, 0.0, 0.5)),
            Mat4::from_translation(Vec3::new(0.5, 0.0, 0.0)),
        );
        let image = render(&mut engine);
        assert!(engine.take_errors().is_empty());
        let row = CENTRE;
        assert_close(px(&image, SIZE / 4, row), Vec3::new(1.0, 0.0, 0.0), 0);
        let blended = rgb(light) * 0.5 + Vec3::new(0.0, 0.5, 0.0);
        assert_close(px(&image, SIZE * 3 / 4, row), blended, 2);
    }
}

/// A custom material that outputs the prelude's environment lookups:
/// irradiance facing up on the left half, radiance along -Z on the right.
const ENVIRONMENT_PROBE_WGSL: &str = "
struct VertexOutput {
    @builtin(position) clip: vec4<f32>,
};
@vertex
fn vs_main(@location(0) position: vec3<f32>, instance: InstanceInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip = frame.view_proj * instance_model(instance) * vec4<f32>(position, 1.0);
    return out;
}
@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    var c = environment_irradiance(vec3<f32>(0.0, 1.0, 0.0));
    if in.clip.x > frame.viewport.x * 0.5 {
        c = environment_radiance(vec3<f32>(0.0, 0.0, -1.0), 0.0);
    }
    return encode_output(vec4<f32>(c, 1.0));
}
";

#[test]
fn custom_shaders_can_read_the_environment() {
    let Some(mut engine) = env_engine(single_sample()) else {
        return;
    };
    let shader = engine
        .scene_mut()
        .add_shader(
            "environment-probe",
            &format!("{SHADER_PRELUDE}\n{ENVIRONMENT_PROBE_WGSL}"),
        )
        .expect("shader");
    add_quad(&mut engine, Material::custom(shader));
    // Without an environment, both are 0.
    let image = render(&mut engine);
    assert_close(px(&image, 2, CENTRE), Vec3::ZERO, 0);
    assert_close(px(&image, SIZE - 3, CENTRE), Vec3::ZERO, 0);
    let sky = sky();
    set_env(
        &mut engine,
        Environment::new(EnvironmentSource::Gradient(sky)),
    );
    let image = render(&mut engine);
    assert!(engine.take_errors().is_empty());
    let sh = ShIrradiance::from_fn(128, 64, |d| sky.radiance(d));
    assert_close(px(&image, 2, CENTRE), sh.irradiance(Vec3::Y), 2);
    assert_close(px(&image, SIZE - 3, CENTRE), sky.radiance(Vec3::NEG_Z), 2);
}

#[test]
fn baking_happens_only_when_the_environment_changes() {
    let Some(mut engine) = env_engine(single_sample()) else {
        return;
    };
    add_quad(&mut engine, Material::lit(Color::WHITE));
    let (image, _) = axis_image();
    let texture = engine
        .scene_mut()
        .add_texture(image, TextureOptions::default())
        .expect("texture");
    set_env(
        &mut engine,
        Environment::new(EnvironmentSource::Equirect(texture)),
    );
    let bakes = |engine: &mut Engine| render_stats(engine).0.environment_bakes;
    assert_eq!(bakes(&mut engine), 1);
    assert_eq!(bakes(&mut engine), 0);
    // Intensity and skybox are applied without baking.
    let mut environment = *engine.scene().environment().expect("environment");
    environment.intensity = 2.0;
    environment.skybox = false;
    set_env(&mut engine, environment);
    assert_eq!(bakes(&mut engine), 0);
    // New pixels, a new size or a new source bake again.
    let (image, _) = axis_image();
    engine
        .scene_mut()
        .update_texture(texture, image)
        .expect("update");
    assert_eq!(bakes(&mut engine), 1);
    environment.cube_size = 64;
    set_env(&mut engine, environment);
    assert_eq!(bakes(&mut engine), 1);
    environment.source = EnvironmentSource::Gradient(sky());
    set_env(&mut engine, environment);
    assert_eq!(bakes(&mut engine), 1);
    assert_eq!(bakes(&mut engine), 0);
}

#[test]
fn the_environment_survives_device_recovery() {
    let Some(mut engine) = env_engine(single_sample()) else {
        return;
    };
    set_env(
        &mut engine,
        Environment::new(EnvironmentSource::Gradient(sky())),
    );
    engine.scene_mut().set_camera(looking(Vec3::X));
    add(
        &mut engine,
        primitives::uv_sphere(0.5, 16, 8),
        PbrMaterial {
            metallic: 1.0,
            roughness: 0.3,
            ..PbrMaterial::new(Color::WHITE)
        }
        .into_material(),
        Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0)),
    );
    let (stats, before) = render_stats(&mut engine);
    assert_eq!(stats.environment_bakes, 1);
    engine.recover_device().expect("recover");
    let (stats, after) = render_stats(&mut engine);
    assert_eq!(stats.environment_bakes, 1);
    assert_eq!(before.pixels, after.pixels);
}

#[test]
fn removing_the_source_texture_removes_the_light() {
    let Some(mut engine) = env_engine(single_sample()) else {
        return;
    };
    add_quad(&mut engine, Material::lit(Color::WHITE));
    let (image, _) = axis_image();
    let texture = engine
        .scene_mut()
        .add_texture(image, TextureOptions::default())
        .expect("texture");
    set_env(
        &mut engine,
        Environment::new(EnvironmentSource::Equirect(texture)),
    );
    assert!(brightness(centre(&mut engine)) > 0.1);
    engine.scene_mut().remove_texture(texture).expect("remove");
    let (stats, image) = render_stats(&mut engine);
    assert_eq!(stats.environment_bakes, 0);
    assert_close(px(&image, CENTRE, CENTRE), Vec3::ZERO, 0);
    // A stale handle is refused.
    let mut environment = *engine.scene().environment().expect("still set");
    environment.intensity = 3.0;
    assert!(!engine.scene_mut().set_environment(Some(environment)));
}

#[test]
fn rough_metals_blur_the_reflection() {
    // A metal facing +Z sees the +Z colour (no red); a rough one also
    // gathers the red of +X and -Y.
    let mut reds = Vec::new();
    for roughness in [0.0, 0.5, 1.0] {
        let Some(mut engine) = env_engine(single_sample()) else {
            return;
        };
        let (image, _) = axis_image();
        let texture = engine
            .scene_mut()
            .add_texture(image, TextureOptions::default())
            .expect("texture");
        set_env(
            &mut engine,
            Environment {
                intensity: 0.1,
                ..Environment::new(EnvironmentSource::Equirect(texture))
            },
        );
        let metal = PbrMaterial {
            metallic: 1.0,
            roughness,
            ..PbrMaterial::new(Color::WHITE)
        };
        add_quad(&mut engine, metal.into_material());
        reds.push(centre(&mut engine)[0]);
    }
    assert!(reds[0] <= 2, "{reds:?}");
    assert!(reds[1] > reds[0] + 10, "{reds:?}");
    assert!(reds[2] > reds[1], "{reds:?}");
}

#[test]
fn renderer_encode_bakes_into_its_single_buffer_and_rebakes_after_a_drop() {
    let Some(context) = context() else { return };
    let (device, queue) = (context.device(), context.queue());
    let target = OffscreenTarget::new(device, SIZE, SIZE, wgpu::TextureFormat::Rgba8UnormSrgb)
        .expect("target");
    let mut scene = Scene::new();
    scene.set_camera(looking(Vec3::X));
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.0));
    assert!(scene.set_environment(Some(Environment::new(EnvironmentSource::Gradient(sky())))));
    let mut renderer = Renderer::new(device, single_sample());
    let mut uploads = UploadQueue::new();
    let mut encode = |renderer: &mut Renderer, uploads: &mut UploadQueue| {
        renderer
            .encode(
                device,
                &mut scene,
                &target.frame_target(),
                &mut engine_render::NoHooks,
                uploads,
            )
            .expect("encode")
    };

    // The first frame is encoded with its bake, then dropped: its uploads
    // are kept for the next frame, its commands are not submitted.
    let dropped = encode(&mut renderer, &mut uploads);
    assert_eq!(dropped.stats.environment_bakes, 1);
    drop(dropped);
    let mut deferred = UploadQueue::new();
    uploads.defer_into(&mut deferred);
    renderer.frame_dropped();

    let frame = encode(&mut renderer, &mut uploads);
    assert_eq!(frame.stats.environment_bakes, 1, "baked again");
    deferred.flush(queue);
    uploads.flush(queue);
    queue.submit([frame.commands]);
    let image = target.read_pixels(device, queue).expect("readback");
    assert!(renderer.take_errors().is_empty());
    assert_close(px(&image, CENTRE, CENTRE), sky().radiance(Vec3::X), 2);

    // Later frames do not bake.
    let frame = encode(&mut renderer, &mut uploads);
    assert_eq!(frame.stats.environment_bakes, 0);
}

/// A scene whose only content is an equirectangular environment of one colour.
fn uniform_equirect_scene(colour: Vec3) -> Scene {
    let mut scene = Scene::new();
    scene.set_directional(DirectionalLight::new(Vec3::NEG_Y, Color::WHITE, 0.0));
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.0));
    scene.set_clear_color(Color::rgb(1.0, 0.0, 1.0));
    scene.set_camera(looking(Vec3::X));
    let texels = vec![[colour.x, colour.y, colour.z, 1.0]; 32 * 16];
    let image = ImageData::from_rgba_f32(32, 16, &texels).expect("image");
    let texture = scene
        .add_texture(image, TextureOptions::default())
        .expect("texture");
    assert!(scene.set_environment(Some(Environment::new(EnvironmentSource::Equirect(texture)))));
    scene
}

#[test]
fn another_scene_with_an_equal_texture_key_is_baked_again() {
    let Some(mut engine) = env_engine(single_sample()) else {
        return;
    };
    let red = Vec3::new(0.6, 0.0, 0.0);
    let green = Vec3::new(0.0, 0.6, 0.0);
    *engine.scene_mut() = uniform_equirect_scene(red);
    assert_close(centre(&mut engine), red, 2);
    // Built the same way: the same texture slot, generation and revision.
    *engine.scene_mut() = uniform_equirect_scene(green);
    assert_close(centre(&mut engine), green, 2);
}

/// An image of one colour, for an equirectangular environment.
fn uniform_image(colour: Vec3) -> ImageData {
    let texels = vec![[colour.x, colour.y, colour.z, 1.0]; 32 * 16];
    ImageData::from_rgba_f32(32, 16, &texels).expect("image")
}

/// With textures released after upload, an equirectangular environment
/// keeps its texture's CPU image (its irradiance is computed from it) and
/// bakes, while other textures are released.
#[test]
fn an_equirect_environment_bakes_when_textures_are_released() {
    let Some(mut engine) = env_engine(single_sample()) else {
        return;
    };
    let colour = Vec3::new(0.0, 0.0, 0.6);
    let scene = engine.scene_mut();
    scene.set_retention(ResourceRetention::ReleaseAfterUpload);
    scene.set_camera(looking(Vec3::X));
    let other = scene
        .add_texture(uniform_image(Vec3::ONE), TextureOptions::default())
        .expect("texture");
    let texture = scene
        .add_texture(uniform_image(colour), TextureOptions::default())
        .expect("texture");
    set_env(
        &mut engine,
        Environment::new(EnvironmentSource::Equirect(texture)),
    );
    let (stats, image) = render_stats(&mut engine);
    assert_eq!(stats.environment_bakes, 1);
    assert_close(px(&image, CENTRE, CENTRE), colour, 2);
    assert!(engine.scene().texture(texture).is_some());
    assert!(engine.scene().texture(other).is_none());
    // A new cube size bakes again from the kept image.
    let mut environment = *engine.scene().environment().expect("environment");
    environment.cube_size = 32;
    set_env(&mut engine, environment);
    assert_eq!(render_stats(&mut engine).0.environment_bakes, 1);
}

/// A texture released before it becomes the environment cannot be baked:
/// one error says so, the scene is drawn without the environment, and
/// replacing the texture's image bakes it.
#[test]
fn an_environment_from_a_released_texture_is_reported_once() {
    let Some(mut engine) = env_engine(single_sample()) else {
        return;
    };
    let colour = Vec3::new(0.0, 0.6, 0.0);
    let scene = engine.scene_mut();
    scene.set_retention(ResourceRetention::ReleaseAfterUpload);
    scene.set_camera(looking(Vec3::X));
    let texture = scene
        .add_texture(uniform_image(colour), TextureOptions::default())
        .expect("texture");
    // Uploaded and released.
    render_stats(&mut engine);
    assert!(engine.scene().texture(texture).is_none());
    set_env(
        &mut engine,
        Environment::new(EnvironmentSource::Equirect(texture)),
    );
    let frame = |engine: &mut Engine| {
        let target = OffscreenTarget::new(
            engine.device(),
            SIZE,
            SIZE,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        )
        .expect("target");
        let stats = engine.render_to(&target).expect("render");
        (stats, engine.take_errors())
    };
    let (stats, errors) = frame(&mut engine);
    assert_eq!(stats.environment_bakes, 0);
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(
        matches!(&errors[0], RenderError::ResourceUnavailable(message) if message.contains("environment")),
        "{errors:?}"
    );
    let (stats, errors) = frame(&mut engine);
    assert_eq!(stats.environment_bakes, 0);
    assert!(errors.is_empty(), "reported once: {errors:?}");
    engine
        .scene_mut()
        .update_texture(texture, uniform_image(colour))
        .expect("update");
    let (stats, errors) = frame(&mut engine);
    assert_eq!(stats.environment_bakes, 1);
    assert!(errors.is_empty(), "{errors:?}");
    assert_close(centre(&mut engine), colour, 2);
}
