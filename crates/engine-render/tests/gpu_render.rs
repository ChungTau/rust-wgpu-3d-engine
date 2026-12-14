//! GPU tests of the built-in rendering paths, with semantic pixel checks.

mod common;

use common::*;
use engine_core::color::linear_to_srgb;
use engine_render::prelude::*;
use engine_render::{OffscreenTarget, RenderSettings};

fn srgb_byte(linear: f32) -> u8 {
    (linear_to_srgb(linear.clamp(0.0, 1.0)) * 255.0).round() as u8
}

fn add(scene: &mut Scene, mesh: MeshData, material: Material, transform: Mat4) -> NodeHandle {
    let mesh = scene.add_mesh(mesh).expect("mesh");
    let material = scene.add_material(material).expect("material");
    scene.add_node(Node::new(mesh, material).with_transform(transform))
}

#[test]
fn unlit_primitives_cover_the_expected_pixels() {
    let Some(mut engine) = engine(64, 64) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    add(
        scene,
        primitives::quad(Vec2::splat(1.0)),
        Material::unlit(Color::RED),
        Mat4::IDENTITY,
    );
    let image = render(&mut engine);
    save_png("unlit_quad", &image);
    // The 1×1 quad covers the middle half of a 2-unit-tall view.
    assert_px(&image, 32, 32, [255, 0, 0], 1);
    assert_px(&image, 18, 18, [255, 0, 0], 1);
    assert_px(&image, 45, 45, [255, 0, 0], 1);
    assert_px(&image, 4, 4, [0, 0, 0], 1);
    assert_px(&image, 60, 32, [0, 0, 0], 1);
    let red = count(&image, |p| near(p, [255, 0, 0], 8));
    assert!(
        (900..=1100).contains(&red),
        "quad area {red} px, expected ~1024"
    );

    // Vertex colours interpolate across the triangle (red, green, blue
    // corners).
    let Some(mut engine) = common::engine(64, 64) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    add(
        scene,
        primitives::triangle(),
        Material::unlit(Color::WHITE),
        Mat4::IDENTITY,
    );
    let image = render(&mut engine);
    save_png("unlit_triangle", &image);
    let near_red = px(&image, 19, 46);
    let near_blue = px(&image, 32, 19);
    assert!(
        near_red[0] > near_red[1] && near_red[0] > near_red[2],
        "{near_red:?}"
    );
    assert!(
        near_blue[2] > near_blue[0] && near_blue[2] > near_blue[1],
        "{near_blue:?}"
    );

    // A sphere projects to a disk.
    let Some(mut engine) = common::engine(64, 64) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    add(
        scene,
        primitives::uv_sphere(0.5, 48, 24),
        Material::unlit(Color::GREEN),
        Mat4::IDENTITY,
    );
    let image = render(&mut engine);
    let green = count(&image, |p| p[1] > 128);
    let disk = std::f32::consts::PI * 16.0 * 16.0;
    assert!(
        (green as f32 - disk).abs() < disk * 0.08,
        "disk area {green}, expected ~{disk}"
    );
}

#[test]
fn lit_cube_faces_follow_the_light() {
    let Some(mut engine) = engine(128, 128) else {
        return;
    };
    let camera = Camera::default().looking_at(Vec3::new(2.5, 2.0, 3.0), Vec3::ZERO, Vec3::Y);
    let base = 0.8;
    let scene = engine.scene_mut();
    scene.set_camera(camera);
    add(
        scene,
        primitives::cube(1.0),
        Material::lit(Color::rgb(base, base, base)),
        Mat4::IDENTITY,
    );
    let light = *scene.directional();
    let ambient = scene.ambient().scaled_color().x;
    let image = render(&mut engine);
    save_png("lit_cube", &image);

    let to_light = light.direction_to_light();
    for (normal, name) in [(Vec3::Y, "top"), (Vec3::Z, "front"), (Vec3::X, "right")] {
        let (x, y) = project(&camera, normal * 0.5, 128, 128);
        let expected = srgb_byte(base * (ambient + normal.dot(to_light).max(0.0)));
        let p = px(&image, x, y);
        assert!(
            near(p, [expected; 3], 3),
            "{name} face at ({x}, {y}) = {p:?}, expected {expected}"
        );
    }
    let top = px(
        &image,
        project(&camera, Vec3::Y * 0.5, 128, 128).0,
        project(&camera, Vec3::Y * 0.5, 128, 128).1,
    );
    let (fx, fy) = project(&camera, Vec3::Z * 0.5, 128, 128);
    let (rx, ry) = project(&camera, Vec3::X * 0.5, 128, 128);
    assert!(brightness(top) > brightness(px(&image, fx, fy)));
    assert!(brightness(px(&image, fx, fy)) > brightness(px(&image, rx, ry)));
}

#[test]
fn lit_sphere_is_brightest_towards_the_light() {
    let Some(mut engine) = engine(128, 128) else {
        return;
    };
    let camera = front_camera();
    let scene = engine.scene_mut();
    scene.set_camera(camera);
    add(
        scene,
        primitives::uv_sphere(0.8, 64, 32),
        Material::lit(Color::rgb(0.9, 0.5, 0.2)),
        Mat4::IDENTITY,
    );
    let to_light = scene.directional().direction_to_light();
    let image = render(&mut engine);
    save_png("lit_sphere", &image);
    // The surface point facing the light vs. the visible point facing away
    // from it (mirrored in X and Y).
    let lit_point = to_light.normalize() * 0.8;
    let dark_point = Vec3::new(-to_light.x, -to_light.y, to_light.z).normalize() * 0.8;
    let (lx, ly) = project(&camera, lit_point, 128, 128);
    let (dx, dy) = project(&camera, dark_point, 128, 128);
    let (lit, dark) = (px(&image, lx, ly), px(&image, dx, dy));
    assert!(
        brightness(lit) > brightness(dark) + 60.0,
        "lit {lit:?} vs dark {dark:?}"
    );
    assert!(
        lit[0] > lit[1] && lit[1] > lit[2],
        "base colour hue preserved: {lit:?}"
    );
}

#[test]
fn textures_are_sampled_with_the_right_orientation() {
    let Some(mut engine) = engine(128, 128) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    let checker = ImageData::checkerboard(64, 64, 16, Color::WHITE, Color::BLACK).expect("image");
    let top_left = checker.get_pixel(0, 0).expect("pixel");
    let texture = scene
        .add_texture(checker, TextureOptions::NEAREST)
        .expect("texture");
    add(
        scene,
        primitives::quad(Vec2::splat(2.0)),
        Material::unlit_textured(Color::WHITE, texture),
        Mat4::IDENTITY,
    );
    let image = render(&mut engine);
    save_png("checker_quad", &image);
    // 4×4 cells of 32 px; the texture's first texel is the image's
    // top-left.
    for j in 0..4u32 {
        for i in 0..4u32 {
            let p = px(&image, 16 + 32 * i, 16 + 32 * j);
            let first = (i + j) % 2 == 0;
            let expected = if first == (top_left[0] > 128) { 255 } else { 0 };
            assert!(near(p, [expected; 3], 2), "cell ({i}, {j}) = {p:?}");
        }
    }

    // A lit, textured cube for visual inspection.
    let Some(mut engine) = common::engine(160, 160) else {
        return;
    };
    let camera = Camera::default().looking_at(Vec3::new(2.2, 1.8, 2.8), Vec3::ZERO, Vec3::Y);
    let scene = engine.scene_mut();
    scene.set_camera(camera);
    let checker =
        ImageData::checkerboard(64, 64, 8, Color::WHITE, Color::rgb(0.1, 0.3, 0.9)).expect("image");
    let texture = scene
        .add_texture(checker, TextureOptions::default())
        .expect("texture");
    add(
        scene,
        primitives::cube(1.0),
        Material::lit_textured(Color::WHITE, texture),
        Mat4::IDENTITY,
    );
    let image = render(&mut engine);
    save_png("textured_cube", &image);
    // The front face shows both checker colours.
    let (cx, cy) = project(&camera, Vec3::new(0.0, 0.0, 0.5), 160, 160);
    let mut blue = 0;
    let mut white = 0;
    for y in cy.saturating_sub(12)..cy + 12 {
        for x in cx.saturating_sub(12)..cx + 12 {
            let p = px(&image, x, y);
            if p[2] > p[0] + 40 {
                blue += 1;
            } else if p[0] > 100 && p[0].abs_diff(p[2]) < 20 {
                white += 1;
            }
        }
    }
    assert!(
        blue > 50 && white > 50,
        "front face: {blue} blue, {white} white px"
    );
}

#[test]
fn msaa_smooths_edges() {
    let render_with = |samples: u32| {
        let mut engine = engine_with(
            64,
            64,
            RenderSettings {
                sample_count: samples,
                ..RenderSettings::default()
            },
        )?;
        let scene = engine.scene_mut();
        scene.set_camera(ortho_camera());
        scene.set_clear_color(Color::BLACK);
        add(
            scene,
            primitives::quad(Vec2::splat(1.0)),
            Material::unlit(Color::WHITE),
            Mat4::from_rotation_z(0.5),
        );
        let before = engine.sample_count();
        let image = render(&mut engine);
        assert_eq!(
            engine.sample_count(),
            before,
            "known before the first frame"
        );
        Some((image, engine.sample_count()))
    };
    let Some((aliased, one)) = render_with(1) else {
        return;
    };
    let Some((smooth, four)) = render_with(4) else {
        return;
    };
    save_png("msaa_1x", &aliased);
    save_png("msaa_4x", &smooth);
    assert_eq!(one, 1);
    assert_eq!(four, 4, "4x MSAA is supported on every wgpu backend");
    let partial = |p: [u8; 4]| p[0] > 8 && p[0] < 247;
    assert_eq!(
        count(&aliased, partial),
        0,
        "1x has only fully covered or empty pixels"
    );
    assert!(
        count(&smooth, partial) > 40,
        "4x MSAA produces partially covered edge pixels"
    );
}

#[test]
fn depth_test_orders_overlapping_geometry() {
    for green_first in [true, false] {
        let Some(mut engine) = engine(64, 64) else {
            return;
        };
        let camera = front_camera();
        let scene = engine.scene_mut();
        scene.set_camera(camera);
        scene.set_clear_color(Color::BLACK);
        let near_quad = (
            primitives::quad(Vec2::splat(1.0)),
            Material::unlit(Color::GREEN),
            Mat4::from_translation(Vec3::new(0.0, 0.0, 0.5)),
        );
        let far_quad = (
            primitives::quad(Vec2::splat(2.0)),
            Material::unlit(Color::RED),
            Mat4::IDENTITY,
        );
        if green_first {
            add(scene, near_quad.0, near_quad.1, near_quad.2);
            add(scene, far_quad.0, far_quad.1, far_quad.2);
        } else {
            add(scene, far_quad.0, far_quad.1, far_quad.2);
            add(scene, near_quad.0, near_quad.1, near_quad.2);
        }
        let image = render(&mut engine);
        assert_px(&image, 32, 32, [0, 255, 0], 1);
        let (x, y) = project(&camera, Vec3::new(0.8, 0.0, 0.0), 64, 64);
        assert_px(&image, x, y, [255, 0, 0], 1);
    }
}

#[test]
fn alpha_blending_composites_over_opaque_geometry() {
    let Some(mut engine) = engine(64, 64) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    // The blended quad is added first; it must still be drawn after the
    // opaque one.
    add(
        scene,
        primitives::quad(Vec2::splat(1.0)),
        Material::unlit(Color::new(1.0, 0.0, 0.0, 0.5)),
        Mat4::IDENTITY,
    );
    add(
        scene,
        primitives::quad(Vec2::splat(2.0)),
        Material::unlit(Color::BLUE),
        Mat4::from_translation(Vec3::new(0.0, 0.0, -0.5)),
    );
    let image = render(&mut engine);
    save_png("alpha_blend", &image);
    // Blending happens in linear space: 0.5 red + 0.5 blue.
    let half = srgb_byte(0.5);
    assert_px(&image, 32, 32, [half, 0, half], 2);
    assert_px(&image, 4, 4, [0, 0, 255], 1);
}

#[test]
fn back_faces_are_culled_unless_double_sided() {
    let behind = Camera::default().looking_at(Vec3::new(0.0, 0.0, -3.0), Vec3::ZERO, Vec3::Y);
    for double_sided in [false, true] {
        let Some(mut engine) = engine(32, 32) else {
            return;
        };
        let scene = engine.scene_mut();
        scene.set_camera(behind);
        scene.set_clear_color(Color::BLACK);
        let mut material = Material::unlit(Color::WHITE);
        if double_sided {
            material = material.double_sided();
        }
        add(
            scene,
            primitives::quad(Vec2::splat(1.0)),
            material,
            Mat4::IDENTITY,
        );
        let image = render(&mut engine);
        let expected = if double_sided { 255 } else { 0 };
        assert_px(&image, 16, 16, [expected; 3], 1);
    }
}

#[test]
fn lighting_depends_on_direction_and_unlit_does_not() {
    let base = 0.8;
    let cases = [
        (Vec3::new(0.0, 0.0, -1.0), 1.0),
        (Vec3::new(0.0, -(60f32.to_radians().sin()), -0.5), 0.5),
        (Vec3::new(0.0, 0.0, 1.0), 0.0),
    ];
    for (direction, n_dot_l) in cases {
        for lit in [true, false] {
            let Some(mut engine) = engine(32, 32) else {
                return;
            };
            let scene = engine.scene_mut();
            scene.set_camera(ortho_camera());
            scene.set_directional(DirectionalLight::new(direction, Color::WHITE, 1.0));
            let ambient = scene.ambient().scaled_color().x;
            let color = Color::rgb(base, base, base);
            let material = if lit {
                Material::lit(color)
            } else {
                Material::unlit(color)
            };
            add(
                scene,
                primitives::quad(Vec2::splat(2.0)),
                material,
                Mat4::IDENTITY,
            );
            let image = render(&mut engine);
            let expected = if lit {
                srgb_byte(base * (ambient + n_dot_l))
            } else {
                srgb_byte(base)
            };
            assert_px(&image, 16, 16, [expected; 3], 2);
        }
    }
}

#[test]
fn instances_draw_one_blob_each_in_one_draw_call() {
    let Some(mut engine) = engine(128, 128) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    let mesh = scene
        .add_mesh(primitives::quad(Vec2::splat(0.2)))
        .expect("mesh");
    let material = scene
        .add_material(Material::unlit(Color::WHITE))
        .expect("material");
    let instances = (0..5)
        .map(|i| {
            InstanceTransform::new(Mat4::from_translation(Vec3::new(
                -0.8 + 0.4 * i as f32,
                0.0,
                0.0,
            )))
            .with_tint(Color::rgb(1.0, 1.0 - 0.2 * i as f32, 1.0))
        })
        .collect();
    scene.add_node(Node::new(mesh, material).with_instances(instances));
    // A second plain node with the same mesh and material joins the batch.
    scene.add_node(
        Node::new(mesh, material).with_transform(Mat4::from_translation(Vec3::new(0.0, 0.6, 0.0))),
    );
    let target = OffscreenTarget::new(
        engine.device(),
        128,
        128,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    )
    .expect("target");
    let stats = engine.render_to(&target).expect("render");
    let image = target
        .read_pixels(engine.device(), engine.queue())
        .expect("readback");
    save_png("instances", &image);
    assert_eq!(stats.draw_calls, 1);
    assert_eq!(stats.instances, 6);
    assert_eq!(stats.nodes_drawn, 2);
    assert_eq!(components(&image, |p| brightness(p) > 60.0), 6);
    // Per-instance tints reach the shader.
    let (first, last) = (
        px(&image, project_x(-0.8), 64),
        px(&image, project_x(0.8), 64),
    );
    assert!(first[1] > 250 && last[1] < first[1], "{first:?} {last:?}");
}

fn project_x(x: f32) -> u32 {
    ((x + 1.0) * 64.0) as u32
}

#[test]
fn srgb_and_linear_targets_show_the_same_colours() {
    let Some(mut engine) = engine_with(
        96,
        96,
        RenderSettings {
            sample_count: 1,
            ..RenderSettings::default()
        },
    ) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(front_camera());
    scene.set_clear_color(Color::rgb(0.2, 0.3, 0.4));
    add(
        scene,
        primitives::uv_sphere(0.9, 48, 24),
        Material::lit(Color::rgb(0.7, 0.4, 0.1)),
        Mat4::IDENTITY,
    );
    let mut images = Vec::new();
    for format in [
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Bgra8Unorm,
    ] {
        let target = OffscreenTarget::new(engine.device(), 96, 96, format).expect("target");
        engine.render_to(&target).expect("render");
        images.push(
            target
                .read_pixels(engine.device(), engine.queue())
                .expect("readback"),
        );
    }
    save_png("format_srgb", &images[0]);
    save_png("format_unorm", &images[1]);
    for other in &images[1..] {
        let max_diff = images[0]
            .pixels
            .iter()
            .zip(&other.pixels)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 2,
            "sRGB and non-sRGB targets differ by {max_diff}"
        );
    }
}

#[test]
fn offscreen_targets_resize() {
    let Some(mut engine) = engine(64, 64) else {
        return;
    };
    let scene = engine.scene_mut();
    scene.set_camera(ortho_camera());
    scene.set_clear_color(Color::BLACK);
    add(
        scene,
        primitives::quad(Vec2::splat(0.5)),
        Material::unlit(Color::RED),
        Mat4::IDENTITY,
    );
    assert!(matches!(
        engine.render_frame(std::time::Duration::ZERO),
        Ok(FrameOutcome::Rendered(_))
    ));
    let small = engine.read_headless_pixels().expect("readback");
    assert_eq!((small.width, small.height), (64, 64));
    engine.resize(160, 96).expect("resize");
    assert!(matches!(
        engine.render_frame(std::time::Duration::from_millis(16)),
        Ok(FrameOutcome::Rendered(_))
    ));
    let large = engine.read_headless_pixels().expect("readback");
    assert_eq!((large.width, large.height), (160, 96));
    assert_px(&large, 80, 48, [255, 0, 0], 1);
    assert_px(&large, 5, 48, [0, 0, 0], 1);

    let mut target =
        OffscreenTarget::new(engine.device(), 32, 32, wgpu::TextureFormat::Rgba8UnormSrgb)
            .expect("target");
    target.resize(engine.device(), 48, 40).expect("resize");
    assert_eq!(target.size(), (48, 40));
    engine.render_to(&target).expect("render");
    let image = target
        .read_pixels(engine.device(), engine.queue())
        .expect("readback");
    assert_eq!((image.width, image.height), (48, 40));
    assert_px(&image, 24, 20, [255, 0, 0], 1);
    assert!(
        OffscreenTarget::new(engine.device(), 0, 10, wgpu::TextureFormat::Rgba8UnormSrgb).is_err()
    );
}
