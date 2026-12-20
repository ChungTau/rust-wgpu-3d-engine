//! Procedural benchmark scenes.

use engine_core::glam::{Mat4, Quat, Vec3};
use engine_core::{Camera, Color, ImageData, LocalLight, MeshData, SkyGradient, primitives};
use engine_render::{
    AmbientOcclusion, BlendMode, Bloom, Environment, EnvironmentSource, InstanceTransform, Lod,
    LodLevel, Material, MaterialHandle, MeshHandle, Node, NodeHandle, PbrMaterial, Scene,
    TextureHandle,
};
use examples_common::{ExampleError, style};

/// Nodes per side of the 10×10×10 node grid.
const SIDE: usize = 10;

fn camera(scene: &mut Scene, distance: f32) {
    scene.set_camera(
        Camera::perspective(50f32.to_radians(), 0.1, 500.0).looking_at(
            Vec3::new(0.6, 0.5, 1.0) * distance,
            Vec3::ZERO,
            Vec3::Y,
        ),
    );
}

/// Placement of node `i` of the node grid at time `t`.
pub fn node_transform(i: usize, t: f32) -> Mat4 {
    let (x, y, z) = (i % SIDE, (i / SIDE) % SIDE, i / (SIDE * SIDE));
    let centre = (SIDE as f32 - 1.0) * 0.5;
    let position = (Vec3::new(x as f32, y as f32, z as f32) - Vec3::splat(centre)) * 1.6;
    Mat4::from_rotation_translation(
        Quat::from_rotation_y(t + i as f32 * 0.1) * Quat::from_rotation_x(0.3 * i as f32),
        position,
    )
}

/// 1 000 nodes (a 10×10×10 grid) using 3 meshes and 8 materials.
pub fn nodes(scene: &mut Scene) -> Result<(), ExampleError> {
    nodes_with(scene, Material::lit)
}

/// The scene of [`nodes`] with metallic-roughness PBR materials (alternately
/// dielectric and metal, roughness from 0.2 to 0.9).
pub fn pbr_nodes(scene: &mut Scene) -> Result<(), ExampleError> {
    let mut i = 0;
    nodes_with(scene, move |color| {
        i += 1;
        PbrMaterial {
            metallic: (i % 2) as f32,
            roughness: 0.2 + 0.1 * (i % 8) as f32,
            ..PbrMaterial::new(color)
        }
        .into_material()
    })
}

/// The scene of [`pbr_nodes`] lit by 16 point lights of range 6 spread
/// through the grid, the most a frame shades with.
pub fn pbr_lit_nodes(scene: &mut Scene) -> Result<(), ExampleError> {
    pbr_nodes(scene)?;
    for i in 0..16 {
        let a = i as f32 * 0.7;
        let position = Vec3::new(a.cos() * 6.0, (i as f32 - 7.5) * 0.9, a.sin() * 6.0);
        scene.add_light(LocalLight::point(position, style::palette(i), 4.0).with_range(6.0));
    }
    Ok(())
}

/// The scene of [`pbr_nodes`] lit by 256 point lights of range 2.5, one
/// between every other pair of neighbouring nodes: the most tiled lighting
/// shades with.
pub fn pbr_many_lit_nodes(scene: &mut Scene) -> Result<(), ExampleError> {
    pbr_nodes(scene)?;
    let step = 1.6;
    for i in 0..256 {
        let (x, y, z) = (i % 8, (i / 8) % 8, i / 64);
        let position = Vec3::new(
            (x as f32 - 3.5) * step * 1.25,
            (y as f32 - 3.5) * step * 1.25,
            (z as f32 - 1.5) * step * 2.5,
        );
        scene.add_light(LocalLight::point(position, style::palette(i), 1.5).with_range(2.5));
    }
    Ok(())
}

/// The scene of [`pbr_nodes`] with two point lights and four spot lights
/// casting shadows (the 16 layers a frame can shadow).
pub fn pbr_shadowed_lights_nodes(scene: &mut Scene) -> Result<(), ExampleError> {
    pbr_nodes(scene)?;
    for i in 0..6 {
        let a = i as f32 * 1.05;
        let position = Vec3::new(a.cos() * 6.0, (i as f32 - 2.5) * 2.0, a.sin() * 6.0);
        let light = if i < 2 {
            LocalLight::point(position, style::palette(i), 6.0)
        } else {
            LocalLight::spot(position, -position, style::palette(i), 12.0, 0.4, 0.7)
        };
        scene.add_light(light.with_range(14.0).with_shadows(true));
    }
    Ok(())
}

/// The scene of [`pbr_nodes`] with the default screen-space ambient
/// occlusion.
pub fn pbr_occluded_nodes(scene: &mut Scene) -> Result<(), ExampleError> {
    pbr_nodes(scene)?;
    scene.set_ambient_occlusion(Some(AmbientOcclusion::default()));
    Ok(())
}

/// The scene of [`pbr_nodes`] with every material alpha blended at alpha
/// 0.4: 1 000 overlapping translucent nodes.
pub fn pbr_translucent_nodes(scene: &mut Scene) -> Result<(), ExampleError> {
    let mut i = 0;
    nodes_with(scene, move |color| {
        i += 1;
        PbrMaterial {
            metallic: (i % 2) as f32,
            roughness: 0.2 + 0.1 * (i % 8) as f32,
            ..PbrMaterial::new(Color::new(color.r, color.g, color.b, 0.4))
        }
        .into_material()
        .with_blend(BlendMode::AlphaBlend)
    })
}

/// 1 000 PBR spheres of 9 024 triangles each in the node grid, the scene
/// that [`pbr_lod_spheres`] reduces.
pub fn pbr_dense_spheres(scene: &mut Scene) -> Result<(), ExampleError> {
    dense_spheres(scene, false)
}

/// The spheres of [`pbr_dense_spheres`] with two coarser levels of detail
/// (960 triangles from 18 units, 120 from 26) for the grid seen from 22
/// units away, whose nodes are 12 to 33 units from the camera.
pub fn pbr_lod_spheres(scene: &mut Scene) -> Result<(), ExampleError> {
    dense_spheres(scene, true)
}

/// The spheres of [`pbr_dense_spheres`] behind a wall that hides all but
/// the top two rows of the grid, the scene occlusion culling is for.
pub fn pbr_walled_spheres(scene: &mut Scene) -> Result<(), ExampleError> {
    dense_spheres(scene, false)?;
    let wall = scene.add_mesh(primitives::cube(1.0))?;
    let grey = scene.add_material(PbrMaterial::new(style::palette(0)).into_material())?;
    // The camera looks at the grid from (0.6, 0.5, 1.0) x 22; the wall
    // stands between them, facing the camera.
    let eye = Vec3::new(0.6, 0.5, 1.0) * 22.0;
    let towards = -eye.normalize();
    scene.add_node(Node::new(wall, grey).with_transform(
        Mat4::from_translation(eye * 0.55 + Vec3::new(0.0, -1.6, 0.0))
            * Mat4::from_quat(Quat::from_rotation_arc(Vec3::Z, towards))
            * Mat4::from_scale(Vec3::new(14.0, 9.0, 0.2)),
    ));
    Ok(())
}

fn dense_spheres(scene: &mut Scene, reduce: bool) -> Result<(), ExampleError> {
    style::apply(scene);
    let fine = scene.add_mesh(primitives::uv_sphere(0.5, 96, 48))?;
    let levels = vec![
        LodLevel::new(scene.add_mesh(primitives::uv_sphere(0.5, 32, 16))?, 18.0),
        LodLevel::new(scene.add_mesh(primitives::uv_sphere(0.5, 12, 6))?, 26.0),
    ];
    let lod = Lod::new(levels).ok_or("level distances")?;
    let lod = reduce.then_some(lod);
    let materials = (0..8)
        .map(|i| {
            scene.add_material(
                PbrMaterial {
                    roughness: 0.2 + 0.1 * i as f32,
                    ..PbrMaterial::new(style::palette(i))
                }
                .into_material(),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    for i in 0..SIDE * SIDE * SIDE {
        let node =
            Node::new(fine, materials[i % materials.len()]).with_transform(node_transform(i, 0.0));
        scene.add_node(match &lod {
            Some(lod) => node.with_lod(lod.clone()),
            None => node,
        });
    }
    camera(scene, 22.0);
    Ok(())
}

/// The scene of [`nodes`] with the default bloom.
pub fn bloom_nodes(scene: &mut Scene) -> Result<(), ExampleError> {
    nodes(scene)?;
    scene.set_bloom(Some(Bloom::default()));
    Ok(())
}

/// The scene of [`pbr_nodes`] lit by a sky gradient, with the skybox.
pub fn pbr_sky_nodes(scene: &mut Scene) -> Result<(), ExampleError> {
    pbr_nodes(scene)?;
    let sky = SkyGradient {
        zenith: Color::rgb(0.15, 0.3, 0.8),
        horizon: Color::rgb(0.7, 0.7, 0.65),
        ground: Color::rgb(0.2, 0.17, 0.12),
    };
    scene.set_environment(Some(Environment::new(EnvironmentSource::Gradient(sky))));
    Ok(())
}

fn nodes_with(
    scene: &mut Scene,
    mut material: impl FnMut(Color) -> Material,
) -> Result<(), ExampleError> {
    style::apply(scene);
    let meshes = [
        scene.add_mesh(primitives::cube(0.8))?,
        scene.add_mesh(primitives::uv_sphere(0.5, 24, 12))?,
        scene.add_mesh(primitives::torus(0.4, 0.15, 32, 12))?,
    ];
    let materials = (0..8)
        .map(|i| scene.add_material(material(style::palette(i))))
        .collect::<Result<Vec<_>, _>>()?;
    for i in 0..SIDE * SIDE * SIDE {
        scene.add_node(
            Node::new(meshes[i % meshes.len()], materials[i % materials.len()])
                .with_transform(node_transform(i, 0.0)),
        );
    }
    camera(scene, 22.0);
    Ok(())
}

/// Nodes per side of the materials grid.
const MATERIALS_SIDE: usize = 16;
/// Distinct materials of the materials grid.
const MATERIALS: usize = 512;

/// 4 096 nodes (a 16×16×16 grid) using 8 meshes and 512 materials: many
/// pipeline-compatible draws that cannot merge, as in a scene of many
/// distinct objects.
pub fn materials(scene: &mut Scene) -> Result<(), ExampleError> {
    style::apply(scene);
    let meshes = [
        scene.add_mesh(primitives::cube(0.8))?,
        scene.add_mesh(primitives::uv_sphere(0.5, 24, 12))?,
        scene.add_mesh(primitives::torus(0.4, 0.15, 32, 12))?,
        scene.add_mesh(primitives::cylinder(0.4, 0.8, 24))?,
        scene.add_mesh(primitives::cuboid(Vec3::new(0.9, 0.4, 0.6)))?,
        scene.add_mesh(primitives::uv_sphere(0.45, 12, 6))?,
        scene.add_mesh(primitives::cube(0.6))?,
        scene.add_mesh(primitives::torus(0.35, 0.1, 24, 8))?,
    ];
    let materials = (0..MATERIALS)
        .map(|i| {
            let t = i as f32 / MATERIALS as f32;
            let colour = style::palette(i).lerp(style::palette(i + 3), t);
            scene.add_material(Material::lit(colour))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let side = MATERIALS_SIDE;
    let centre = (side as f32 - 1.0) * 0.5;
    for i in 0..side * side * side {
        let (x, y, z) = (i % side, (i / side) % side, i / (side * side));
        let position = (Vec3::new(x as f32, y as f32, z as f32) - Vec3::splat(centre)) * 1.6;
        let rotation =
            Quat::from_rotation_y(i as f32 * 0.37) * Quat::from_rotation_x(i as f32 * 0.11);
        // Neighbours differ in both mesh and material.
        let mesh = meshes[(i * 3) % meshes.len()];
        let material = materials[(i * 7) % materials.len()];
        scene.add_node(
            Node::new(mesh, material)
                .with_transform(Mat4::from_rotation_translation(rotation, position)),
        );
    }
    camera(scene, 36.0);
    Ok(())
}

/// 8 192 nodes on a 128×64 ground grid around a camera standing in it and
/// looking along it, so most of the field is outside the view: the scene for
/// frustum culling.
pub fn field(scene: &mut Scene) -> Result<(), ExampleError> {
    style::apply(scene);
    let meshes = [
        scene.add_mesh(primitives::cube(0.8))?,
        scene.add_mesh(primitives::uv_sphere(0.5, 24, 12))?,
        scene.add_mesh(primitives::torus(0.4, 0.15, 32, 12))?,
    ];
    let materials = (0..8)
        .map(|i| scene.add_material(Material::lit(style::palette(i))))
        .collect::<Result<Vec<_>, _>>()?;
    let (columns, rows) = (128, 64);
    for i in 0..columns * rows {
        let (x, z) = ((i % columns) as f32 - 63.5, (i / columns) as f32 - 31.5);
        scene.add_node(
            Node::new(
                meshes[i % meshes.len()],
                materials[(i / 3) % materials.len()],
            )
            .with_transform(Mat4::from_translation(Vec3::new(x * 2.0, 0.0, z * 2.0))),
        );
    }
    scene.set_camera(
        Camera::perspective(50f32.to_radians(), 0.1, 500.0).looking_at(
            Vec3::new(0.0, 3.0, 0.0),
            Vec3::new(40.0, 0.0, 10.0),
            Vec3::Y,
        ),
    );
    Ok(())
}

/// One node drawing 10 000 instances (100×100) of one mesh.
pub fn instances(scene: &mut Scene) -> Result<(), ExampleError> {
    style::apply(scene);
    let mesh = scene.add_mesh(primitives::cube(0.5))?;
    let material = scene.add_material(Material::lit(Color::WHITE))?;
    let instances = (0..100 * 100)
        .map(|i| {
            let (x, z) = ((i % 100) as f32 - 49.5, (i / 100) as f32 - 49.5);
            let y = ((x * 0.2).sin() + (z * 0.15).cos()) * 1.5;
            let t = i as f32 / 10_000.0;
            InstanceTransform::new(Mat4::from_translation(Vec3::new(x, y, z) * 0.8))
                .with_tint(style::palette(0).lerp(style::palette(4), t))
        })
        .collect();
    scene.add_node(Node::new(mesh, material).with_instances(instances));
    camera(scene, 70.0);
    Ok(())
}

/// One cube: the base scene of the upload and resize measurements.
pub fn single(scene: &mut Scene) -> Result<(), ExampleError> {
    style::apply(scene);
    let mesh = scene.add_mesh(primitives::cube(1.0))?;
    let material = scene.add_material(Material::lit(style::palette(1)))?;
    scene.add_node(Node::new(mesh, material));
    camera(scene, 4.0);
    Ok(())
}

/// A UV sphere of 317 × 317 = 100 489 vertices.
pub fn big_mesh() -> MeshData {
    primitives::uv_sphere(1.0, 316, 316)
}

/// A 1024² procedural texture (soft diagonal stripes).
pub fn big_texture() -> Result<ImageData, ExampleError> {
    Ok(ImageData::from_fn(1024, 1024, |x, y| {
        let s = (((x + y) / 32) % 2) as f32;
        Color::rgb(0.2 + 0.6 * s, 0.4, 0.8 - 0.5 * s)
    })?)
}

/// Resources added by [`add_shown`].
pub struct Shown {
    mesh: MeshHandle,
    material: MaterialHandle,
}

/// Adds `mesh` with a lit material (textured if `texture` is given) and a
/// node showing it.
pub fn add_shown(
    scene: &mut Scene,
    mesh: MeshData,
    texture: Option<TextureHandle>,
) -> Result<(Shown, NodeHandle), ExampleError> {
    let mesh = scene.add_mesh(mesh)?;
    let material = match texture {
        Some(t) => Material::lit_textured(Color::WHITE, t),
        None => Material::lit(Color::WHITE),
    };
    let material = scene.add_material(material)?;
    let node = scene.add_node(Node::new(mesh, material));
    Ok((Shown { mesh, material }, node))
}

/// Removes what [`add_shown`] added.
pub fn remove_shown(scene: &mut Scene, shown: Shown, node: NodeHandle) -> Result<(), ExampleError> {
    scene.remove_node(node)?;
    scene.remove_material(shown.material)?;
    scene.remove_mesh(shown.mesh)?;
    Ok(())
}
