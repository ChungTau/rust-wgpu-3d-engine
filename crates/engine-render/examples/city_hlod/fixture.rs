use engine_core::glam::{Mat4, Vec3};
use engine_core::{Camera, Color, Indices, MeshData, StandardVertex};
use engine_render::streaming::manifest::AssetKey;
use engine_render::{Material, Node, NodeHandle, Scene};

pub const ASSET: AssetKey = AssetKey {
    asset: 330,
    revision: 1,
};

pub fn populate(scene: &mut Scene, seam: bool) -> [NodeHandle; 3] {
    let material = scene.add_material(Material::unlit(Color::WHITE)).unwrap();
    let mesh = scene.add_mesh(facade(seam)).unwrap();
    [1.0, 6.0, 11.0].map(|x| {
        scene.add_node(
            Node::new(mesh, material)
                .with_transform(Mat4::from_translation(Vec3::new(x, 1.0, 0.0))),
        )
    })
}

fn facade(seam: bool) -> MeshData {
    // A regular tessellated facade with a two-by-two window left open.
    // The triangle list has no authored R8 fan triples or correspondence.
    let positions = (0..=8u32)
        .flat_map(|j| {
            (0..=8u32).map(move |i| {
                let x = i as f32 * 0.5;
                let y = j as f32 * 0.5;
                StandardVertex::new(
                    [x, y, 0.0],
                    [0.0, 0.0, 1.0],
                    [x * 0.25, y * 0.25],
                    [
                        0.25 + x * 0.125,
                        if seam && i == 2 {
                            0.875
                        } else {
                            0.5 + y * 0.0625
                        },
                        0.75,
                        1.0,
                    ],
                )
            })
        })
        .collect();
    let mut indices = Vec::new();
    for j in 0..8u32 {
        for i in 0..8u32 {
            if (3..5).contains(&i) && (4..6).contains(&j) {
                continue;
            }
            let p = j * 9 + i;
            indices.extend([p, p + 1, p + 10, p, p + 10, p + 9]);
        }
    }
    MeshData::from_standard_vertices(positions, Some(Indices::U32(indices))).unwrap()
}

pub fn camera(distance: f32) -> Camera {
    let target = Vec3::new(8.0, 3.0, 0.0);
    Camera::orthographic(9.0, 0.1, 300.0).looking_at(target + distance * Vec3::Z, target, Vec3::Y)
}
