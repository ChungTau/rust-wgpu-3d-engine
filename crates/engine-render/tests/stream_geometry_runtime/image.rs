use engine_core::Camera;
use engine_core::math::{Mat4, Vec3};

use super::oracle::{inspect_page, read_index};
use super::{authored, cook_authored};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Pixel {
    depth: Option<f32>,
    front_hits: u32,
    back_hits: u32,
}

fn intersection(a: Vec3, b: Vec3, c: Vec3, origin: Vec3, ray: Vec3) -> Option<(f32, bool)> {
    let normal = (b - a).cross(c - a);
    let facing = normal.dot(ray);
    if facing == 0.0 {
        return None;
    }
    let t = normal.dot(a - origin) / facing;
    if !(0.0..=1.0).contains(&t) {
        return None;
    }
    let p = origin + t * ray;
    let inside = [(a, b), (b, c), (c, a)]
        .into_iter()
        .all(|(v, w)| (w - v).cross(p - v).dot(normal) >= 0.0);
    inside.then_some((t, facing < 0.0))
}

// Ray/triangle intersections provide a separate CPU image witness for the source and
// each draw-range representation. Count every hit, including backfaces and overlap.
fn witness(triangles: &[[Vec3; 3]], clip: Mat4) -> Vec<Pixel> {
    let inverse = clip.inverse();
    let mut image = Vec::new();
    for y in 0..41 {
        for x in 0..57 {
            // An offset keeps symmetric fixtures away from floating-point edge ties.
            let x = 2.0 * (x as f32 + 0.53125) / 57.0 - 1.0;
            let y = 1.0 - 2.0 * (y as f32 + 0.4140625) / 41.0;
            let origin = inverse.project_point3(Vec3::new(x, y, 0.0));
            let ray = inverse.project_point3(Vec3::new(x, y, 1.0)) - origin;
            let mut pixel = Pixel::default();
            for &[a, b, c] in triangles {
                if let Some((t, front)) = intersection(a, b, c, origin, ray) {
                    pixel.front_hits += u32::from(front);
                    pixel.back_hits += u32::from(!front);
                    let projected = clip * (origin + ray * t).extend(1.0);
                    let depth = projected.z / projected.w;
                    pixel.depth = Some(pixel.depth.map_or(depth, |current| depth.min(current)));
                }
            }
            image.push(pixel);
        }
    }
    image
}

#[test]
fn source_cluster_and_merged_draws_match_exact_cpu_silhouette_depth_winding_and_hit_count() {
    let (coarse, fine) = authored(0.6);
    let cooked = cook_authored(&coarse, &fine);
    let pack = cooked.open_file();
    let (_, index) = read_index(&pack).unwrap();
    let mesh = &fine.primitives[0].mesh;
    let vertices = mesh.positions().collect::<Vec<_>>();
    let source = mesh
        .triangles()
        .map(|triangle| triangle.map(|i| vertices[i as usize]))
        .collect::<Vec<_>>();
    let mut direct = Vec::new();
    let mut merged = Vec::new();
    for node in index.nodes().iter().filter(|node| node.children.is_empty()) {
        for part in node.parts.clone() {
            let page = inspect_page(&pack, &index, part).unwrap();
            let draws = |indices: &[u32]| {
                indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|triangle| triangle.map(|i| page.vertices[i as usize]))
                    .collect::<Vec<_>>()
            };
            for span in page.ranges {
                direct.extend(draws(&page.indices[span]));
            }
            merged.extend(draws(&page.indices));
        }
    }
    assert_eq!(direct, source);
    assert_eq!(merged, source);
    let perspective = Camera::perspective(1.0, 0.2, 50.0)
        .projection
        .matrix(57.0 / 41.0);
    let ortho = Camera::orthographic(2.2, 0.2, 50.0)
        .projection
        .matrix(57.0 / 41.0);
    let mirrored_shear = Mat4::from_cols(
        engine_core::math::Vec4::new(-1.0, 0.27, 0.0, 0.0),
        engine_core::math::Vec4::new(0.32, 1.0, 0.0, 0.0),
        engine_core::math::Vec4::new(0.0, 0.22, 1.0, 0.0),
        engine_core::math::Vec4::W,
    );
    let look = |eye| {
        let mut camera = Camera::default();
        camera.look_at(eye, Vec3::ZERO, Vec3::Y);
        camera.view_matrix()
    };
    let farther = look(Vec3::new(0.0, 0.0, 2.5));
    let oblique = look(Vec3::new(1.2, -0.5, 2.5));
    // Looking down from above the fan center keeps every wedge front-facing.
    // The near plane cuts the raised interior while the outer edges stay visible.
    let mut near_camera = Camera::default();
    near_camera.look_at(
        Vec3::new(-0.35, -0.35, 0.7),
        Vec3::new(-0.35, -0.35, 0.0),
        Vec3::Y,
    );
    let near_view = near_camera.view_matrix();
    let near_clip = perspective * near_view;
    let unclipped = Camera::perspective(1.0, 0.02, 50.0)
        .projection
        .matrix(57.0 / 41.0)
        * near_view;
    let raised = near_clip.project_point3(vertices[3]).z;
    assert!(raised < 0.0);
    assert!(
        vertices[..3]
            .iter()
            .all(|&v| near_clip.project_point3(v).z > 0.0)
    );
    let clipped_image = witness(&source, near_clip);
    let unclipped_image = witness(&source, unclipped);
    assert!(
        clipped_image
            .iter()
            .zip(unclipped_image)
            .any(|(clipped, unclipped)| clipped.depth.is_none() && unclipped.front_hits == 1),
        "near plane should remove covered pixels",
    );
    for (label, clip, model, front) in [
        ("orthographic front", ortho * farther, Mat4::IDENTITY, true),
        (
            "perspective oblique",
            perspective * oblique,
            Mat4::IDENTITY,
            true,
        ),
        (
            "perspective near plane crossing",
            near_clip,
            Mat4::IDENTITY,
            true,
        ),
        (
            "orthographic mirrored shear",
            ortho * farther,
            mirrored_shear,
            false,
        ),
    ] {
        // Winding is measured after transforming the triangle. Transforming only
        // the ray into object space would preserve the original facing on mirrors.
        let render = |triangles: &[[Vec3; 3]]| {
            let world = triangles
                .iter()
                .map(|triangle| triangle.map(|v| model.transform_point3(v)))
                .collect::<Vec<_>>();
            witness(&world, clip)
        };
        let ordinary = render(&source);
        assert!(
            ordinary.iter().any(|pixel| pixel.depth.is_some()),
            "{label}"
        );
        assert!(
            ordinary.iter().any(|pixel| pixel.depth.is_none()),
            "{label}"
        );
        assert!(
            ordinary.iter().all(|pixel| {
                pixel.front_hits + pixel.back_hits <= 1
                    && if front {
                        pixel.back_hits == 0
                    } else {
                        pixel.front_hits == 0
                    }
            }),
            "{label}"
        );
        assert_eq!(render(&direct), ordinary, "{label}");
        assert_eq!(render(&merged), ordinary, "{label}");
    }

    // Negative controls show that independent image invariants detect dropped
    // and duplicate triangles, reversed winding and a depth-only displacement.
    let clip = ortho * farther;
    let ordinary = witness(&source, clip);
    let dropped = witness(&source[1..], clip);
    assert!(
        ordinary
            .iter()
            .zip(dropped)
            .any(|(a, b)| a.depth.is_some() && b.depth.is_none())
    );
    let mut modified = source.clone();
    modified.push(source[0]);
    assert!(witness(&modified, clip).iter().any(|p| p.front_hits == 2));

    modified.pop();
    modified[0].swap(0, 1);
    assert!(witness(&modified, clip).iter().any(|p| p.back_hits == 1));

    let shifted = source
        .iter()
        .map(|triangle| triangle.map(|v| v + Vec3::Z * 0.125))
        .collect::<Vec<_>>();
    let shifted = witness(&shifted, clip);
    assert!(
        ordinary
            .iter()
            .zip(&shifted)
            .all(|(a, b)| a.front_hits == b.front_hits && a.back_hits == b.back_hits)
    );
    assert!(
        ordinary
            .iter()
            .zip(&shifted)
            .any(|(a, b)| a.depth < b.depth || b.depth < a.depth)
    );
}
