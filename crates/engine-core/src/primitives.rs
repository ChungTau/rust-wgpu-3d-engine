//! Procedural meshes in the [standard layout](crate::VertexLayout::standard).
//!
//! Every generator returns an indexed `TriangleList` [`MeshData`] with:
//!
//! * counter-clockwise front faces pointing outwards;
//! * unit-length normals (per face for flat shapes, smooth for curved ones);
//! * texture coordinates with the origin at the top-left (v down);
//! * opaque white vertex colours (except [`triangle`]);
//! * 16-bit indices whenever the vertex count allows.
//!
//! Shapes are centred on the origin. Segment counts are clamped to sensible
//! minimums and to [`MAX_SEGMENTS`].

use std::f32::consts::{PI, TAU};

use glam::{Vec2, Vec3};

use crate::mesh::{MeshData, StandardVertex};

/// Upper bound applied to every segment / subdivision count, to keep
/// procedural meshes within a sane size.
pub const MAX_SEGMENTS: u32 = 1024;

const WHITE: [f32; 4] = [1.0; 4];

fn vertex(position: Vec3, normal: Vec3, uv: Vec2) -> StandardVertex {
    StandardVertex::new(position.to_array(), normal.to_array(), uv.to_array(), WHITE)
}

/// A single triangle in the XY plane facing +Z, inscribed in a unit square
/// centred on the origin, with red, green and blue vertex colours.
pub fn triangle() -> MeshData {
    let n = [0.0, 0.0, 1.0];
    let vertices = [
        StandardVertex::new([-0.5, -0.5, 0.0], n, [0.0, 1.0], [1.0, 0.0, 0.0, 1.0]),
        StandardVertex::new([0.5, -0.5, 0.0], n, [1.0, 1.0], [0.0, 1.0, 0.0, 1.0]),
        StandardVertex::new([0.0, 0.5, 0.0], n, [0.5, 0.0], [0.0, 0.0, 1.0, 1.0]),
    ];
    MeshData::from_standard_unchecked(&vertices, vec![0, 1, 2])
}

/// A rectangle of the given `size` (width along X, height along Y) in the XY
/// plane facing +Z.
pub fn quad(size: Vec2) -> MeshData {
    let h = size.abs() * 0.5;
    let n = Vec3::Z;
    let vertices = [
        vertex(Vec3::new(-h.x, -h.y, 0.0), n, Vec2::new(0.0, 1.0)),
        vertex(Vec3::new(h.x, -h.y, 0.0), n, Vec2::new(1.0, 1.0)),
        vertex(Vec3::new(h.x, h.y, 0.0), n, Vec2::new(1.0, 0.0)),
        vertex(Vec3::new(-h.x, h.y, 0.0), n, Vec2::new(0.0, 0.0)),
    ];
    MeshData::from_standard_unchecked(&vertices, vec![0, 1, 2, 0, 2, 3])
}

/// A horizontal grid in the XZ plane facing +Y: `size.x` along X, `size.y`
/// along Z, split into `subdivisions × subdivisions` cells (at least 1).
///
/// UVs span 0..1 with u along +X and v along +Z.
pub fn plane(size: Vec2, subdivisions: u32) -> MeshData {
    let n = subdivisions.clamp(1, MAX_SEGMENTS);
    let h = size.abs() * 0.5;
    let row = n + 1;
    let mut vertices = Vec::with_capacity((row * row) as usize);
    for r in 0..=n {
        let v = r as f32 / n as f32;
        for c in 0..=n {
            let u = c as f32 / n as f32;
            let position = Vec3::new(-h.x + 2.0 * h.x * u, 0.0, -h.y + 2.0 * h.y * v);
            vertices.push(vertex(position, Vec3::Y, Vec2::new(u, v)));
        }
    }
    let mut indices = Vec::with_capacity((6 * n * n) as usize);
    for r in 0..n {
        for c in 0..n {
            let a = r * row + c; // (x0, z0)
            let b = a + row; // (x0, z1)
            let d = a + 1; // (x1, z0)
            let e = b + 1; // (x1, z1)
            indices.extend_from_slice(&[a, b, d, d, b, e]);
        }
    }
    MeshData::from_standard_unchecked(&vertices, indices)
}

/// A cube with edge length `size`. See [`cuboid`].
pub fn cube(size: f32) -> MeshData {
    cuboid(Vec3::splat(size))
}

/// An axis-aligned box with the given edge lengths: 24 vertices (4 per face,
/// so each face has its own normal) and 36 indices. Each face maps the full
/// 0..1 UV square, upright when viewed from outside (with +Y up for side
/// faces).
pub fn cuboid(size: Vec3) -> MeshData {
    let h = size.abs() * 0.5;
    // (normal, right, up) for each face, with right × up = normal so the
    // quads below are counter-clockwise seen from outside.
    let faces = [
        (Vec3::X, Vec3::NEG_Z, Vec3::Y),
        (Vec3::NEG_X, Vec3::Z, Vec3::Y),
        (Vec3::Y, Vec3::X, Vec3::NEG_Z),
        (Vec3::NEG_Y, Vec3::X, Vec3::Z),
        (Vec3::Z, Vec3::X, Vec3::Y),
        (Vec3::NEG_Z, Vec3::NEG_X, Vec3::Y),
    ];
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (normal, right, up) in faces {
        let base = vertices.len() as u32;
        let center = normal * h;
        let r = right * h;
        let u = up * h;
        vertices.push(vertex(center - r - u, normal, Vec2::new(0.0, 1.0)));
        vertices.push(vertex(center + r - u, normal, Vec2::new(1.0, 1.0)));
        vertices.push(vertex(center + r + u, normal, Vec2::new(1.0, 0.0)));
        vertices.push(vertex(center - r + u, normal, Vec2::new(0.0, 0.0)));
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    MeshData::from_standard_unchecked(&vertices, indices)
}

/// A UV sphere with `segments` longitudinal slices (at least 3) and `rings`
/// latitudinal bands (at least 2).
///
/// u wraps once around the Y axis (a seam of duplicated vertices sits at
/// +Z), v runs from 0 at the north pole (+Y) to 1 at the south pole.
pub fn uv_sphere(radius: f32, segments: u32, rings: u32) -> MeshData {
    let radius = radius.abs();
    let segments = segments.clamp(3, MAX_SEGMENTS);
    let rings = rings.clamp(2, MAX_SEGMENTS);
    let row = segments + 1;
    let mut vertices = Vec::with_capacity((row * (rings + 1)) as usize);
    for i in 0..=rings {
        let v = i as f32 / rings as f32;
        let (sin_theta, cos_theta) = (v * PI).sin_cos();
        for j in 0..=segments {
            let u = j as f32 / segments as f32;
            let (sin_phi, cos_phi) = (u * TAU).sin_cos();
            let normal = Vec3::new(sin_theta * sin_phi, cos_theta, sin_theta * cos_phi);
            vertices.push(vertex(normal * radius, normal, Vec2::new(u, v)));
        }
    }
    let mut indices = Vec::with_capacity((6 * segments * (rings - 1)) as usize);
    for i in 0..rings {
        for j in 0..segments {
            let a = i * row + j; // upper-left
            let b = a + row; // lower-left
            let c = b + 1; // lower-right
            let d = a + 1; // upper-right
                           // Skip the degenerate halves of the quads touching the poles.
            if i != 0 {
                indices.extend_from_slice(&[a, b, d]);
            }
            if i != rings - 1 {
                indices.extend_from_slice(&[d, b, c]);
            }
        }
    }
    MeshData::from_standard_unchecked(&vertices, indices)
}

/// A closed cylinder around the Y axis, centred on the origin, with
/// `segments` sides (at least 3).
///
/// The side has smooth radial normals and UVs wrapping once around (v = 0 at
/// the top); the caps have flat ±Y normals and planar UVs.
pub fn cylinder(radius: f32, height: f32, segments: u32) -> MeshData {
    let radius = radius.abs();
    let half_h = height.abs() * 0.5;
    let segments = segments.clamp(3, MAX_SEGMENTS);
    let mut vertices = Vec::with_capacity((4 * segments + 4) as usize);
    let mut indices = Vec::with_capacity((12 * segments) as usize);

    // Side: pairs of (top, bottom) vertices, with a duplicated seam.
    for j in 0..=segments {
        let u = j as f32 / segments as f32;
        let (sin_phi, cos_phi) = (u * TAU).sin_cos();
        let normal = Vec3::new(sin_phi, 0.0, cos_phi);
        let rim = normal * radius;
        vertices.push(vertex(rim + Vec3::Y * half_h, normal, Vec2::new(u, 0.0)));
        vertices.push(vertex(rim - Vec3::Y * half_h, normal, Vec2::new(u, 1.0)));
    }
    for j in 0..segments {
        let top = 2 * j;
        let bottom = top + 1;
        let next_top = top + 2;
        let next_bottom = top + 3;
        indices.extend_from_slice(&[top, bottom, next_bottom, top, next_bottom, next_top]);
    }

    // Caps: a centre vertex plus a ring of rim vertices each.
    for (y, normal) in [(half_h, Vec3::Y), (-half_h, Vec3::NEG_Y)] {
        let centre = vertices.len() as u32;
        vertices.push(vertex(Vec3::new(0.0, y, 0.0), normal, Vec2::splat(0.5)));
        for j in 0..segments {
            let (sin_phi, cos_phi) = (j as f32 / segments as f32 * TAU).sin_cos();
            let uv = Vec2::new(0.5 + 0.5 * sin_phi, 0.5 + 0.5 * cos_phi * normal.y);
            vertices.push(vertex(
                Vec3::new(sin_phi * radius, y, cos_phi * radius),
                normal,
                uv,
            ));
        }
        for j in 0..segments {
            let current = centre + 1 + j;
            let next = centre + 1 + (j + 1) % segments;
            if normal.y > 0.0 {
                indices.extend_from_slice(&[centre, current, next]);
            } else {
                indices.extend_from_slice(&[centre, next, current]);
            }
        }
    }
    MeshData::from_standard_unchecked(&vertices, indices)
}

/// A torus around the Y axis: the tube of radius `minor_radius` follows a
/// circle of radius `major_radius` in the XZ plane. `major_segments` and
/// `minor_segments` (each at least 3) set the resolution around the ring and
/// around the tube.
///
/// u wraps around the ring, v around the tube (starting at the outer
/// equator, moving upwards first).
pub fn torus(
    major_radius: f32,
    minor_radius: f32,
    major_segments: u32,
    minor_segments: u32,
) -> MeshData {
    let major = major_radius.abs();
    let minor = minor_radius.abs();
    let major_segments = major_segments.clamp(3, MAX_SEGMENTS);
    let minor_segments = minor_segments.clamp(3, MAX_SEGMENTS);
    let row = minor_segments + 1;
    let mut vertices = Vec::with_capacity(((major_segments + 1) * row) as usize);
    for i in 0..=major_segments {
        let u = i as f32 / major_segments as f32;
        let (sin_phi, cos_phi) = (u * TAU).sin_cos();
        let ring_centre = Vec3::new(sin_phi, 0.0, cos_phi) * major;
        for j in 0..=minor_segments {
            let v = j as f32 / minor_segments as f32;
            let (sin_theta, cos_theta) = (v * TAU).sin_cos();
            let normal = Vec3::new(sin_phi * cos_theta, sin_theta, cos_phi * cos_theta);
            vertices.push(vertex(
                ring_centre + normal * minor,
                normal,
                Vec2::new(u, v),
            ));
        }
    }
    let mut indices = Vec::with_capacity((6 * major_segments * minor_segments) as usize);
    for i in 0..major_segments {
        for j in 0..minor_segments {
            let a = i * row + j;
            let b = a + row; // next around the ring
            let c = b + 1;
            let d = a + 1; // next around the tube
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    MeshData::from_standard_unchecked(&vertices, indices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{IndexFormat, PrimitiveTopology, VertexSemantic};
    use crate::test_util::*;

    fn normals(mesh: &MeshData) -> Vec<Vec3> {
        mesh.read_attribute::<[f32; 3]>(VertexSemantic::Normal)
            .unwrap()
            .map(Vec3::from_array)
            .collect()
    }

    fn uvs(mesh: &MeshData) -> Vec<Vec2> {
        mesh.read_attribute::<[f32; 2]>(VertexSemantic::TexCoord(0))
            .unwrap()
            .map(Vec2::from_array)
            .collect()
    }

    /// Checks invariants shared by every primitive and returns the
    /// non-degenerate triangles as (face normal, centroid, vertex indices).
    fn check_common(mesh: &MeshData) -> Vec<(Vec3, Vec3, [u32; 3])> {
        mesh.validate().unwrap();
        assert!(mesh.layout.is_standard());
        assert_eq!(mesh.topology, PrimitiveTopology::TriangleList);
        let indices = mesh.indices.as_ref().unwrap();
        if mesh.vertex_count <= 65_536 {
            assert_eq!(indices.format(), IndexFormat::Uint16);
        }
        let n = normals(mesh);
        for normal in &n {
            assert_f32(normal.length(), 1.0, 1e-5);
        }
        for uv in uvs(mesh) {
            assert!(
                (0.0..=1.0).contains(&uv.x) && (0.0..=1.0).contains(&uv.y),
                "{uv:?}"
            );
        }
        let p: Vec<Vec3> = mesh.positions().collect();
        let mut faces = Vec::new();
        for tri in mesh.triangles() {
            let [a, b, c] = tri.map(|i| p[i as usize]);
            let cross = (b - a).cross(c - a);
            assert!(cross.length() > 1e-7, "degenerate triangle {tri:?}");
            let face = cross.normalize();
            // CCW winding agrees with the stored vertex normals.
            let avg = tri.iter().map(|&i| n[i as usize]).sum::<Vec3>();
            assert!(
                face.dot(avg) > 0.0,
                "triangle {tri:?} winding disagrees with normals"
            );
            faces.push((face, (a + b + c) / 3.0, tri));
        }
        faces
    }

    fn check_outward_convex(mesh: &MeshData) {
        for (face, centroid, tri) in check_common(mesh) {
            assert!(face.dot(centroid) > 0.0, "triangle {tri:?} faces inwards");
        }
    }

    fn assert_bounds(mesh: &MeshData, min: Vec3, max: Vec3) {
        let b = mesh.bounds();
        assert_vec3(b.min, min, 1e-5);
        assert_vec3(b.max, max, 1e-5);
    }

    #[test]
    fn triangle_primitive() {
        let mesh = triangle();
        for (face, _, _) in check_common(&mesh) {
            assert_vec3(face, Vec3::Z, EPS);
        }
        assert_eq!(mesh.vertex_count, 3);
        assert_eq!(mesh.element_count(), 3);
        assert_bounds(&mesh, Vec3::new(-0.5, -0.5, 0.0), Vec3::new(0.5, 0.5, 0.0));
        let colors: Vec<[f32; 4]> = mesh
            .read_attribute(VertexSemantic::Color(0))
            .unwrap()
            .collect();
        assert_eq!(colors[0], [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn quad_primitive() {
        let mesh = quad(Vec2::new(4.0, 2.0));
        let faces = check_common(&mesh);
        assert_eq!(faces.len(), 2);
        for (face, _, _) in faces {
            assert_vec3(face, Vec3::Z, EPS);
        }
        assert_eq!((mesh.vertex_count, mesh.element_count()), (4, 6));
        assert_bounds(&mesh, Vec3::new(-2.0, -1.0, 0.0), Vec3::new(2.0, 1.0, 0.0));
        // Top-left vertex has uv (0, 0).
        let p: Vec<Vec3> = mesh.positions().collect();
        let tl = p.iter().position(|v| v.x < 0.0 && v.y > 0.0).unwrap();
        assert_eq!(uvs(&mesh)[tl], Vec2::ZERO);
    }

    #[test]
    fn plane_primitive() {
        for n in [1, 4] {
            let mesh = plane(Vec2::new(6.0, 2.0), n);
            for (face, _, _) in check_common(&mesh) {
                assert_vec3(face, Vec3::Y, EPS);
            }
            assert_eq!(mesh.vertex_count, (n + 1) * (n + 1));
            assert_eq!(mesh.element_count() as u32, 6 * n * n);
            assert_bounds(&mesh, Vec3::new(-3.0, 0.0, -1.0), Vec3::new(3.0, 0.0, 1.0));
        }
        // Zero subdivisions is clamped to one cell.
        assert_eq!(plane(Vec2::ONE, 0).vertex_count, 4);
    }

    #[test]
    fn cube_primitive() {
        let mesh = cube(2.0);
        check_outward_convex(&mesh);
        assert_eq!((mesh.vertex_count, mesh.element_count()), (24, 36));
        assert_bounds(&mesh, Vec3::splat(-1.0), Vec3::splat(1.0));
        // Every face normal is axis aligned and matches its vertex normals.
        let n = normals(&mesh);
        for tri in mesh.triangles() {
            assert_eq!(n[tri[0] as usize], n[tri[1] as usize]);
            assert_eq!(n[tri[0] as usize], n[tri[2] as usize]);
        }
        let box_mesh = cuboid(Vec3::new(1.0, 2.0, 3.0));
        check_outward_convex(&box_mesh);
        assert_bounds(
            &box_mesh,
            Vec3::new(-0.5, -1.0, -1.5),
            Vec3::new(0.5, 1.0, 1.5),
        );
    }

    #[test]
    fn sphere_primitive() {
        let (segments, rings) = (32, 16);
        let mesh = uv_sphere(1.5, segments, rings);
        check_outward_convex(&mesh);
        assert_eq!(mesh.vertex_count, (segments + 1) * (rings + 1));
        assert_eq!(mesh.element_count() as u32, 6 * segments * (rings - 1));
        assert_bounds(&mesh, Vec3::splat(-1.5), Vec3::splat(1.5));
        // Smooth normals point radially.
        for (p, n) in mesh.positions().zip(normals(&mesh)) {
            assert_vec3(p / 1.5, n, 1e-5);
        }
        // Minimum resolution is enforced.
        let tiny = uv_sphere(1.0, 0, 0);
        check_outward_convex(&tiny);
        assert_eq!(tiny.vertex_count, 4 * 3);
    }

    #[test]
    fn cylinder_primitive() {
        let segments = 24;
        let mesh = cylinder(0.5, 3.0, segments);
        check_outward_convex(&mesh);
        assert_eq!(mesh.vertex_count, 4 * segments + 4);
        assert_eq!(mesh.element_count() as u32, 12 * segments);
        assert_bounds(&mesh, Vec3::new(-0.5, -1.5, -0.5), Vec3::new(0.5, 1.5, 0.5));
        check_outward_convex(&cylinder(1.0, 1.0, 1));
    }

    #[test]
    fn torus_primitive() {
        let (major, minor) = (2.0, 0.5);
        let (ms, ns) = (32, 16);
        let mesh = torus(major, minor, ms, ns);
        let faces = check_common(&mesh);
        assert_eq!(mesh.vertex_count, (ms + 1) * (ns + 1));
        assert_eq!(mesh.element_count() as u32, 6 * ms * ns);
        assert_bounds(
            &mesh,
            Vec3::new(-(major + minor), -minor, -(major + minor)),
            Vec3::new(major + minor, minor, major + minor),
        );
        // Not convex: check each face points away from the tube's centre line.
        for (face, centroid, _) in faces {
            let ring_point = Vec3::new(centroid.x, 0.0, centroid.z).normalize() * major;
            assert!(face.dot(centroid - ring_point) > 0.0);
        }
    }

    #[test]
    fn primitives_report_bounds_spheres() {
        let s = cube(2.0).bounding_sphere();
        assert_vec3(s.center, Vec3::ZERO, EPS);
        assert_f32(s.radius, 3f32.sqrt(), 1e-5);
    }
}
