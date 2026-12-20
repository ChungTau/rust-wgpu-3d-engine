use glam::Vec3;
use gltf::{Semantic, mesh::Mode, mesh::util::ReadIndices};

use crate::asset::AssetError;
use crate::mesh::{
    Indices, MeshData, MeshError, PrimitiveTopology, StandardVertex, VertexAttribute, VertexFormat,
    VertexLayout, VertexSemantic,
};

use super::buffers::BufferBytes;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tangents {
    None,
    Supplied,
    Generate,
}

/// Geometry decisions shared by admission and conversion.
pub(super) struct GeometryOptions {
    pub(super) flat_normals: bool,
    pub(super) split_tangents: bool,
    tangents: Tangents,
    use_normal_uvs: bool,
}

impl GeometryOptions {
    pub(super) fn new(primitive: &gltf::Primitive<'_>) -> Self {
        let triangles = matches!(
            primitive.mode(),
            Mode::Triangles | Mode::TriangleStrip | Mode::TriangleFan
        );
        let has_normals = primitive.get(&Semantic::Normals).is_some();
        let normal_texture = primitive.material().normal_texture();
        let use_normal_uvs = normal_texture
            .as_ref()
            .is_some_and(|tex| tex.tex_coord() == 0)
            && primitive.get(&Semantic::TexCoords(0)).is_some();
        let tangents = if has_normals && primitive.get(&Semantic::Tangents).is_some() {
            Tangents::Supplied
        } else if triangles && normal_texture.is_some() {
            Tangents::Generate
        } else {
            Tangents::None
        };
        Self {
            flat_normals: triangles && !has_normals,
            split_tangents: has_normals
                && tangents == Tangents::Generate
                && use_normal_uvs
                && (primitive.indices().is_some() || primitive.mode() != Mode::Triangles),
            tangents,
            use_normal_uvs,
        }
    }

    pub(super) fn has_tangents(&self) -> bool {
        self.tangents != Tangents::None
    }
}

/// Converts one glTF primitive whose accessors passed admission. Primitives
/// without positions have nothing to render.
pub(super) fn convert_primitive(
    primitive: &gltf::Primitive<'_>,
    buffers: &[impl BufferBytes],
) -> Result<Option<MeshData>, AssetError> {
    let reader = primitive.reader(|buffer| buffers.get(buffer.index()).map(BufferBytes::bytes));
    let Some(positions) = reader.read_positions() else {
        return Ok(None);
    };
    if positions.len() == 0 {
        return Ok(None);
    }
    let options = GeometryOptions::new(primitive);
    let vertex_count = positions.len();
    let (mut topology, mut indices) =
        convert_indices(primitive.mode(), vertex_count, reader.read_indices())?;
    let mut normals = reader.read_normals();
    let mut uvs = reader.read_tex_coords(0).map(|uv| uv.into_f32());
    let mut colors = reader.read_colors(0).map(|color| color.into_rgba_f32());
    let vertices = positions.map(|position| StandardVertex {
        position,
        normal: normals
            .as_mut()
            .and_then(Iterator::next)
            .unwrap_or([0.0, 1.0, 0.0]),
        uv: uvs.as_mut().and_then(Iterator::next).unwrap_or([0.0; 2]),
        // Vertex colors in glTF and the engine are linear.
        color: colors.as_mut().and_then(Iterator::next).unwrap_or([1.0; 4]),
    });

    if options.flat_normals || options.tangents == Tangents::Generate {
        // These paths read vertex data through the indices before constructing
        // a MeshData, which normally performs the range and count checks.
        validate_triangles(topology, indices.as_ref(), vertex_count)?;
    }
    if options.flat_normals {
        let faces = triangle_count(topology, indices.as_ref(), vertex_count);
        if topology == PrimitiveTopology::TriangleList && indices.is_none() {
            let mut vertices = vertices;
            let corners = std::iter::from_fn(move || {
                Some([vertices.next()?, vertices.next()?, vertices.next()?])
            });
            return pack_flat_triangles(corners, faces, &options).map(Some);
        }
        let vertices: Vec<_> = vertices.collect();
        let corners =
            triangles(topology, indices.as_ref(), vertex_count).map(|tri| tri.map(|i| vertices[i]));
        return pack_flat_triangles(corners, faces, &options).map(Some);
    }

    let mesh = match options.tangents {
        Tangents::None => pack_vertices(
            vertex_count,
            vertices.map(|vertex| (vertex, None)),
            false,
            topology,
            indices,
        )?,
        Tangents::Supplied => {
            let mut tangents = reader.read_tangents();
            let has_tangents = tangents.is_some();
            pack_vertices(
                vertex_count,
                vertices.map(move |vertex| (vertex, tangents.as_mut().and_then(Iterator::next))),
                has_tangents,
                topology,
                indices,
            )?
        }
        Tangents::Generate if !options.use_normal_uvs => pack_vertices(
            vertex_count,
            vertices.map(|vertex| {
                let tangent = tangent_basis(vertex.normal, Vec3::ZERO, Vec3::ZERO);
                (vertex, Some(tangent))
            }),
            true,
            topology,
            indices,
        )?,
        Tangents::Generate => {
            let mut vertices: Vec<_> = vertices.collect();
            if options.split_tangents {
                split_mirrored_uvs(&mut topology, &mut indices, &mut vertices);
            }
            let sums = accumulate_tangents(topology, indices.as_ref(), &vertices);
            let mut tangents: Vec<_> = sums
                .into_iter()
                .zip(&vertices)
                .map(|((t, b), vertex)| tangent_basis(vertex.normal, t, b))
                .collect();
            // The collection can reuse the allocation for the wider sums.
            // Release any excess capacity before allocating final vertex bytes.
            tangents.shrink_to_fit();
            pack_vertices(
                vertices.len(),
                vertices.into_iter().zip(tangents.into_iter().map(Some)),
                true,
                topology,
                indices,
            )?
        }
    };
    Ok(Some(mesh))
}

fn pack_flat_triangles(
    triangles: impl Iterator<Item = [StandardVertex; 3]>,
    face_count: usize,
    options: &GeometryOptions,
) -> Result<MeshData, AssetError> {
    let triangles = triangles.map(|mut corners| {
        let [e1, e2] = triangle_edges(corners);
        let normal = unit(cross(e1, e2)).unwrap_or(Vec3::Y).to_array();
        for corner in &mut corners {
            corner.normal = normal;
        }
        corners
    });
    let vertex_count = 3 * face_count;
    if !options.has_tangents() {
        let layout = VertexLayout::standard();
        let len = (layout.stride as usize).checked_mul(vertex_count).ok_or(
            MeshError::TooManyVertices {
                count: vertex_count,
            },
        )?;
        let mut data = Vec::with_capacity(len);
        for corners in triangles {
            data.extend_from_slice(bytemuck::cast_slice(&corners));
        }
        debug_assert_eq!(data.len(), len);
        return Ok(MeshData::new(
            layout,
            data,
            None,
            PrimitiveTopology::TriangleList,
        )?);
    }

    let vertices = triangles.flat_map(|corners| {
        let frame = options.use_normal_uvs.then(|| uv_frame(corners)).flatten();
        let (t, b) = frame.map_or((Vec3::ZERO, Vec3::ZERO), |frame| {
            (frame.tangent, frame.bitangent)
        });
        let tangent = tangent_basis(corners[0].normal, t, b);
        corners.map(|corner| (corner, Some(tangent)))
    });
    pack_vertices(
        vertex_count,
        vertices,
        true,
        PrimitiveTopology::TriangleList,
        None,
    )
}

fn pack_vertices(
    vertex_count: usize,
    vertices: impl Iterator<Item = (StandardVertex, Option<[f32; 4]>)>,
    has_tangents: bool,
    topology: PrimitiveTopology,
    indices: Option<Indices>,
) -> Result<MeshData, AssetError> {
    let mut layout = VertexLayout::standard();
    if has_tangents {
        layout.attributes.push(VertexAttribute {
            semantic: VertexSemantic::Tangent,
            format: VertexFormat::Float32x4,
            offset: layout.stride,
            shader_location: VertexSemantic::Tangent.standard_location().unwrap(),
        });
        layout.stride += VertexFormat::Float32x4.size();
    }
    let len =
        (layout.stride as usize)
            .checked_mul(vertex_count)
            .ok_or(MeshError::TooManyVertices {
                count: vertex_count,
            })?;
    let mut data = Vec::with_capacity(len);
    for (vertex, tangent) in vertices {
        data.extend_from_slice(bytemuck::bytes_of(&vertex));
        if let Some(tangent) = tangent {
            data.extend_from_slice(bytemuck::bytes_of(&tangent));
        }
    }
    debug_assert_eq!(data.len(), len);
    Ok(MeshData::new(layout, data, indices, topology)?)
}

fn convert_indices(
    mode: Mode,
    vertex_count: usize,
    source: Option<ReadIndices<'_>>,
) -> Result<(PrimitiveTopology, Option<Indices>), AssetError> {
    use PrimitiveTopology as Topology;

    let topology = match mode {
        Mode::Points => Topology::PointList,
        Mode::Lines => Topology::LineList,
        Mode::LineStrip | Mode::LineLoop => Topology::LineStrip,
        Mode::Triangles | Mode::TriangleFan => Topology::TriangleList,
        Mode::TriangleStrip => Topology::TriangleStrip,
    };
    let strip = matches!(topology, Topology::LineStrip | Topology::TriangleStrip);
    let indices = match mode {
        Mode::LineLoop => {
            let mut seq: Vec<_> = match source {
                Some(source) => source.into_u32().collect(),
                None => (0..vertex_count as u32).collect(),
            };
            if let Some(&first) = seq.first() {
                seq.try_reserve_exact(1).map_err(|error| {
                    AssetError::Unsupported(format!("could not close line loop: {error}"))
                })?;
                seq.push(first);
            }
            Some(Indices::compact(seq, topology))
        }
        Mode::TriangleFan => {
            let seq: Option<Vec<_>> = source.map(|source| source.into_u32().collect());
            let count = seq.as_ref().map_or(vertex_count, Vec::len);
            let mut list = Vec::with_capacity(3 * count.saturating_sub(2));
            let element = |i: usize| seq.as_ref().map_or(i as u32, |seq| seq[i]);
            list.extend(
                (1..count.saturating_sub(1)).flat_map(|i| [element(0), element(i), element(i + 1)]),
            );
            Some(Indices::compact(list, topology))
        }
        _ => source.map(|source| match source {
            ReadIndices::U8(iter) => Indices::U16(iter.map(u16::from).collect()),
            ReadIndices::U16(iter) => {
                let indices: Vec<_> = iter.collect();
                if strip && indices.contains(&u16::MAX) {
                    Indices::U32(indices.into_iter().map(u32::from).collect())
                } else {
                    Indices::U16(indices)
                }
            }
            ReadIndices::U32(iter) => Indices::compact(iter.collect(), topology),
        }),
    };
    Ok((topology, indices))
}

fn validate_triangles(
    topology: PrimitiveTopology,
    indices: Option<&Indices>,
    vertex_count: usize,
) -> Result<(), MeshError> {
    let count = indices.map_or(vertex_count, Indices::len);
    if let Some(indices) = indices {
        if indices.is_empty() {
            return Err(MeshError::EmptyMesh);
        }
        if let Some(index) = indices.iter().find(|&i| i as usize >= vertex_count) {
            return Err(MeshError::IndexOutOfRange {
                index,
                vertex_count: vertex_count as u32,
            });
        }
    }
    let whole = if topology == PrimitiveTopology::TriangleStrip {
        count >= 3
    } else {
        count.is_multiple_of(3)
    };
    if !whole {
        return Err(MeshError::InvalidElementCount { topology, count });
    }
    Ok(())
}

fn triangle_count(
    topology: PrimitiveTopology,
    indices: Option<&Indices>,
    vertex_count: usize,
) -> usize {
    let count = indices.map_or(vertex_count, Indices::len);
    if topology == PrimitiveTopology::TriangleStrip {
        count.saturating_sub(2)
    } else {
        count / 3
    }
}

fn triangles(
    topology: PrimitiveTopology,
    indices: Option<&Indices>,
    vertex_count: usize,
) -> impl Iterator<Item = [usize; 3]> + '_ {
    let element = move |i| indices.map_or(i, |seq| seq.get(i).unwrap() as usize);
    (0..triangle_count(topology, indices, vertex_count)).map(move |t| {
        match topology {
            PrimitiveTopology::TriangleStrip if t % 2 == 0 => [t, t + 1, t + 2],
            PrimitiveTopology::TriangleStrip => [t + 1, t, t + 2],
            _ => [3 * t, 3 * t + 1, 3 * t + 2],
        }
        .map(element)
    })
}

fn triangle_edges(vertices: [StandardVertex; 3]) -> [[f64; 3]; 2] {
    let [a, b, c] = vertices.map(|v| v.position.map(f64::from));
    [b, c].map(|end| std::array::from_fn(|i| end[i] - a[i]))
}

fn cross([ax, ay, az]: [f64; 3], [bx, by, bz]: [f64; 3]) -> [f64; 3] {
    [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx]
}

fn unit(v: [f64; 3]) -> Option<Vec3> {
    let inv_len = v.iter().map(|x| x * x).sum::<f64>().sqrt().recip();
    (inv_len.is_finite() && inv_len > 0.0)
        .then(|| Vec3::from_array(v.map(|x| (x * inv_len) as f32)))
}

struct UvFrame {
    tangent: Vec3,
    bitangent: Vec3,
    mirrored: bool,
}

fn uv_frame(vertices: [StandardVertex; 3]) -> Option<UvFrame> {
    // Widen before subtracting and multiplying so small UV islands and
    // finite positions at either end of the f32 range remain usable.
    let [e1, e2] = triangle_edges(vertices);
    let [a, b, c] = vertices.map(|v| v.uv.map(f64::from));
    let (du1, dv1) = (b[0] - a[0], b[1] - a[1]);
    let (du2, dv2) = (c[0] - a[0], c[1] - a[1]);
    let det = du1 * dv2 - du2 * dv1;
    if det == 0.0 || !det.is_finite() || cross(e1, e2) == [0.0; 3] {
        return None;
    }
    let sign = det.signum();
    Some(UvFrame {
        tangent: unit(std::array::from_fn(|i| (e1[i] * dv2 - e2[i] * dv1) * sign))?,
        bitangent: unit(std::array::from_fn(|i| (e2[i] * du1 - e1[i] * du2) * sign))?,
        mirrored: det < 0.0,
    })
}

/// Keep the source vertex for positive UV orientation and add a copy for
/// negative orientation only where both meet. In a strip the shared elements
/// must become individual triangle-list corners when any index is remapped.
fn split_mirrored_uvs(
    topology: &mut PrimitiveTopology,
    indices: &mut Option<Indices>,
    vertices: &mut Vec<StandardVertex>,
) {
    let original_count = vertices.len();
    let mut orientations = vec![0u8; original_count];
    for tri in triangles(*topology, indices.as_ref(), original_count) {
        if let Some(frame) = uv_frame(tri.map(|i| vertices[i])) {
            for i in tri {
                orientations[i] |= if frame.mirrored { 2 } else { 1 };
            }
        }
    }
    let duplicates = orientations.iter().filter(|&&flags| flags == 3).count();
    if duplicates == 0 {
        return;
    }
    vertices.reserve_exact(duplicates);
    let alternate: Vec<_> = orientations
        .into_iter()
        .enumerate()
        .map(|(i, flags)| {
            if flags == 3 {
                let index = vertices.len() as u32;
                vertices.push(vertices[i]);
                index
            } else {
                0
            }
        })
        .collect();
    let remapped = triangles(*topology, indices.as_ref(), original_count)
        .flat_map(|tri| {
            let mirrored = uv_frame(tri.map(|i| vertices[i])).is_some_and(|frame| frame.mirrored);
            tri.map(|i| {
                if mirrored && alternate[i] != 0 {
                    alternate[i]
                } else {
                    i as u32
                }
            })
        })
        .collect();
    *topology = PrimitiveTopology::TriangleList;
    *indices = Some(Indices::compact(remapped, *topology));
}

fn accumulate_tangents(
    topology: PrimitiveTopology,
    indices: Option<&Indices>,
    vertices: &[StandardVertex],
) -> Vec<(Vec3, Vec3)> {
    let mut sums = vec![(Vec3::ZERO, Vec3::ZERO); vertices.len()];
    for tri in triangles(topology, indices, vertices.len()) {
        if let Some(frame) = uv_frame(tri.map(|i| vertices[i])) {
            for i in tri {
                sums[i].0 += frame.tangent;
                sums[i].1 += frame.bitangent;
            }
        }
    }
    sums
}

fn tangent_basis(normal: [f32; 3], t: Vec3, b: Vec3) -> [f32; 4] {
    let n = Vec3::from_array(normal).normalize_or(Vec3::Y);
    let tangent = (t - n * n.dot(t)).normalize_or(n.any_orthonormal_vector());
    let sign = if n.cross(tangent).dot(b) < 0.0 {
        -1.0
    } else {
        1.0
    };
    tangent.extend(sign).to_array()
}
