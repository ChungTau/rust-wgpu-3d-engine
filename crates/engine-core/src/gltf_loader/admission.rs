use std::borrow::Cow;
use std::collections::{hash_map::Entry, HashMap};

use glam::Mat4;
use gltf::mesh::Mode;

use crate::asset::AssetError;
use crate::mesh::VertexLayout;

use super::buffers::{validate_sparse_indices, BufferBytes};
use super::geometry::GeometryOptions;
use super::{GltfLimits, GltfResourceLimits};

mod document;

pub(super) struct ParsedDocument<'a> {
    pub(super) document: gltf::Document,
    pub(super) blob: Option<Cow<'a, [u8]>>,
    pub(super) document_charge: Option<u64>,
}

/// Inspects references used by the dependency's validation hooks before
/// running normal glTF validation. GLB chunks stay borrowed until admitted.
pub(super) fn parse_document<'a>(
    bytes: &'a [u8],
    resources: &GltfResourceLimits,
) -> Result<ParsedDocument<'a>, AssetError> {
    parse_document_with(bytes, resources, false)
}

pub(super) fn parse_offline_document<'a>(
    bytes: &'a [u8],
    resources: &GltfResourceLimits,
) -> Result<ParsedDocument<'a>, AssetError> {
    parse_document_with(bytes, resources, true)
}

fn parse_document_with<'a>(
    bytes: &'a [u8],
    resources: &GltfResourceLimits,
    offline: bool,
) -> Result<ParsedDocument<'a>, AssetError> {
    if (bytes.len() as u64) > resources.max_input_bytes {
        return Err(AssetError::Unsupported(format!(
            "encoded glTF exceeds the limit of {} bytes (GltfResourceLimits::max_input_bytes)",
            resources.max_input_bytes
        )));
    }
    let glb = if bytes.starts_with(b"glTF") {
        let length = bytes
            .get(8..12)
            .map(|length| u32::from_le_bytes(length.try_into().unwrap()) as usize)
            .filter(|&length| (12..=bytes.len()).contains(&length))
            .ok_or_else(|| AssetError::Parse("GLB header has an invalid declared length".into()))?;
        let glb = gltf::binary::Glb::from_slice(&bytes[..length]).map_err(parse_error)?;
        if offline {
            let chunks_len = 20u64
                + glb.json.len() as u64
                + glb.bin.as_ref().map_or(0, |bin| 8 + bin.len() as u64);
            if length != bytes.len()
                || chunks_len != length as u64
                || !glb.json.len().is_multiple_of(4)
                || glb
                    .bin
                    .as_ref()
                    .is_some_and(|bin| !bin.len().is_multiple_of(4))
            {
                return Err(AssetError::Parse("invalid offline GLB chunk layout".into()));
            }
        }
        Some(glb)
    } else {
        None
    };
    let json = glb.as_ref().map_or(bytes, |glb| glb.json.as_ref());
    let document_charge = document::limit(resources)
        .map(|limit| document::preflight(json, limit))
        .transpose()?;
    let bounded = document_charge.is_some();
    let root = gltf::json::Root::from_slice(json).map_err(|error| {
        if bounded {
            // The dependency's message can contain a very large input string.
            AssetError::Parse(format!(
                "glTF JSON {:?} at line {} column {}",
                error.classify(),
                error.line(),
                error.column()
            ))
        } else {
            parse_error(error)
        }
    })?;
    if offline {
        super::discovery::validate_offline_semantics(&root, bounded)?;
    }
    use gltf::json::{mesh::Semantic, validation::Checked};
    for (mesh_index, mesh) in root.meshes.iter().enumerate() {
        for (primitive_index, primitive) in mesh.primitives.iter().enumerate() {
            if let Some(position) = primitive
                .attributes
                .get(&Checked::Valid(Semantic::Positions))
            {
                let Some(accessor) = root.accessors.get(position.value()) else {
                    return Err(AssetError::Parse(format!(
                        "mesh {mesh_index} primitive {primitive_index}: POSITION accessor {} is out of bounds",
                        position.value()
                    )));
                };
                if bounded {
                    for (name, value) in [("min", &accessor.min), ("max", &accessor.max)] {
                        if value.as_ref().is_some_and(|value| {
                            !value.as_array().is_some_and(|values| {
                                values.len() == 3 && values.iter().all(gltf::json::Value::is_number)
                            })
                        }) {
                            return Err(AssetError::Parse(format!(
                                "mesh {mesh_index} primitive {primitive_index}: POSITION accessor {name} must be three numbers"
                            )));
                        }
                    }
                }
            }
        }
    }
    let document = if bounded {
        validate_bounded_document(root)?
    } else {
        gltf::Document::from_json(root).map_err(parse_error)?
    };
    Ok(ParsedDocument {
        document,
        blob: glb.and_then(|glb| glb.bin),
        document_charge,
    })
}

fn validate_bounded_document(root: gltf::json::Root) -> Result<gltf::Document, AssetError> {
    use gltf::json::validation::Validate;

    // Use the same full traversal as Document::from_json. Ignore lazy paths,
    // since the dependency can build a path from arbitrary source text.
    let mut first = None;
    root.validate(&root, gltf::json::Path::new, &mut |_, error| {
        first.get_or_insert(error);
    });
    if let Some(error) = first {
        return Err(AssetError::Parse(format!(
            "glTF validation failed: {error:?}"
        )));
    }
    Ok(gltf::Document::from_json_without_validation(root))
}

fn parse_error(error: impl ToString) -> AssetError {
    AssetError::Parse(error.to_string())
}

/// One node of the scene that draws a mesh, with its flattened world
/// transform.
pub(super) type Instance<'a> = (gltf::Node<'a>, Mat4);

/// Walks the scene graph and returns, in draw order, every node that draws a
/// mesh with its world transform. Checks on the way, before anything is
/// decoded, that each node is reached exactly once, that every primitive
/// drawn has valid accessors ([`validate_primitive`]) and that the geometry
/// to decode stays within `limits`.
pub(super) fn scene_instances<'a>(
    document: &'a gltf::Document,
    buffers: &[impl BufferBytes],
    limits: &GltfLimits,
) -> Result<Vec<Instance<'a>>, AssetError> {
    let node_count = document.nodes().len();
    let scene = document
        .default_scene()
        .or_else(|| document.scenes().next());
    let roots: Vec<gltf::Node<'_>> = match &scene {
        Some(scene) => scene.nodes().collect(),
        None => {
            // No scene: treat every node without a parent as a root.
            let mut has_parent = vec![false; node_count];
            for node in document.nodes() {
                for child in node.children() {
                    if let Some(flag) = has_parent.get_mut(child.index()) {
                        *flag = true;
                    }
                }
            }
            document
                .nodes()
                .filter(|n| !has_parent.get(n.index()).copied().unwrap_or(false))
                .collect()
        }
    };

    let vertex_stride = u64::from(VertexLayout::standard().stride);
    let mut budget = GeometryBudget {
        limits,
        bytes: 0,
        primitives: 0,
    };
    let mut mesh_primitive_counts = HashMap::new();
    let mut visited = vec![false; node_count];
    let mut stack: Vec<Instance<'_>> = roots
        .into_iter()
        .rev()
        .map(|n| (n, Mat4::IDENTITY))
        .collect();
    let mut instances = Vec::new();
    while let Some((node, parent)) = stack.pop() {
        // In a valid glTF every node has at most one parent and a scene lists
        // each root once, so a traversal reaches each node at most once.
        let seen = visited
            .get_mut(node.index())
            .ok_or_else(|| AssetError::Parse(format!("node {} does not exist", node.index())))?;
        if std::mem::replace(seen, true) {
            return Err(AssetError::Parse(format!(
                "node {} is reached more than once: a cycle, a node with several parents, \
                 or a node listed twice in its scene",
                node.index()
            )));
        }
        let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        if let Some(mesh) = node.mesh() {
            match mesh_primitive_counts.entry(mesh.index()) {
                Entry::Occupied(entry) => budget.add(*entry.get(), 0)?,
                Entry::Vacant(entry) => {
                    let mut count = 0;
                    for primitive in mesh.primitives() {
                        validate_primitive(&primitive, mesh.index(), buffers)?;
                        if let Some(bytes) = estimate_primitive_bytes(&primitive, vertex_stride)? {
                            budget.add(1, bytes)?;
                            count += 1;
                        }
                    }
                    entry.insert(count);
                }
            }
            instances.push((node.clone(), world));
        }
        stack.extend(
            node.children()
                .map(|c| (c, world))
                .collect::<Vec<_>>()
                .into_iter()
                .rev(),
        );
    }
    if scene.is_none() && visited.iter().any(|&v| !v) {
        // Without a scene, a node that no root reaches lies on a cycle (or
        // under one).
        return Err(AssetError::Parse("nodes form a cycle with no root".into()));
    }
    Ok(instances)
}

/// The geometry admitted so far against [`GltfLimits`].
struct GeometryBudget<'l> {
    limits: &'l GltfLimits,
    bytes: u64,
    primitives: usize,
}

impl GeometryBudget<'_> {
    /// Admits drawable instances and any new geometry they need.
    fn add(&mut self, instances: usize, bytes: u64) -> Result<(), AssetError> {
        self.primitives = self
            .primitives
            .checked_add(instances)
            .filter(|&total| {
                total <= self.limits.max_primitives
                    && total <= (isize::MAX as usize) / std::mem::size_of::<crate::asset::ModelPrimitive>()
            })
            .ok_or_else(|| {
                AssetError::Unsupported(format!(
                    "the model exceeds {} primitives (GltfLimits::max_primitives) or the platform's capacity",
                    self.limits.max_primitives
                ))
            })?;
        self.bytes = self
            .bytes
            .checked_add(bytes)
            .filter(|&total| total <= self.limits.max_mesh_bytes)
            .ok_or_else(|| {
                AssetError::Unsupported(format!(
                    "decoded geometry exceeds the limit of {} bytes (GltfLimits::max_mesh_bytes)",
                    self.limits.max_mesh_bytes
                ))
            })?;
        Ok(())
    }
}

/// Checks the renderer's element counts and the capacity of each vertex or
/// index allocation before either source decoding or topology expansion.
fn estimate_primitive_bytes(
    primitive: &gltf::Primitive<'_>,
    vertex_stride: u64,
) -> Result<Option<u64>, AssetError> {
    let Some(positions) = primitive.get(&gltf::Semantic::Positions) else {
        return Ok(None);
    };
    let capacity_error = || {
        AssetError::Unsupported(format!(
            "primitive {} exceeds the renderer's element count or platform's geometry capacity",
            primitive.index()
        ))
    };
    let vertices = u32::try_from(positions.count()).map_err(|_| capacity_error())?;
    let sequence = primitive.indices().map_or(Ok(vertices), |indices| {
        u32::try_from(indices.count()).map_err(|_| capacity_error())
    })?;
    let expanded = match primitive.mode() {
        Mode::LineLoop => sequence.checked_add(1),
        Mode::TriangleFan => sequence.saturating_sub(2).checked_mul(3),
        _ => Some(sequence),
    }
    .ok_or_else(capacity_error)?;
    let options = GeometryOptions::new(primitive);
    let stride = vertex_stride + if options.has_tangents() { 16 } else { 0 };
    let source_vertex_bytes = u64::from(vertices) * stride;
    let source_index_bytes = u64::from(sequence.max(expanded)) * 4;
    let estimated_elements = match primitive.mode() {
        Mode::TriangleFan => u64::from(sequence) * 3,
        _ => u64::from(expanded),
    };
    let source_estimate = source_vertex_bytes + estimated_elements * 4;

    let (output_vertices, output_indices) = if options.flat_normals || options.split_tangents {
        let corners = if primitive.mode() == Mode::TriangleStrip {
            sequence
                .saturating_sub(2)
                .checked_mul(3)
                .ok_or_else(capacity_error)?
        } else {
            expanded
        };
        if options.flat_normals {
            (corners, 0)
        } else {
            // A split needs at least one corner of each UV orientation per
            // duplicate and never makes more than one copy of a source vertex.
            let with_splits = vertices
                .checked_add(vertices.min(corners / 2))
                .ok_or_else(capacity_error)?;
            (with_splits, corners)
        }
    } else {
        (vertices, expanded)
    };
    let vertex_bytes = u64::from(output_vertices) * stride;
    let index_bytes = u64::from(output_indices) * 4;
    if source_vertex_bytes
        .max(source_index_bytes)
        .max(vertex_bytes)
        .max(index_bytes)
        > isize::MAX as u64
    {
        return Err(capacity_error());
    }
    Ok(Some(source_estimate.max(vertex_bytes + index_bytes)))
}

/// Checks the accessors of `primitive` that [`super::geometry::convert_primitive`] reads
/// against the uses the glTF specification allows, so the `gltf` reader never
/// sees a combination it asserts against or does not handle.
fn validate_primitive(
    primitive: &gltf::Primitive<'_>,
    mesh: usize,
    buffers: &[impl BufferBytes],
) -> Result<(), AssetError> {
    use gltf::accessor::{DataType as T, Dimensions as D};
    use gltf::Semantic;

    let vertex_count = primitive
        .get(&Semantic::Positions)
        .map(|positions| positions.count());
    let check = |name: &str,
                 accessor: &gltf::Accessor<'_>,
                 dimensions: &[D],
                 types: &[T],
                 expected_count: Option<usize>|
     -> Result<(), AssetError> {
        let fail = |what: String| {
            Err(AssetError::Parse(format!(
                "mesh {mesh} primitive {}: {name} accessor {}: {what}",
                primitive.index(),
                accessor.index()
            )))
        };
        if !dimensions.contains(&accessor.dimensions()) {
            return fail(format!(
                "type {:?} is not allowed (expected one of {dimensions:?})",
                accessor.dimensions()
            ));
        }
        if !types.contains(&accessor.data_type()) {
            return fail(format!(
                "component type {:?} is not allowed (expected one of {types:?})",
                accessor.data_type()
            ));
        }
        if accessor.count() == 0 {
            return fail("count is 0 (at least 1 is required)".into());
        }
        if let Some(expected) = expected_count {
            if accessor.count() != expected {
                return fail(format!(
                    "count {} does not match POSITION count {expected}",
                    accessor.count()
                ));
            }
        }
        let size = accessor.size();
        let stride_ok = |view: &gltf::buffer::View<'_>, size: usize| {
            view.stride().is_none_or(|stride| stride >= size)
        };
        if let Some(view) = accessor.view() {
            if !stride_ok(&view, size) {
                return fail(format!(
                    "byte stride {} of buffer view {} is smaller than one element ({size} bytes)",
                    view.stride().unwrap_or(0),
                    view.index()
                ));
            }
        }
        if let Some(sparse) = accessor.sparse() {
            if sparse.count() == 0 || sparse.count() > accessor.count() {
                return fail(format!(
                    "sparse count {} is outside 1..={}",
                    sparse.count(),
                    accessor.count()
                ));
            }
            let indices = sparse.indices();
            let values = sparse.values();
            if !stride_ok(&indices.view(), indices.index_type().size())
                || !stride_ok(&values.view(), size)
            {
                return fail(
                    "a sparse buffer view has a byte stride smaller than one element".into(),
                );
            }
            validate_sparse_indices(&indices, sparse.count(), accessor.count(), buffers).map_err(
                |what| {
                    AssetError::Parse(format!(
                        "mesh {mesh} primitive {}: {name} accessor {}: {what}",
                        primitive.index(),
                        accessor.index()
                    ))
                },
            )?;
        }
        Ok(())
    };

    for (semantic, accessor) in primitive.attributes() {
        match semantic {
            Semantic::Positions => {
                check("POSITION", &accessor, &[D::Vec3], &[T::F32], vertex_count)?
            }
            Semantic::Normals => check("NORMAL", &accessor, &[D::Vec3], &[T::F32], vertex_count)?,
            Semantic::Tangents => check("TANGENT", &accessor, &[D::Vec4], &[T::F32], vertex_count)?,
            Semantic::TexCoords(0) => check(
                "TEXCOORD_0",
                &accessor,
                &[D::Vec2],
                &[T::F32, T::U8, T::U16],
                vertex_count,
            )?,
            Semantic::Colors(0) => check(
                "COLOR_0",
                &accessor,
                &[D::Vec3, D::Vec4],
                &[T::F32, T::U8, T::U16],
                vertex_count,
            )?,
            // Not read.
            _ => {}
        }
    }
    if let Some(indices) = primitive.indices() {
        check(
            "indices",
            &indices,
            &[D::Scalar],
            &[T::U8, T::U16, T::U32],
            None,
        )?;
    }
    Ok(())
}
