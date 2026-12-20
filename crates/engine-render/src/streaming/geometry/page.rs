use engine_core::math::Vec3;
use engine_core::{Aabb, IndexFormat, MeshData};

use super::super::manifest::wire::reserve;
use super::super::{Entry, Pack, PageLease, ResourceKey};
use super::GeometryWitness;
use super::index::{AuthoredNode, LevelMesh};
use super::proof::{
    AUTHORED_FLAG, MARK_BYTES, Mark, WitnessData, check_chart, little_float, root_chart, triangles,
    witness_memory,
};
use super::{
    Error, GeometryIndex, GeometryMesh, GeometryNode, GeometryPart, IDENTITY_BYTES, MAX_INDICES,
    MAX_VERTICES, Meshlet, Reader, Writer, addressable, bytes_for, check_lease, contains,
    read_bounds, read_identity, read_span, standalone, sum_bytes, valid_bounds, write_bounds,
    write_identity, write_span,
};

const MAGIC: &[u8; 8] = b"W3DGPG01";
const HEADER: usize = IDENTITY_BYTES + 6 * 4 + 36;
const MESHLET_BYTES: usize = 52;
pub(super) const MIN_BYTES: u64 = (HEADER + MESHLET_BYTES + 48 + 3 * 4 + 4 + 4) as u64;

/// Validated content in canonical upload order, with offline source remaps.
#[derive(Debug)]
pub struct GeometryPage {
    upload: Vec<u8>,
    meshlets: Vec<Meshlet>,
    source_vertices: Vec<u32>,
    source_triangles: Vec<u32>,
    witness: GeometryWitness,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    pub(super) stride: u32,
    pub(super) vertices: u32,
    pub(super) indices: u32,
    pub(super) meshlets: u32,
    pub(super) authored: bool,
}

impl Shape {
    pub(super) fn vertex_bytes(self) -> u64 {
        u64::from(self.stride) * u64::from(self.vertices)
    }

    fn meshlet_bytes(self) -> u64 {
        (MESHLET_BYTES as u64) * u64::from(self.meshlets)
    }

    fn upload_bytes(self) -> u64 {
        self.vertex_bytes() + u64::from(self.indices) * 4
    }

    fn mark_bytes(self) -> u64 {
        if self.authored {
            u64::from(self.indices / 3) * MARK_BYTES as u64
        } else {
            0
        }
    }

    pub(super) fn witness_bytes(self) -> Result<u64, Error> {
        if self.authored {
            witness_memory(self.upload_bytes(), self.mark_bytes())
        } else {
            Ok(0)
        }
    }

    pub(super) fn stored(self) -> u64 {
        HEADER as u64
            + self.meshlet_bytes()
            + self.upload_bytes()
            + u64::from(self.vertices) * 4
            + u64::from(self.indices / 3) * 4
            + self.mark_bytes()
    }

    pub(super) fn capture(self) -> Result<u64, Error> {
        sum_bytes([
            self.upload_bytes(),
            bytes_for::<Meshlet>(self.meshlets as usize)?,
            bytes_for::<u32>(self.vertices as usize)?,
            bytes_for::<u32>((self.indices / 3) as usize)?,
            bytes_for::<(u32, u32)>(self.vertices as usize)?,
            self.witness_bytes()?,
        ])
    }

    pub(super) fn check(self) -> Result<(), Error> {
        let meshlets = u64::from(self.meshlets);
        if !matches!(self.stride, 48 | 64)
            || meshlets == 0
            || u64::from(self.vertices) < meshlets
            || u64::from(self.vertices) > meshlets * u64::from(MAX_VERTICES)
            || u64::from(self.indices) < meshlets * 3
            || u64::from(self.indices) > meshlets * u64::from(MAX_INDICES)
            || !self.indices.is_multiple_of(3)
        {
            return Err(Error::Invalid("geometry part counts"));
        }
        addressable(self.stored())?;
        Ok(())
    }
}

pub(super) struct PageInput<'a> {
    pub(super) part: &'a GeometryPart,
    pub(super) node: &'a GeometryNode,
    pub(super) mesh: &'a GeometryMesh,
    pub(super) level_mesh: LevelMesh,
    pub(super) authored: Option<&'a AuthoredNode>,
    pub(super) entry: Entry,
    pub(super) triangle_start: u32,
    pub(super) shape: Shape,
}

impl GeometryPage {
    /// Read and validate one content part from the index's original pack.
    pub fn read(pack: &Pack, index: &GeometryIndex, part: u32) -> Result<Self, Error> {
        let input = index.page_input(part)?;
        if input.part.key.source != pack.source_id()
            || input.entry != standalone(pack, input.part.key.key)?
        {
            return Err(Error::Directory(input.part.key.key));
        }
        let size = addressable(input.part.stored)?;
        let mut bytes = reserve(size)?;
        bytes.resize(size, 0);
        pack.read_into(input.part.key.key, &mut bytes)?;
        Self::decode(&bytes, &input)
    }

    /// Decode the exact authenticated part captured by an unchanged directory.
    pub fn from_lease(
        index: &GeometryIndex,
        part: u32,
        lease: &PageLease,
        mut lookup: impl FnMut(ResourceKey) -> Option<Entry>,
    ) -> Result<Self, Error> {
        let input = index.page_input(part)?;
        if check_lease(input.part.key, lease, &mut lookup)? != input.entry {
            return Err(Error::Directory(input.part.key.key));
        }
        Self::decode(lease.bytes(), &input)
    }

    /// Meshlets ordered by first index in the page.
    pub fn meshlets(&self) -> &[Meshlet] {
        &self.meshlets
    }

    /// Original vertex ID for each uploaded vertex, in slab order.
    pub fn source_vertices(&self) -> &[u32] {
        &self.source_vertices
    }

    /// Original triangle ordinals, in draw order.
    pub fn source_triangles(&self) -> &[u32] {
        &self.source_triangles
    }

    /// Move the authenticated correspondence needed to activate an authored sibling group.
    pub(crate) fn take_witness(&mut self) -> GeometryWitness {
        std::mem::take(&mut self.witness)
    }

    /// Release offline remaps and move the canonical upload and draw ranges out.
    pub fn into_upload(self) -> (Vec<u8>, Vec<Meshlet>) {
        (self.upload, self.meshlets)
    }

    pub(super) fn compare_source(&self, mesh: &MeshData) -> Result<(), Error> {
        let stride = mesh.layout.stride as usize;
        let vertex_bytes = stride * self.source_vertices.len();
        let (vertices, indices) = self.upload.split_at(vertex_bytes);
        for (&source, record) in self
            .source_vertices
            .iter()
            .zip(vertices.chunks_exact(stride))
        {
            let original = &mesh.vertex_data[source as usize * stride..][..stride];
            let matches = if cfg!(target_endian = "little") {
                record == original
            } else {
                record
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(original.as_chunks::<4>().0.iter())
                    .all(|(le, native)| {
                        little_float(le).to_bits()
                            == f32::from_ne_bytes([native[0], native[1], native[2], native[3]])
                                .to_bits()
                    })
            };
            if !matches {
                return Err(Error::Invalid("geometry source vertex mismatch"));
            }
        }
        let mut indices = Reader::raw(indices);
        for &triangle in &self.source_triangles {
            for vertex in triangle * 3..triangle * 3 + 3 {
                let actual = self.source_vertices[indices.u32()? as usize];
                let expected = match &mesh.indices {
                    None => vertex,
                    Some(indices) => indices
                        .get(vertex as usize)
                        .ok_or(Error::Invalid("geometry source triangle range"))?,
                };
                if actual != expected {
                    return Err(Error::Invalid("geometry source winding mismatch"));
                }
            }
        }
        indices.finish()
    }

    pub(super) fn compare_splits(&self, splits: &[Vec<u32>]) -> Result<(), Error> {
        let witness = self
            .witness
            .data
            .as_ref()
            .ok_or(Error::Invalid("missing source geometry witness"))?;
        for (&ordinal, bytes) in self
            .source_triangles
            .iter()
            .zip(witness.marks.as_chunks::<MARK_BYTES>().0.iter())
        {
            let parsed = Mark::read(bytes)?;
            if splits
                .get(ordinal as usize)
                .is_none_or(|children| children.len() != parsed.children())
            {
                return Err(Error::Invalid("geometry source split arity mismatch"));
            }
        }
        Ok(())
    }

    fn decode(bytes: &[u8], input: &PageInput<'_>) -> Result<Self, Error> {
        let mut reader = Reader::raw(bytes);
        let flags = read_identity(&mut reader, MAGIC, input.part.key.key)?;
        let mesh = reader.u32()?;
        let node = reader.u32()?;
        let shape = Shape {
            stride: reader.u32()?,
            vertices: reader.u32()?,
            indices: reader.u32()?,
            meshlets: reader.u32()?,
            authored: flags == AUTHORED_FLAG,
        };
        if mesh != input.node.mesh || node != input.part.node || shape != input.shape {
            return Err(Error::Invalid("geometry part identity or counts"));
        }
        let bounds = read_bounds(&mut reader)?;
        let span = read_span(&mut reader)?;
        let local_bounds = input
            .authored
            .map_or(input.node.bounds, |node| node.local_bounds);
        if !contains(local_bounds, bounds)
            || (input.node.parts.len() == 1 && local_bounds != bounds)
            || span
                .zip(input.mesh.uv_span)
                .is_none_or(|(part, mesh)| part[0] < mesh[0] || part[1] < mesh[1])
        {
            return Err(Error::Invalid("geometry part bounds or UV span"));
        }

        let mut records = Reader::raw(reader.take(addressable(shape.meshlet_bytes())?)?);
        let vertices = reader.take(addressable(shape.vertex_bytes())?)?;
        let indices = reader.take(addressable(u64::from(shape.indices) * 4)?)?;
        let vertex_remap = read_u32s(&mut reader, shape.vertices)?;
        let triangle_remap = read_u32s(&mut reader, shape.indices / 3)?;
        let marks = reader.take(addressable(shape.mark_bytes())?)?;
        reader.finish()?;
        if !triangle_remap
            .iter()
            .copied()
            .eq(input.triangle_start..input.triangle_start + shape.indices / 3)
        {
            return Err(Error::Invalid("geometry part triangle order"));
        }
        validate_vertex_remap(vertices, &vertex_remap, input)?;
        let data = Slabs {
            vertices,
            indices,
            stride: shape.stride as usize,
            vertex_remap: &vertex_remap,
            triangle_remap: &triangle_remap,
        };
        let mut meshlets = reserve(shape.meshlets as usize)?;
        let mut next_vertex = 0;
        let mut next_index = 0;
        let mut actual_bounds = Aabb::EMPTY;
        let mut actual_span = [f32::INFINITY; 2];
        for _ in 0..shape.meshlets {
            let meshlet = read_meshlet(&mut records)?;
            (next_vertex, next_index) = validate_range(meshlet, shape, next_vertex, next_index)?;
            let (meshlet_bounds, meshlet_span) =
                data.validate(meshlet, input.level_mesh.index_format.is_none())?;
            actual_bounds = actual_bounds.union(&meshlet_bounds);
            merge_span(&mut actual_span, meshlet_span);
            meshlets.push(meshlet);
        }
        records.finish()?;
        if next_vertex != shape.vertices
            || next_index != shape.indices
            || actual_bounds != bounds
            || span != Some(actual_span)
        {
            return Err(Error::Invalid("geometry part coverage or bounds"));
        }

        let mut upload = reserve(addressable(shape.upload_bytes())?)?;
        upload.extend_from_slice(vertices);
        upload.extend_from_slice(indices);
        let witness = if let Some(authored) = input.authored {
            build_witness(&data, marks, input, authored, bounds, &upload)?
        } else {
            GeometryWitness::default()
        };
        Ok(Self {
            upload,
            meshlets,
            source_vertices: vertex_remap,
            source_triangles: triangle_remap,
            witness,
        })
    }
}

fn build_witness(
    data: &Slabs<'_>,
    marks: &[u8],
    input: &PageInput<'_>,
    authored: &AuthoredNode,
    bounds: Aabb,
    upload: &[u8],
) -> Result<GeometryWitness, Error> {
    let mut local_error = 0.0f32;
    for (triangle, mark) in triangles(data.vertices, data.indices, data.stride)
        .zip(marks.as_chunks::<MARK_BYTES>().0.iter())
    {
        let mark = Mark::read(mark)?;
        if (input.node.children.is_empty() && (mark.fan || mark.error != 0.0))
            || mark.error > input.node.error
        {
            return Err(Error::Invalid("geometry triangle error or leaf split"));
        }
        if authored.level == 0 && root_chart(triangle, little_float)? != mark.chart {
            return Err(Error::Invalid("authored geometry root chart"));
        }
        check_chart(triangle, mark.chart, little_float)?;
        local_error = local_error.max(mark.error);
    }
    if input.node.parts.len() == 1 && local_error != input.node.error {
        return Err(Error::Invalid("geometry part error summary"));
    }
    let mut records = reserve(upload.len())?;
    records.extend_from_slice(upload);
    let mut packed_marks = reserve(marks.len())?;
    packed_marks.extend_from_slice(marks);
    Ok(GeometryWitness {
        data: Some(WitnessData {
            key: input.part.key,
            entry: input.entry,
            bounds,
            error: local_error,
            stride: data.stride,
            vertex_bytes: data.vertices.len(),
            records,
            marks: packed_marks,
        }),
    })
}

fn read_u32s(reader: &mut Reader<'_>, count: u32) -> Result<Vec<u32>, Error> {
    let encoded = reader.take(addressable(u64::from(count) * 4)?)?;
    let mut values = reserve(count as usize)?;
    let mut words = Reader::raw(encoded);
    for _ in 0..count {
        values.push(words.u32()?);
    }
    Ok(values)
}

fn read_meshlet(reader: &mut Reader<'_>) -> Result<Meshlet, Error> {
    Ok(Meshlet {
        bounds: read_bounds(reader)?,
        uv_span: read_span(reader)?,
        first_vertex: reader.u32()?,
        vertex_count: reader.u32()?,
        first_index: reader.u32()?,
        index_count: reader.u32()?,
    })
}

fn validate_range(
    meshlet: Meshlet,
    shape: Shape,
    next_vertex: u32,
    next_index: u32,
) -> Result<(u32, u32), Error> {
    if meshlet.first_vertex != next_vertex
        || meshlet.first_index != next_index
        || !(1..=MAX_VERTICES).contains(&meshlet.vertex_count)
        || !(3..=MAX_INDICES).contains(&meshlet.index_count)
        || !meshlet.index_count.is_multiple_of(3)
    {
        return Err(Error::Invalid("geometry meshlet range"));
    }
    let vertex_end = next_vertex
        .checked_add(meshlet.vertex_count)
        .filter(|&end| end <= shape.vertices)
        .ok_or(Error::Invalid("geometry meshlet vertex range"))?;
    let index_end = next_index
        .checked_add(meshlet.index_count)
        .filter(|&end| end <= shape.indices)
        .ok_or(Error::Invalid("geometry meshlet index range"))?;
    Ok((vertex_end, index_end))
}

fn validate_vertex_remap(
    vertices: &[u8],
    remap: &[u32],
    input: &PageInput<'_>,
) -> Result<(), Error> {
    let mut ids = reserve(remap.len())?;
    let stride = input.shape.stride as usize;
    for (local, &source) in remap.iter().enumerate() {
        if source >= input.level_mesh.vertices
            || (input.level_mesh.index_format == Some(IndexFormat::Uint16)
                && source > u16::MAX.into())
        {
            return Err(Error::Invalid("geometry source vertex ID"));
        }
        let record = &vertices[local * stride..][..stride];
        if record
            .as_chunks::<4>()
            .0
            .iter()
            .any(|word| !little_float(word).is_finite())
        {
            return Err(Error::Invalid("nonfinite geometry vertex attribute"));
        }
        ids.push((source, local as u32));
    }
    ids.sort_unstable();
    for pair in ids.windows(2) {
        let [(a, x), (b, y)] = [pair[0], pair[1]];
        if a == b
            && vertices[x as usize * stride..][..stride]
                != vertices[y as usize * stride..][..stride]
        {
            return Err(Error::Invalid(
                "inconsistent geometry source vertex records",
            ));
        }
    }
    Ok(())
}

struct Slabs<'a> {
    vertices: &'a [u8],
    indices: &'a [u8],
    stride: usize,
    vertex_remap: &'a [u32],
    triangle_remap: &'a [u32],
}

impl Slabs<'_> {
    fn validate(&self, meshlet: Meshlet, unindexed: bool) -> Result<(Aabb, [f32; 2]), Error> {
        let first_vertex = meshlet.first_vertex as usize;
        let vertex_count = meshlet.vertex_count as usize;
        let vertices = first_vertex..first_vertex + vertex_count;
        let first_index = meshlet.first_index as usize;
        let index_count = meshlet.index_count as usize;
        let mut local_remap = [u32::MAX; MAX_VERTICES as usize];
        local_remap[..vertex_count].copy_from_slice(&self.vertex_remap[vertices.clone()]);
        local_remap[..vertex_count].sort_unstable();
        if local_remap[..vertex_count]
            .windows(2)
            .any(|ids| ids[0] == ids[1])
        {
            return Err(Error::Invalid("duplicate geometry meshlet vertex"));
        }
        let mut used = 0u64;
        let mut bounds = Aabb::EMPTY;
        let mut span = [f32::INFINITY; 2];
        let mut indices = Reader::raw(&self.indices[first_index * 4..][..index_count * 4]);
        for triangle in first_index / 3..(first_index + index_count) / 3 {
            let mut uv = [[0.0; 2]; 3];
            for (corner, uv) in uv.iter_mut().enumerate() {
                let index = indices.u32()? as usize;
                if !vertices.contains(&index) {
                    return Err(Error::Invalid("geometry index outside meshlet"));
                }
                if unindexed
                    && self.vertex_remap[index] != self.triangle_remap[triangle] * 3 + corner as u32
                {
                    return Err(Error::Invalid("geometry unindexed winding"));
                }
                used |= 1u64 << (index - first_vertex);
                let record = &self.vertices[index * self.stride..][..self.stride];
                bounds.expand_to_include(position(record, little_float));
                *uv = tex_coord(record, little_float);
            }
            merge_span(&mut span, triangle_span(uv)?);
        }
        if used.count_ones() != meshlet.vertex_count
            || bounds != meshlet.bounds
            || meshlet.uv_span != Some(span)
        {
            return Err(Error::Invalid("meshlet slack, bounds or UV span"));
        }
        Ok((bounds, span))
    }
}

pub(super) fn position(record: &[u8], float: fn(&[u8]) -> f32) -> Vec3 {
    Vec3::new(
        float(&record[..4]),
        float(&record[4..8]),
        float(&record[8..12]),
    )
}

pub(super) fn tex_coord(record: &[u8], float: fn(&[u8]) -> f32) -> [f32; 2] {
    [float(&record[24..28]), float(&record[28..32])]
}

pub(super) fn triangle_span([a, b, c]: [[f32; 2]; 3]) -> Result<[f32; 2], Error> {
    let span =
        [0, 1].map(|axis| a[axis].max(b[axis]).max(c[axis]) - a[axis].min(b[axis]).min(c[axis]));
    if span.iter().any(|value| !value.is_finite()) {
        return Err(Error::Invalid("geometry triangle UV span"));
    }
    Ok(span)
}

pub(super) fn merge_span(span: &mut [f32; 2], other: [f32; 2]) {
    for axis in 0..2 {
        span[axis] = span[axis].min(other[axis]);
    }
}

pub(super) struct PageEncoder {
    bytes: Vec<u8>,
    vertex_start: usize,
    index_start: usize,
    vertex_remap_start: usize,
    triangle_remap_start: usize,
    marks_start: usize,
    stride: usize,
}

impl PageEncoder {
    pub(super) fn new(
        key: super::Key,
        mesh: u32,
        node: u32,
        shape: Shape,
        bounds: Aabb,
        span: [f32; 2],
        meshlets: &[Meshlet],
    ) -> Result<Self, Error> {
        shape.check()?;
        if !valid_bounds(bounds) {
            return Err(Error::Invalid("geometry part bounds"));
        }
        let size = addressable(shape.stored())?;
        let mut writer = Writer::exact(size)?;
        write_identity(
            &mut writer,
            MAGIC,
            key,
            if shape.authored { AUTHORED_FLAG } else { 0 },
        )?;
        for value in [
            mesh,
            node,
            shape.stride,
            shape.vertices,
            shape.indices,
            shape.meshlets,
        ] {
            writer.u32(value)?;
        }
        write_bounds(&mut writer, bounds)?;
        write_span(&mut writer, Some(span))?;
        for meshlet in meshlets {
            write_bounds(&mut writer, meshlet.bounds)?;
            write_span(&mut writer, meshlet.uv_span)?;
            for value in [
                meshlet.first_vertex,
                meshlet.vertex_count,
                meshlet.first_index,
                meshlet.index_count,
            ] {
                writer.u32(value)?;
            }
        }
        let vertex_start = HEADER + addressable(shape.meshlet_bytes())?;
        let index_start = vertex_start + addressable(shape.vertex_bytes())?;
        let vertex_remap_start = vertex_start + addressable(shape.upload_bytes())?;
        let triangle_remap_start = vertex_remap_start + shape.vertices as usize * 4;
        let marks_start = triangle_remap_start + (shape.indices as usize / 3) * 4;
        debug_assert_eq!(writer.bytes.len(), vertex_start);
        writer.bytes.resize(size, 0);
        Ok(Self {
            bytes: writer.bytes,
            vertex_start,
            index_start,
            vertex_remap_start,
            triangle_remap_start,
            marks_start,
            stride: shape.stride as usize,
        })
    }

    pub(super) fn vertex(&mut self, ordinal: u32, source: u32, native_record: &[u8]) {
        let ordinal = ordinal as usize;
        let record = &mut self.bytes[self.vertex_start + ordinal * self.stride..][..self.stride];
        record.copy_from_slice(native_record);
        if cfg!(target_endian = "big") {
            for word in record.as_chunks_mut::<4>().0.iter_mut() {
                word.reverse();
            }
        }
        self.word(self.vertex_remap_start, ordinal, source);
    }

    pub(super) fn index(&mut self, ordinal: u32, value: u32) {
        self.word(self.index_start, ordinal as usize, value);
    }

    pub(super) fn triangle(&mut self, ordinal: u32, source: u32) {
        self.word(self.triangle_remap_start, ordinal as usize, source);
    }

    pub(super) fn mark(&mut self, ordinal: u32, mark: Mark) {
        let start = self.marks_start + ordinal as usize * MARK_BYTES;
        self.bytes[start..][..MARK_BYTES].copy_from_slice(&mark.encode());
    }

    fn word(&mut self, start: usize, ordinal: usize, value: u32) {
        self.bytes[start + ordinal * 4..][..4].copy_from_slice(&value.to_le_bytes());
    }

    pub(super) fn finish(self) -> Vec<u8> {
        self.bytes
    }
}
