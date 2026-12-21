//! W3DBAKE revision 1. All integers and IEEE-754 floats are little endian.
//! The 80-byte header is magic, u32 version, u32 reserved, then four
//! (u64 absolute offset, u64 byte length) entries for atlas, placements,
//! SH grid and probes. Sections are contiguous and consume the whole file.
//!
//! Atlas: u32 width/height, three RGB f32 layers.
//! Placements: u32 count, then u64 placement/source/revision/fingerprint,
//! 16 f32 column-major transform, u32 chart/triangle counts, charts (u32
//! x/y/width/height/padding), triangles (u32 chart then three [u32 source
//! vertex, f32 u/v] corners).
//! SH grid: u32 presence, then RGB-shaped f32 origin and spacing, u32
//! dimensions[3], and cells (u32 presence, then 3×9 RGB coefficients).
//! Probes: u32 count, then u64 ID, three f32x3 vectors (min/max/center),
//! i32 priority, f32 fade distance, u32 size, three complete RGB mip chains.

use std::io::{Read, Write};

use engine_core::ShIrradiance;
use engine_core::glam::{Mat4, Vec2, Vec3};

use super::asset::atlas_pixels;
use super::lighting::{checked_probe_total, cube_texels, grid_size};
use super::{
    AtlasChart, BakedAsset, BakedAssetData, BakedError, BakedPlacement, MAX_CHARTS, MAX_PLACEMENTS,
    MAX_PROBES, MAX_TRIANGLES, MeshSource, ProbeBox, ReflectionProbe, ShGrid, Uv1Corner,
    Uv1Triangle,
};

const MAGIC: &[u8; 8] = b"W3DBAKE\0";
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 80;
const MAX_FILE_BYTES: usize = 80 << 20;
const RGB_BYTES: usize = 12;
const ALL_SH_BYTES: usize = 3 * 9 * RGB_BYTES;

impl BakedAsset {
    /// Decodes one complete sidecar from memory and applies the same
    /// validation as the CPU baker. Trailing bytes are invalid.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BakedError> {
        let header = bytes
            .get(..HEADER_BYTES)
            .ok_or(BakedError::Invalid("truncated header"))?;
        let (sections, total) = directory(header)?;
        if bytes.len() != total {
            return Err(BakedError::Invalid("sidecar byte length"));
        }
        let [atlas, placements, grid, probes] =
            sections.map(|(offset, length)| &bytes[offset..offset + length]);
        let (atlas_size, atlas) = decode_atlas(atlas)?;
        Self::new(BakedAssetData {
            atlas_size,
            atlas,
            placements: decode_placements(placements)?,
            sh_grid: decode_grid(grid)?,
            probes: decode_probes(probes)?,
        })
    }

    /// Reads one standalone sidecar through EOF. Its header and declared
    /// size are checked before allocating the file buffer.
    pub fn read(mut reader: impl Read) -> Result<Self, BakedError> {
        let mut header = [0; HEADER_BYTES];
        reader.read_exact(&mut header)?;
        let (_, total) = directory(&header)?;
        let mut bytes = vec![0; total];
        bytes[..HEADER_BYTES].copy_from_slice(&header);
        reader.read_exact(&mut bytes[HEADER_BYTES..])?;
        match reader.read_exact(&mut [0]) {
            Ok(()) => Err(BakedError::Invalid("trailing sidecar data")),
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
                Self::from_bytes(&bytes)
            }
            Err(error) => Err(error.into()),
        }
    }

    /// Encodes the canonical standalone binary sidecar.
    pub fn to_bytes(&self) -> Result<Vec<u8>, BakedError> {
        let lengths = lengths(&self.data);
        let mut bytes = Vec::with_capacity(HEADER_BYTES + lengths.iter().sum::<usize>());
        encode(&mut bytes, &self.data, lengths)?;
        Ok(bytes)
    }

    /// Writes the canonical standalone binary sidecar to the supplied sink.
    pub fn write(&self, writer: impl Write) -> Result<(), BakedError> {
        encode(writer, &self.data, lengths(&self.data))?;
        Ok(())
    }
}

type Directory = [(usize, usize); 4];

fn directory(header: &[u8]) -> Result<(Directory, usize), BakedError> {
    let mut cursor = Decoder(header);
    if cursor.take::<8>()? != *MAGIC || cursor.u32()? != VERSION || cursor.u32()? != 0 {
        return Err(BakedError::Invalid("sidecar magic, version or flags"));
    }
    let mut sections = [(0, 0); 4];
    let mut end = HEADER_BYTES;
    for entry in &mut sections {
        let offset = cursor.u64()?;
        let length =
            usize::try_from(cursor.u64()?).map_err(|_| BakedError::Limit("sidecar bytes"))?;
        if offset != end as u64 || length == 0 {
            return Err(BakedError::Invalid("sidecar section offset or length"));
        }
        *entry = (end, length);
        end = end
            .checked_add(length)
            .filter(|&n| n <= MAX_FILE_BYTES)
            .ok_or(BakedError::Limit("sidecar bytes"))?;
    }
    Ok((sections, end))
}

fn lengths(data: &BakedAssetData) -> [usize; 4] {
    [
        8 + data
            .atlas
            .iter()
            .map(|texels| texels.len() * RGB_BYTES)
            .sum::<usize>(),
        4 + data
            .placements
            .iter()
            .map(|item| 104 + 20 * item.charts.len() + 40 * item.triangles.len())
            .sum::<usize>(),
        4 + data.sh_grid.as_ref().map_or(0, |grid| {
            36 + 4 * grid.cells.len() + ALL_SH_BYTES * grid.cells.iter().flatten().count()
        }),
        4 + data
            .probes
            .iter()
            .map(|probe| {
                56 + probe
                    .texels
                    .iter()
                    .map(|texels| texels.len() * RGB_BYTES)
                    .sum::<usize>()
            })
            .sum::<usize>(),
    ]
}

fn encode(writer: impl Write, data: &BakedAssetData, lengths: [usize; 4]) -> std::io::Result<()> {
    let mut out = Encoder(writer);
    out.0.write_all(MAGIC)?;
    out.u32s([VERSION, 0])?;
    let mut offset = HEADER_BYTES;
    for length in lengths {
        out.u64s([offset as u64, length as u64])?;
        offset += length;
    }
    out.u32s(data.atlas_size)?;
    out.rgb(data.atlas.iter().flatten().copied())?;
    out.u32s([data.placements.len() as u32])?;
    for item in &data.placements {
        out.u64s([
            item.id,
            item.source.id,
            item.source.revision,
            item.source.fingerprint,
        ])?;
        out.floats(item.world_from_local.to_cols_array())?;
        out.u32s([item.charts.len() as u32, item.triangles.len() as u32])?;
        for chart in &item.charts {
            out.u32s(
                chart
                    .origin
                    .into_iter()
                    .chain(chart.size)
                    .chain([chart.padding]),
            )?;
        }
        for triangle in &item.triangles {
            out.u32s([triangle.chart])?;
            for corner in triangle.corners {
                out.u32s([corner.source_vertex])?;
                out.floats(corner.uv.to_array())?;
            }
        }
    }
    out.u32s([u32::from(data.sh_grid.is_some())])?;
    if let Some(grid) = &data.sh_grid {
        out.rgb([grid.origin, grid.spacing])?;
        out.u32s(grid.dimensions)?;
        for cell in &grid.cells {
            out.u32s([u32::from(cell.is_some())])?;
            if let Some(states) = cell {
                out.rgb(states.iter().flat_map(|state| state.coefficients))?;
            }
        }
    }
    out.u32s([data.probes.len() as u32])?;
    for probe in &data.probes {
        let bounds = probe.bounds;
        out.u64s([bounds.id])?;
        out.rgb([bounds.min, bounds.max, bounds.center])?;
        out.u32s([
            u32::from_le_bytes(bounds.priority.to_le_bytes()),
            bounds.fade_distance.to_bits(),
            probe.size,
        ])?;
        out.rgb(probe.texels.iter().flatten().copied())?;
    }
    Ok(())
}

type AtlasLayers = [Vec<Vec3>; 3];

fn decode_atlas(section: &[u8]) -> Result<([u32; 2], AtlasLayers), BakedError> {
    let mut cursor = Decoder(section);
    let size = cursor.u32s()?;
    let count = atlas_pixels(size)?;
    if cursor.0.len() != 3 * count * RGB_BYTES {
        return Err(BakedError::Invalid("atlas section length"));
    }
    Ok((size, cursor.layers(count)?))
}

fn decode_placements(section: &[u8]) -> Result<Vec<BakedPlacement>, BakedError> {
    let mut cursor = Decoder(section);
    let count = cursor.count(MAX_PLACEMENTS, "placement count")?;
    cursor.ensure(count * 104)?;
    let mut items = Vec::with_capacity(count);
    let mut charts_left = MAX_CHARTS;
    let mut triangles_left = MAX_TRIANGLES;
    for _ in 0..count {
        let id = cursor.u64()?;
        let source = MeshSource {
            id: cursor.u64()?,
            revision: cursor.u64()?,
            fingerprint: cursor.u64()?,
        };
        let world_from_local = Mat4::from_cols_array(&cursor.floats()?);
        let chart_count = cursor.count(charts_left, "chart count")?;
        let triangle_count = cursor.count(triangles_left, "triangle count")?;
        charts_left -= chart_count;
        triangles_left -= triangle_count;
        cursor.ensure(chart_count * 20 + triangle_count * 40)?;
        let charts = (0..chart_count)
            .map(|_| {
                Ok(AtlasChart {
                    origin: cursor.u32s()?,
                    size: cursor.u32s()?,
                    padding: cursor.u32()?,
                })
            })
            .collect::<Result<_, BakedError>>()?;
        let mut triangles = Vec::with_capacity(triangle_count);
        for _ in 0..triangle_count {
            let chart = cursor.u32()?;
            let mut corner = || {
                Ok::<_, BakedError>(Uv1Corner {
                    source_vertex: cursor.u32()?,
                    uv: Vec2::from_array(cursor.floats()?),
                })
            };
            triangles.push(Uv1Triangle {
                chart,
                corners: [corner()?, corner()?, corner()?],
            });
        }
        items.push(BakedPlacement {
            id,
            source,
            world_from_local,
            charts,
            triangles,
        });
    }
    cursor.finish(items)
}

fn decode_grid(section: &[u8]) -> Result<Option<ShGrid>, BakedError> {
    let mut cursor = Decoder(section);
    if !cursor.flag()? {
        return cursor.finish(None);
    }
    let origin = cursor.rgb()?;
    let spacing = cursor.rgb()?;
    let dimensions = cursor.u32s()?;
    let count = grid_size(origin, spacing, dimensions)?;
    cursor.ensure(count * 4)?;
    let mut cells = Vec::with_capacity(count);
    for _ in 0..count {
        if cursor.flag()? {
            cursor.ensure(ALL_SH_BYTES)?;
            let mut states = [ShIrradiance::default(); 3];
            for state in &mut states {
                for coefficient in &mut state.coefficients {
                    *coefficient = cursor.rgb()?;
                }
            }
            cells.push(Some(states));
        } else {
            cells.push(None);
        }
    }
    cursor.finish(Some(ShGrid {
        origin,
        spacing,
        dimensions,
        cells,
    }))
}

fn decode_probes(section: &[u8]) -> Result<Vec<ReflectionProbe>, BakedError> {
    let mut cursor = Decoder(section);
    let count = cursor.count(MAX_PROBES, "probe count")?;
    cursor.ensure(count * 56)?;
    let mut probes = Vec::with_capacity(count);
    let mut total = 0;
    for _ in 0..count {
        let bounds = ProbeBox {
            id: cursor.u64()?,
            min: cursor.rgb()?,
            max: cursor.rgb()?,
            center: cursor.rgb()?,
            priority: i32::from_le_bytes(cursor.take()?),
            fade_distance: f32::from_bits(cursor.u32()?),
        };
        bounds.validate()?;
        let size = cursor.u32()?;
        let count = cube_texels(size)?;
        total = checked_probe_total(total, count)?;
        probes.push(ReflectionProbe {
            bounds,
            size,
            texels: cursor.layers(count)?,
        });
    }
    cursor.finish(probes)
}

struct Encoder<W>(W);

impl<W: Write> Encoder<W> {
    fn u64s(&mut self, values: impl IntoIterator<Item = u64>) -> std::io::Result<()> {
        values
            .into_iter()
            .try_for_each(|value| self.0.write_all(&value.to_le_bytes()))
    }
    fn u32s(&mut self, values: impl IntoIterator<Item = u32>) -> std::io::Result<()> {
        values
            .into_iter()
            .try_for_each(|value| self.0.write_all(&value.to_le_bytes()))
    }
    fn floats(&mut self, values: impl IntoIterator<Item = f32>) -> std::io::Result<()> {
        self.u32s(values.into_iter().map(f32::to_bits))
    }
    fn rgb(&mut self, values: impl IntoIterator<Item = Vec3>) -> std::io::Result<()> {
        self.floats(values.into_iter().flat_map(|color| color.to_array()))
    }
}

struct Decoder<'a>(&'a [u8]);

impl Decoder<'_> {
    fn ensure(&self, n: usize) -> Result<(), BakedError> {
        if self.0.len() < n {
            return Err(BakedError::Invalid("truncated sidecar section"));
        }
        Ok(())
    }
    fn take<const N: usize>(&mut self) -> Result<[u8; N], BakedError> {
        let (head, rest) = self
            .0
            .split_first_chunk()
            .ok_or(BakedError::Invalid("truncated sidecar field"))?;
        self.0 = rest;
        Ok(*head)
    }
    fn u32(&mut self) -> Result<u32, BakedError> {
        Ok(u32::from_le_bytes(self.take()?))
    }
    fn u64(&mut self) -> Result<u64, BakedError> {
        Ok(u64::from_le_bytes(self.take()?))
    }
    fn u32s<const N: usize>(&mut self) -> Result<[u32; N], BakedError> {
        let mut words = [0; N];
        for word in &mut words {
            *word = self.u32()?;
        }
        Ok(words)
    }
    fn floats<const N: usize>(&mut self) -> Result<[f32; N], BakedError> {
        Ok(self.u32s::<N>()?.map(f32::from_bits))
    }
    fn rgb(&mut self) -> Result<Vec3, BakedError> {
        Ok(Vec3::from_array(self.floats()?))
    }
    fn layers(&mut self, count: usize) -> Result<AtlasLayers, BakedError> {
        self.ensure(count * 3 * RGB_BYTES)?;
        let mut layer = || {
            (0..count)
                .map(|_| self.rgb())
                .collect::<Result<Vec<_>, _>>()
        };
        Ok([layer()?, layer()?, layer()?])
    }
    fn flag(&mut self) -> Result<bool, BakedError> {
        match self.u32()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(BakedError::Invalid("sidecar presence flag")),
        }
    }
    fn count(&mut self, max: usize, name: &'static str) -> Result<usize, BakedError> {
        let count = self.u32()? as usize;
        if count > max {
            return Err(BakedError::Limit(name));
        }
        Ok(count)
    }
    fn finish<T>(self, result: T) -> Result<T, BakedError> {
        if !self.0.is_empty() {
            return Err(BakedError::Invalid("trailing section data"));
        }
        Ok(result)
    }
}
