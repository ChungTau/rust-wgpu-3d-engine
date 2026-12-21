use std::sync::Arc;

use engine_core::glam::{Mat4, Vec3};
use engine_core::{Aabb, ModelData, ModelPrimitive, PrimitiveTopology};

use crate::streaming::manifest::wire::{Reader, Writer, count, reserve};
use crate::streaming::manifest::{AssetKey, Error, Geometry, Limits};

use super::super::super::valid_bounds;
use super::{CityGroup, CityOptions, CityPlacement, CityPlan, Fingerprint, group_bytes};

const MAGIC: &[u8; 8] = b"W3DCITY\0";
const GROUP_BYTES: usize = 48;
const MAX_GROUPS: u32 = 131_072;

impl CityPlan {
    /// Encode a versioned optional sidecar with ordinary cooked mesh records.
    /// The host should publish this beside the matching source pack.
    pub fn encode(&self, limits: Limits) -> Result<Vec<u8>, Error> {
        let max = self.options.max_bytes.min(limits.max_geometry_bytes);
        let mut model = ModelData::default();
        let mut writer = Writer::new(MAGIC, max)?;
        writer.u64(self.asset.asset)?;
        writer.u64(self.asset.revision)?;
        writer.u64(self.fingerprint)?;
        writer.f32(self.options.cell_size)?;
        writer.u32(self.options.max_group_elements)?;
        writer.u32(count(self.groups.len(), MAX_GROUPS, "city groups")?)?;
        model.primitives = reserve(self.groups.len() * 2)?;
        for group in &self.groups {
            writer.floats(group.origin.to_array())?;
            writer.floats(group.bounds.min.to_array())?;
            writer.floats(group.bounds.max.to_array())?;
            writer.f32(group.distance)?;
            writer.u32(count(
                group.sources.len(),
                limits.max_primitives,
                "city group sources",
            )?)?;
            for source in &group.sources {
                writer.u32(source.node)?;
                writer.u32(source.mesh)?;
            }
            for mesh in [&group.fine, &group.proxy] {
                model.primitives.push(ModelPrimitive {
                    mesh: Arc::clone(mesh),
                    transform: Mat4::IDENTITY,
                    material: None,
                    name: None,
                });
            }
        }
        let geometry = Geometry::from_model(&model, limits)?;
        let bytes = geometry.encode(self.asset, 0, limits)?;
        writer.u64(bytes.len() as u64)?;
        writer.put(&bytes)?;
        let checksum = checksum(&writer.bytes);
        writer.u64(checksum)?;
        Ok(writer.bytes)
    }

    /// Decode a bounded sidecar for the expected source pack revision.
    /// Validation failures leave source rendering available.
    pub fn decode(
        bytes: &[u8],
        asset: AssetKey,
        options: CityOptions,
        limits: Limits,
    ) -> Result<Self, Error> {
        let max = options.max_bytes.min(limits.max_geometry_bytes);
        if bytes.len() as u64 > max {
            return Err(Error::Limit("city sidecar bytes"));
        }
        let (bytes, check) = bytes
            .split_last_chunk::<8>()
            .ok_or(Error::Invalid("city checksum"))?;
        if checksum(bytes) != u64::from_le_bytes(*check) {
            return Err(Error::Invalid("city checksum"));
        }
        let mut reader = Reader::new(bytes, MAGIC, max)?;
        if reader.u64()? != asset.asset || reader.u64()? != asset.revision {
            return Err(Error::Invalid("city asset revision"));
        }
        let fingerprint = reader.u64()?;
        let cell_size = reader.f32()?;
        let max_group_elements = reader.u32()?;
        if !cell_size.is_finite()
            || cell_size <= 0.0
            || max_group_elements > options.max_group_elements
        {
            return Err(Error::Invalid("city sidecar options"));
        }
        let options = CityOptions {
            cell_size,
            max_group_elements,
            ..options
        };
        let count = reader.count(
            MAX_GROUPS.min(limits.max_primitives / 2),
            GROUP_BYTES,
            "city groups",
        )?;
        if count as u64 * 512 > options.max_bytes {
            return Err(Error::Limit("city groups"));
        }
        let mut rows = reserve(count)?;
        let mut seen = std::collections::HashSet::new();
        let mut previous = None;
        let mut retained = count as u64 * 512;
        for _ in 0..count {
            let origin = Vec3::from_array(reader.floats()?);
            let min = Vec3::from_array(reader.floats()?);
            let max = Vec3::from_array(reader.floats()?);
            let bounds = Aabb::new(min, max);
            let distance = reader.f32()?;
            let len = reader.count(limits.max_primitives, 8, "city sources")?;
            if len < 2
                || !origin.is_finite()
                || !valid_bounds(bounds)
                || !distance.is_finite()
                || distance <= 0.0
            {
                return Err(Error::Invalid("city group metadata"));
            }
            retained = retained
                .checked_add(len as u64 * 64)
                .filter(|&n| n <= options.max_bytes)
                .ok_or(Error::Limit("city source remap bytes"))?;
            let mut sources = reserve::<CityPlacement>(len)?;
            for _ in 0..len {
                let node = reader.u32()?;
                let mesh = reader.u32()?;
                if node >= limits.max_primitives
                    || mesh >= limits.max_meshes
                    || sources.last().is_some_and(|source| source.node >= node)
                    || !seen.insert(node)
                {
                    return Err(Error::Invalid("city source ordering or identity"));
                }
                sources.push(CityPlacement { node, mesh });
            }
            if previous.is_some_and(|first| first >= sources[0].node) {
                return Err(Error::Invalid("city group order"));
            }
            previous = Some(sources[0].node);
            rows.push((origin, bounds, distance, sources));
        }
        let len =
            usize::try_from(reader.u64()?).map_err(|_| Error::Limit("city geometry bytes"))?;
        let geometry = Geometry::decode(reader.take(len)?, asset, 0, limits)?;
        reader.finish()?;

        if geometry.primitives().len() != rows.len() * 2 {
            return Err(Error::Invalid("city geometry count"));
        }
        let mut groups = reserve(rows.len())?;
        for ((origin, bounds, distance, sources), [fine, proxy]) in rows
            .into_iter()
            .zip(geometry.primitives().as_chunks::<2>().0)
        {
            if [fine, proxy].into_iter().any(|row| {
                row.material.is_some() || row.name.is_some() || row.transform != Mat4::IDENTITY
            }) {
                return Err(Error::Invalid("city geometry placement"));
            }
            let fine = Arc::clone(&geometry.meshes()[fine.mesh as usize]);
            let proxy = Arc::clone(&geometry.meshes()[proxy.mesh as usize]);
            if fine.layout != proxy.layout
                || fine.bounds() != proxy.bounds()
                || fine.vertex_count > options.max_group_elements
                || fine.triangle_count() > options.max_group_elements as usize
                || proxy.vertex_count > fine.vertex_count
                || proxy.triangle_count() > fine.triangle_count()
                || fine.topology != PrimitiveTopology::TriangleList
                || proxy.topology != PrimitiveTopology::TriangleList
            {
                return Err(Error::Invalid("city mesh shape"));
            }
            let group = CityGroup {
                sources,
                origin,
                bounds,
                fine,
                proxy,
                distance,
            };
            retained = retained
                .checked_add(group_bytes(&group))
                .filter(|&n| n <= options.max_bytes)
                .ok_or(Error::Limit("city mesh bytes"))?;
            groups.push(group);
        }
        Ok(Self {
            asset,
            options,
            fingerprint,
            groups,
        })
    }
}

fn checksum(bytes: &[u8]) -> u64 {
    let mut fingerprint = Fingerprint::new();
    fingerprint.bytes(bytes.iter().copied());
    fingerprint.0
}
