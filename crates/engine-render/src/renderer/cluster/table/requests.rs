//! Typed cold destinations and exact provenance for an asynchronous report.

use super::*;
use crate::scene::cooked::CookedMaterialKind;
use crate::streaming::cluster::{GeometryHint, TargetHint};

#[derive(Clone, Copy)]
pub(in crate::renderer::cluster) enum FeedbackProjection {
    Geometry { error: f32, prior_refine: bool },
    Mip { dimensions: [u32; 2], uv: [f32; 2] },
}

pub(in crate::renderer::cluster) struct FeedbackRow {
    pub(in crate::renderer::cluster) placement: u32,
    pub(in crate::renderer::cluster) bounds: Aabb,
    pub(in crate::renderer::cluster) cull: bool,
    pub(in crate::renderer::cluster) requests: Range<u32>,
    pub(in crate::renderer::cluster) projection: FeedbackProjection,
}

pub(in crate::renderer::cluster) struct FeedbackRows {
    pub(in crate::renderer::cluster) rows: Vec<FeedbackRow>,
    pub(in crate::renderer::cluster) bits: Vec<u32>,
    pub(in crate::renderer::cluster) dictionary: Arc<RequestDictionary>,
    _charge: TableCharge,
}

pub(crate) struct RequestDictionary {
    stamp: FrameStamp,
    entries: Vec<DictionaryEntry>,
    origins: Vec<Origin>,
    parents: Vec<ParentPage>,
    _charge: TableCharge,
}

struct DictionaryEntry {
    target: TargetHint,
    origins: Range<usize>,
}

#[derive(Clone)]
struct Origin {
    placement: PlacementKey,
    ordinal: u32,
    material: MaterialHandle,
    revision: u64,
    binding_revision: u64,
    proof: RequestProof,
}

#[derive(Clone)]
enum RequestProof {
    Geometry(Range<usize>),
    Texture { slot: u8, texture: TextureSample },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ParentPage {
    cut_page: u32,
    key: ResourceKey,
    intent: u64,
    allocation: AllocationId,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Destination {
    Geometry(MeshHandle, u64, u64, u32, u32, ResourceKey, u64),
    Mip(
        TextureHandle,
        u64,
        u64,
        AllocationId,
        u64,
        u32,
        u32,
        ResourceKey,
        u64,
    ),
}

impl Destination {
    fn new(target: TargetHint) -> Self {
        match target {
            TargetHint::Geometry(hint) => Self::Geometry(
                hint.mesh,
                hint.binding,
                hint.revision,
                hint.parent,
                hint.child,
                hint.key,
                hint.stored,
            ),
            TargetHint::Mip(hint) => Self::Mip(
                hint.texture,
                hint.binding,
                hint.revision,
                hint.allocation,
                hint.view_epoch,
                hint.source_base,
                hint.next_base,
                hint.key,
                hint.stored,
            ),
        }
    }
}

impl RequestDictionary {
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn target(&self, bit: u32) -> Option<TargetHint> {
        self.entries.get(bit as usize).map(|entry| entry.target)
    }

    pub(crate) fn stamp(&self) -> FrameStamp {
        self.stamp
    }

    /// A newer accepted recording of identical view inputs can use the same
    /// report. Own frame and attempt authentication happens on delivery.
    pub(crate) fn matches_stamp(&self, mut live: FrameStamp) -> bool {
        if self.stamp.frame.owner != live.frame.owner
            || self.stamp.frame.device_generation != live.frame.device_generation
        {
            return false;
        }
        live.frame = self.stamp.frame;
        live.attempt = self.stamp.attempt;
        self.stamp == live
    }

    /// The renderer also compares the accepted view stamp before offering a
    /// hint. Here all identities are resolved through the live resource owners.
    pub(crate) fn live_target(
        &self,
        bit: u32,
        scene: &Scene,
        geometry: &GeometryRuntime,
        textures: &TextureRuntime,
    ) -> Option<TargetHint> {
        if scene.id() != self.stamp.scene
            || scene.revision() != self.stamp.revision
            || scene.population_revision() != Some(self.stamp.population_revision)
            || geometry.cut().epoch() != self.stamp.cut
        {
            return None;
        }
        let entry = self.entries.get(bit as usize)?;
        let origins = self.origins.get(entry.origins.clone())?;
        let valid_origin = origins.iter().any(|source| {
            scene.placement_key(source.placement.node(), source.ordinal) == Some(source.placement)
                && scene
                    .node(source.placement.node())
                    .is_some_and(|node| node.visible && node.material == source.material)
                && scene
                    .materials
                    .get(source.material.index(), source.material.generation())
                    .is_some_and(|material| {
                        material.revision == source.revision
                            && material.binding_revision == source.binding_revision
                    })
                && match (&source.proof, entry.target) {
                    (RequestProof::Geometry(expected), TargetHint::Geometry(target)) => self
                        .parents
                        .get(expected.clone())
                        .is_some_and(|expected| same_parent(geometry.cut(), target, expected)),
                    (RequestProof::Texture { slot, texture }, TargetHint::Mip(target)) => {
                        current_texture(scene, textures, source.material, *slot as usize, *texture)
                            && texture.handle == target.texture
                    }
                    _ => false,
                }
        });
        if !valid_origin {
            return None;
        }
        let wanted = Destination::new(entry.target);
        match entry.target {
            TargetHint::Geometry(target) => {
                let mut present = false;
                geometry
                    .visit_frontier(target.mesh, self.stamp.cut, target.parent, &mut |hint| {
                        present = Destination::new(TargetHint::Geometry(hint)) == wanted
                            && hint.parent_bounds == target.parent_bounds
                            && hint.child_bounds == target.child_bounds
                            && hint.error.to_bits() == target.error.to_bits()
                            && hint.has_split_below == target.has_split_below;
                        !present
                    })
                    .ok()?;
                present.then_some(entry.target)
            }
            TargetHint::Mip(target) => textures
                .cluster_mip(target.texture, target.allocation, target.view_epoch)
                .filter(|candidate| candidate.dimensions == target.dimensions)
                .map(TargetHint::Mip)
                .filter(|candidate| Destination::new(*candidate) == wanted),
        }
    }
}

fn same_parent(cut: &ResidentCut, target: GeometryHint, expected: &[ParentPage]) -> bool {
    let Some((first_page, mesh)) = cut.draw_pages(target.mesh) else {
        return false;
    };
    let Some(first) = expected
        .first()
        .and_then(|first| (first.cut_page as usize).checked_sub(first_page))
    else {
        return false;
    };
    let Some(end) = first.checked_add(expected.len()) else {
        return false;
    };
    let Some(actual) = mesh.get(first..end) else {
        return false;
    };
    if first
        .checked_sub(1)
        .and_then(|before| mesh.get(before))
        .is_some_and(|page| page.node == target.parent)
        || mesh.get(end).is_some_and(|page| page.node == target.parent)
    {
        return false;
    }
    for (offset, (page, proof)) in actual.iter().zip(expected).enumerate() {
        let intent = page.candidate.intent();
        let bound = intent.target();
        if proof.cut_page as usize != first_page + first + offset
            || page.node != target.parent
            || !intent.current()
            || bound.binding_epoch != target.binding
            || bound.logical_revision != target.revision
            || bound.slot != target.mesh.index()
            || bound.generation != target.mesh.generation()
            || intent.key() != proof.key
            || intent.epoch() != proof.intent
            || page.candidate.lease().id() != proof.allocation
        {
            return false;
        }
    }
    true
}

fn current_texture(
    scene: &Scene,
    textures: &TextureRuntime,
    material: MaterialHandle,
    slot: usize,
    expected: TextureSample,
) -> bool {
    let Some(binding) = scene.cooked_material(material) else {
        return false;
    };
    let authored = match binding.kind {
        CookedMaterialKind::Pbr(pbr) => pbr.get(slot).copied().flatten(),
        CookedMaterialKind::Preview(preview) => (slot == 0).then_some(preview),
    };
    authored.is_some_and(|authored| {
        authored.sampler == expected.sampler
            && scene.resolve(authored.texture).ok() == Some(expected.handle)
    }) && textures.resident(expected.handle).is_some_and(|resident| {
        resident.lease.id() == expected.allocation
            && resident.lease.key() == expected.key
            && resident.lease.revision() == expected.revision
            && resident.epoch == expected.view_epoch
            && resident.intent.current()
            && resident.intent.key().key.part == expected.base
            && resident.intent.dimensions() == expected.dimensions
            && resident.intent.encoding().validate_native().ok() == Some(expected.encoding)
    })
}

#[derive(Clone, Copy)]
struct RawRequest {
    target: TargetHint,
    row: u32,
}

struct Capture {
    rows: Vec<FeedbackRow>,
    provenance: Vec<Origin>,
    parents: Vec<ParentPage>,
    raw: Vec<RawRequest>,
    max_rows: usize,
    max_refs: usize,
    work: u32,
}

pub(super) fn bytes(rows: usize, refs: usize, keys: usize) -> Result<u64, ClusterReason> {
    sum([
        charged_arc::<RequestDictionary>(),
        array_bytes::<FeedbackRow>(rows)?,
        array_bytes::<Origin>(rows)?,
        array_bytes::<Origin>(refs)?,
        array_bytes::<ParentPage>(refs)?,
        array_bytes::<DictionaryEntry>(keys)?,
        array_bytes::<RawRequest>(refs)?,
        array_bytes::<(u32, u32)>(refs)?,
        array_bytes::<u32>(refs)?,
    ])
}

pub(super) fn build(
    input: &TableInput<'_>,
    table: &ClusterTable,
    cost: TableCost,
    charge: &mut TableCharge,
) -> Result<Option<FeedbackRows>, ClusterReason> {
    let max_rows = cost.max_feedback_rows as usize;
    let max_refs = cost.max_request_refs;
    let mut capture = Capture {
        rows: vector(max_rows)?,
        provenance: vector(max_rows)?,
        parents: vector(max_refs)?,
        raw: vector(max_refs)?,
        max_rows,
        max_refs,
        work: (max_refs as u32)
            .checked_mul(8)
            .ok_or(ClusterReason::Limit)?,
    };
    capture.geometry(input, table)?;
    capture.mips(input, table)?;
    if capture.raw.is_empty() {
        return Ok(None);
    }

    let Assignments {
        entries,
        origins,
        bits: mut assignment,
    } = assign_bits(
        capture.raw,
        &capture.provenance,
        cost.max_request_keys as usize,
    )?;

    assignment.sort_unstable();
    let mut bits = vector(assignment.len())?;
    for group in assignment.chunk_by(|a, b| a.0 == b.0) {
        let start = bits.len() as u32;
        bits.extend(group.iter().map(|&(_, bit)| bit));
        capture.rows[group[0].0 as usize].requests = start..bits.len() as u32;
    }

    let dictionary_bytes = sum([
        charged_arc::<RequestDictionary>(),
        array_bytes::<DictionaryEntry>(entries.capacity())?,
        array_bytes::<ParentPage>(capture.parents.capacity())?,
        array_bytes::<Origin>(origins.capacity())?,
    ])?;
    let row_bytes = sum([
        array_bytes::<FeedbackRow>(capture.rows.capacity())?,
        array_bytes::<u32>(bits.capacity())?,
    ])?;
    Ok(Some(FeedbackRows {
        rows: capture.rows,
        bits,
        dictionary: Arc::new(RequestDictionary {
            stamp: input.stamp,
            entries,
            origins,
            parents: capture.parents,
            _charge: charge
                .split(dictionary_bytes)
                .map_err(|_| ClusterReason::Budget)?,
        }),
        _charge: charge.split(row_bytes).map_err(|_| ClusterReason::Budget)?,
    }))
}

struct Assignments {
    entries: Vec<DictionaryEntry>,
    origins: Vec<Origin>,
    bits: Vec<(u32, u32)>,
}

fn assign_bits(
    mut raw: Vec<RawRequest>,
    provenance: &[Origin],
    max_keys: usize,
) -> Result<Assignments, ClusterReason> {
    let mut entries: Vec<DictionaryEntry> = vector(max_keys)?;
    let mut origins = vector(raw.len())?;
    let mut assignment = vector(raw.len())?;
    raw.sort_unstable_by_key(|reference| (Destination::new(reference.target), reference.row));
    raw.dedup_by_key(|reference| (Destination::new(reference.target), reference.row));
    for group in raw.chunk_by(|a, b| Destination::new(a.target) == Destination::new(b.target)) {
        if entries.len() == max_keys {
            return Err(ClusterReason::Limit);
        }
        let bit = entries.len() as u32;
        let start = origins.len();
        for reference in group {
            assignment.push((reference.row, bit));
            origins.push(provenance[reference.row as usize].clone());
        }
        entries.push(DictionaryEntry {
            target: group[0].target,
            origins: start..origins.len(),
        });
    }

    Ok(Assignments {
        entries,
        origins,
        bits: assignment,
    })
}

impl Capture {
    fn geometry(
        &mut self,
        input: &TableInput<'_>,
        table: &ClusterTable,
    ) -> Result<(), ClusterReason> {
        for group in table.runs.chunk_by(|a, b| {
            a.placement == b.placement
                && table.pages[a.page as usize].node == table.pages[b.page as usize].node
                && table.pages[a.page as usize].mesh == table.pages[b.page as usize].mesh
        }) {
            let first = &group[0];
            let page = &table.pages[first.page as usize];
            let row = self.rows.len() as u32;
            let before = self.raw.len();
            let (raw, work) = (&mut self.raw, &mut self.work);
            let mut overflow = false;
            input
                .geometry
                .visit_frontier_bounded(page.mesh, input.stamp.cut, page.node, work, &mut |hint| {
                    if raw.len() >= self.max_refs {
                        overflow = true;
                        return false;
                    }
                    raw.push(RawRequest {
                        target: TargetHint::Geometry(hint),
                        row,
                    });
                    true
                })
                .map_err(|_| ClusterReason::Limit)?;
            if overflow {
                return Err(ClusterReason::Limit);
            }
            let Some(new) = self.raw.get(before) else {
                continue;
            };
            let TargetHint::Geometry(hint) = new.target else {
                return Err(ClusterReason::StaleInput);
            };
            let parents = self.parents.len();
            if parents
                .checked_add(group.len())
                .is_none_or(|end| end > self.max_refs)
            {
                return Err(ClusterReason::Limit);
            }
            self.parents.extend(group.iter().map(|run| {
                let page = &table.pages[run.page as usize];
                ParentPage {
                    cut_page: page.cut_page,
                    key: page.key,
                    intent: page.intent_epoch,
                    allocation: page.allocation,
                }
            }));
            self.add_row(
                table,
                first.placement,
                hint.parent_bounds,
                FeedbackProjection::Geometry {
                    error: hint.error,
                    prior_refine: hint.prior_refine,
                },
                RequestProof::Geometry(parents..self.parents.len()),
            )?;
        }
        Ok(())
    }

    fn mips(&mut self, input: &TableInput<'_>, table: &ClusterTable) -> Result<(), ClusterReason> {
        for runs in table.runs.chunk_by(|a, b| a.placement == b.placement) {
            let first = &runs[0];
            let placement = &table.placements[first.placement as usize];
            let page = &table.pages[first.page as usize];
            let Some(uv) = page.mesh_uv else { continue };
            for (slot, texture) in table.materials[placement.material as usize]
                .textures
                .iter()
                .enumerate()
            {
                let Some(texture) = texture else { continue };
                let Some(hint) = input
                    .textures
                    .cluster_mip(texture.handle, texture.allocation, texture.view_epoch)
                    .filter(|hint| {
                        hint.revision == texture.revision && hint.source_base == texture.base
                    })
                else {
                    continue;
                };
                if self.raw.len() == self.max_refs {
                    return Err(ClusterReason::Limit);
                }
                let row = self.rows.len() as u32;
                self.raw.push(RawRequest {
                    target: TargetHint::Mip(hint),
                    row,
                });
                self.add_row(
                    table,
                    first.placement,
                    page.mesh_bounds,
                    FeedbackProjection::Mip {
                        dimensions: hint.dimensions,
                        uv,
                    },
                    RequestProof::Texture {
                        slot: slot as u8,
                        texture: *texture,
                    },
                )?;
            }
        }
        Ok(())
    }

    fn add_row(
        &mut self,
        table: &ClusterTable,
        placement: u32,
        bounds: Aabb,
        projection: FeedbackProjection,
        proof: RequestProof,
    ) -> Result<(), ClusterReason> {
        if self.rows.len() == self.max_rows {
            return Err(ClusterReason::Limit);
        }
        let sample = &table.placements[placement as usize];
        let material = &table.materials[sample.material as usize];
        self.rows.push(FeedbackRow {
            placement,
            bounds,
            cull: sample.cull,
            requests: 0..0,
            projection,
        });
        self.provenance.push(Origin {
            placement: sample.key,
            ordinal: sample.ordinal,
            material: material.handle,
            revision: material.revision,
            binding_revision: material.binding_revision,
            proof,
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        NodeHandle,
        streaming::{Key, SourceId},
    };

    fn hint(key: ResourceKey, binding: u64) -> TargetHint {
        TargetHint::Geometry(GeometryHint {
            mesh: MeshHandle::from_raw_parts(0, 1),
            binding,
            revision: 9,
            parent: 1,
            child: 2,
            key,
            stored: 64,
            parent_bounds: Aabb::EMPTY,
            child_bounds: Aabb::EMPTY,
            error: 1.0,
            has_split_below: true,
            prior_refine: false,
        })
    }

    type GeometryAssignments = Vec<(u64, u64, Vec<NodeHandle>)>;

    fn assigned(
        refs: &[(u32, TargetHint)],
        nodes: &[NodeHandle],
        limit: usize,
    ) -> Result<GeometryAssignments, ClusterReason> {
        let raw = refs
            .iter()
            .map(|(row, target)| RawRequest {
                target: *target,
                row: *row,
            })
            .collect();
        let origins: Vec<_> = nodes
            .iter()
            .map(|&node| Origin {
                placement: PlacementKey::anonymous(1, node, 0, 1),
                ordinal: 0,
                material: MaterialHandle::from_raw_parts(0, 1),
                revision: 1,
                binding_revision: 1,
                proof: RequestProof::Geometry(0..1),
            })
            .collect();
        let assignments = assign_bits(raw, &origins, limit)?;
        Ok(assignments
            .entries
            .iter()
            .map(|entry| {
                let TargetHint::Geometry(geometry) = entry.target else {
                    panic!()
                };
                let nodes = assignments.origins[entry.origins.clone()]
                    .iter()
                    .map(|origin| origin.placement.node())
                    .collect();
                (geometry.binding, geometry.key.source.version, nodes)
            })
            .collect())
    }

    #[test]
    fn typed_child_destinations_keep_distinct_binding_and_source_provenance() {
        let key = ResourceKey {
            source: SourceId {
                namespace: 2,
                version: 1,
            },
            key: Key {
                asset: 3,
                revision: 4,
                variant: 0,
                kind: 8,
                part: 5,
            },
        };
        let a = hint(key, 6);
        let b = hint(key, 7);
        let mut newer = key;
        newer.source.version += 1;
        let c = hint(newer, 6);
        let placed = [
            NodeHandle::from_raw_parts(0, 1),
            NodeHandle::from_raw_parts(1, 1),
        ];
        let refs = [(0, c), (0, a), (1, b), (1, a), (1, a)];
        assert_eq!(assigned(&refs, &placed, 2), Err(ClusterReason::Limit));
        assert_eq!(
            assigned(&refs, &placed, 3).unwrap(),
            [
                (6, 1, vec![placed[0], placed[1]]),
                (6, 2, vec![placed[0]]),
                (7, 1, vec![placed[1]]),
            ]
        );
    }
}
