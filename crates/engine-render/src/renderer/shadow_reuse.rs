//! Exact, bounded CPU records for reusing already submitted shadow depth.
//! The active shadow arrays are the only textures involved.

use std::ops::Range;

use engine_core::glam::Mat4;

use super::encode::mul_color;
use super::mirrors::{MaterialMirror, MeshMirror};
use crate::handle::{MaterialHandle, MeshHandle, NodeHandle};
use crate::scene::Node;
use crate::uniforms::{InstanceRecord, MAX_LOCAL_SHADOW_LAYERS, MAX_SHADOW_CASCADES};

const MAX_CASTERS: usize = 4096;
const MAX_INSTANCES: usize = 4096;
const MAX_LAYERS: usize = if MAX_LOCAL_SHADOW_LAYERS > MAX_SHADOW_CASCADES {
    MAX_LOCAL_SHADOW_LAYERS
} else {
    MAX_SHADOW_CASCADES
};

/// Why the last recording could or could not use submitted shadow layers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShadowReuseStatus {
    /// Full shadow rendering was requested.
    #[default]
    Disabled,
    /// The Engine can reuse independently validated layers.
    Ordered,
    /// The caller owns submission or defers recorded uploads.
    UnprovenSubmission,
    /// Application hooks could change rendering dependencies.
    CustomHooks,
    /// Streamed draws and texture pins require recording the complete shadow passes.
    Streaming,
    /// Retained CPU records are bypassed under resource pressure.
    ResourcePressure,
    /// Required identity or revision information is exhausted.
    UnknownRevision,
    /// The last frame was dropped or failed to record or submit.
    Unsubmitted,
}

/// What happened to one shadow array in the last recorded frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadowReuseLayers {
    /// Full shadow render passes actually recorded, including clears.
    pub recorded: u32,
    /// Active layers sampled from an earlier submitted frame.
    pub reused: u32,
    /// Recorded layers with a dependency the renderer could not track.
    pub untracked: u32,
    /// Recorded layers exceeding the CPU record limit.
    pub capacity: u32,
    /// A caller received commands that can still write this shadow array.
    /// Those layers redraw until the physical map is replaced.
    pub external_writes: bool,
}

/// Shadow reuse and pass counts, separate from render statistics and the ABI.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadowReuseReport {
    /// How this frame's recording path was classified.
    pub status: ShadowReuseStatus,
    /// Directional cascade activity.
    pub directional: ShadowReuseLayers,
    /// Local light faces and spot layer activity.
    pub local: ShadowReuseLayers,
    /// The Engine received positive native submission evidence for this frame.
    pub submitted: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct FrameStamp {
    pub(super) scene: u64,
    pub(super) target_size: [u32; 2],
    pub(super) reference_order: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Assignment {
    Cascade(u8),
    Local {
        slot: u32,
        generation: u32,
        face: u8,
        faces: u8,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Layer {
    assignment: Assignment,
    matrix: [u32; 16],
}

#[derive(Clone, PartialEq, Eq)]
struct MaterialKey {
    handle: MaterialHandle,
    revision: u64,
    binding: u64,
    deps: [u64; 8],
}

/// Only the depth pass's inputs. Off-layer casters and their record offsets
/// can change without changing the bytes read by this layer.
#[derive(Clone, PartialEq, Eq)]
struct CasterKey {
    node: NodeHandle,
    mesh: MeshHandle,
    mesh_revision: u64,
    vertex_revision: u64,
    pipeline: u32,
    mask: Option<MaterialKey>,
}

struct Caster {
    key: CasterKey,
    layers: u32,
    records: Range<usize>,
}

#[derive(Default)]
struct Snapshot {
    frame: Option<FrameStamp>,
    layers: [Option<Layer>; MAX_LAYERS],
    casters: Vec<Caster>,
    records: Vec<InstanceRecord>,
    untracked: u32,
    capacity: u32,
}

impl Snapshot {
    fn clear(&mut self) {
        self.frame = None;
        self.layers.fill(None);
        self.casters.clear();
        self.records.clear();
        self.untracked = 0;
        self.capacity = 0;
    }

    fn blocked(&self) -> u32 {
        self.untracked | self.capacity
    }

    fn equal_layer(&self, old: &Self, index: usize) -> bool {
        let bit = 1u32 << index;
        if self.layers[index].is_none()
            || self.layers[index] != old.layers[index]
            || (self.blocked() | old.blocked()) & bit != 0
        {
            return false;
        }
        let current = self
            .casters
            .iter()
            .filter(|caster| caster.layers & bit != 0);
        let old_casters = old.casters.iter().filter(|caster| caster.layers & bit != 0);
        current
            .map(|caster| {
                (
                    &caster.key,
                    bytemuck::cast_slice::<_, u8>(&self.records[caster.records.clone()]),
                )
            })
            .eq(old_casters.map(|caster| {
                (
                    &caster.key,
                    bytemuck::cast_slice::<_, u8>(&old.records[caster.records.clone()]),
                )
            }))
    }
}

fn reserve_bounded<T>(items: &mut Vec<T>, needed: usize, limit: usize) {
    if needed > items.capacity() {
        let capacity = needed.max(items.capacity().saturating_mul(2)).min(limit);
        items.reserve_exact(capacity - items.len());
    }
}

#[derive(Default)]
pub(super) struct MapReuse {
    submitted: Snapshot,
    pending: Snapshot,
    awaiting_submission: bool,
    reused: u32,
}

impl MapReuse {
    pub(super) fn begin(
        &mut self,
        frame: FrameStamp,
        matrices: impl IntoIterator<Item = Mat4>,
        assignments: impl IntoIterator<Item = Option<Assignment>>,
    ) {
        if self.awaiting_submission {
            self.submitted.clear();
        }
        self.pending.clear();
        self.awaiting_submission = true;
        self.reused = 0;
        self.pending.frame = Some(frame);
        for (index, (matrix, assignment)) in matrices
            .into_iter()
            .zip(assignments)
            .take(MAX_LAYERS)
            .enumerate()
        {
            if let Some(assignment) = assignment.filter(|_| matrix.is_finite()) {
                self.pending.layers[index] = Some(Layer {
                    assignment,
                    matrix: matrix.to_cols_array().map(f32::to_bits),
                });
            } else {
                self.pending.untracked |= 1 << index;
            }
        }
    }

    pub(super) fn untracked(&mut self, layers: u32) {
        self.pending.untracked |= layers;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn caster(
        &mut self,
        layers: u32,
        handle: NodeHandle,
        node: &Node,
        mesh: MeshHandle,
        mirrored_mesh: &MeshMirror,
        mask: Option<&MaterialMirror>,
        pipeline: u32,
    ) {
        let layers = layers & !self.pending.blocked();
        if layers == 0 {
            return;
        }
        let old = self.pending.records.len();
        let needed = old.saturating_add(node.instance_count());
        if self.pending.casters.len() == MAX_CASTERS || needed > MAX_INSTANCES {
            self.pending.capacity |= layers;
            return;
        }
        if mirrored_mesh.revision == u64::MAX
            || mirrored_mesh.vertex_revision == u64::MAX
            || mask.is_some_and(|mat| {
                mat.revision == u64::MAX
                    || mat.binding_revision == u64::MAX
                    || mat.deps.contains(&u64::MAX)
            })
        {
            self.untracked(layers);
            return;
        }
        reserve_bounded(&mut self.pending.records, needed, MAX_INSTANCES);
        match &node.instances {
            None => self
                .pending
                .records
                .push(InstanceRecord::new(&node.transform, node.tint)),
            Some(instances) => self
                .pending
                .records
                .extend(instances.iter().map(|instance| {
                    InstanceRecord::new(
                        &(node.transform * instance.transform),
                        mul_color(node.tint, instance.tint),
                    )
                })),
        }
        if self.pending.records[old..].iter().any(|record| {
            !record
                .model
                .iter()
                .flatten()
                .chain(&record.tint)
                .all(|value| value.is_finite())
        }) {
            self.pending.records.truncate(old);
            self.untracked(layers);
            return;
        }
        let key = CasterKey {
            node: handle,
            mesh,
            mesh_revision: mirrored_mesh.revision,
            vertex_revision: mirrored_mesh.vertex_revision,
            pipeline,
            mask: mask.map(|mat| MaterialKey {
                handle: node.material,
                revision: mat.revision,
                binding: mat.binding_revision,
                deps: mat.deps,
            }),
        };
        let caster_count = self.pending.casters.len() + 1;
        reserve_bounded(&mut self.pending.casters, caster_count, MAX_CASTERS);
        self.pending.casters.push(Caster {
            key,
            layers,
            records: old..needed,
        });
    }

    pub(super) fn select(&mut self, layers: usize) -> u32 {
        if self.pending.frame.is_some() && self.pending.frame == self.submitted.frame {
            for index in 0..layers.min(MAX_LAYERS) {
                if self.pending.equal_layer(&self.submitted, index) {
                    self.reused |= 1 << index;
                }
            }
        }
        self.reused
    }

    pub(super) fn report(&self, recorded: u32) -> ShadowReuseLayers {
        ShadowReuseLayers {
            recorded,
            reused: self.reused.count_ones(),
            untracked: self.pending.untracked.count_ones(),
            capacity: self.pending.capacity.count_ones(),
            external_writes: false,
        }
    }

    pub(super) fn reused(&self) -> u32 {
        self.reused
    }

    pub(super) fn confirm(&mut self) {
        if self.awaiting_submission {
            std::mem::swap(&mut self.pending, &mut self.submitted);
            self.pending.clear();
            self.awaiting_submission = false;
        }
    }

    pub(super) fn capacity(&self) -> usize {
        [&self.submitted, &self.pending]
            .iter()
            .map(|snapshot| snapshot.casters.capacity() + snapshot.records.capacity())
            .sum()
    }

    pub(super) fn inventory(&self, collector: &mut super::budget::Collector) {
        collector.cpu(std::mem::size_of::<Self>() as u64);
        for snapshot in [&self.submitted, &self.pending] {
            collector.vec(&snapshot.casters);
            collector.vec(&snapshot.records);
        }
    }
}

impl super::Renderer {
    /// Enables whole-layer shadow reuse for ordered Engine frames. Disabled
    /// by default. Uses the existing shadow arrays and a bounded CPU record
    /// per array. Raw encoding, hooks and streaming use full shadow passes.
    pub fn set_shadow_reuse(&mut self, enabled: bool) {
        if self.shadow_reuse_enabled != enabled {
            self.shadow_reuse_enabled = enabled;
            self.invalidate_shadow_reuse();
            self.shadow_reuse_report = ShadowReuseReport::default();
        }
    }

    /// The most recent shadow reuse decision and actual pass counts.
    pub fn shadow_reuse_report(&self) -> ShadowReuseReport {
        self.shadow_reuse_report
    }

    pub(super) fn shadow_frame_stamp(
        &mut self,
        scene: &crate::Scene,
        target_size: [u32; 2],
        access: crate::target::PoolAccess,
    ) -> Option<FrameStamp> {
        use crate::target::PoolAccess;

        let status = match access {
            _ if !self.shadow_reuse_enabled => ShadowReuseStatus::Disabled,
            PoolAccess::CustomHooks => ShadowReuseStatus::CustomHooks,
            PoolAccess::Unproven => ShadowReuseStatus::UnprovenSubmission,
            PoolAccess::Pressure => ShadowReuseStatus::ResourcePressure,
            PoolAccess::Ordered if self.streaming.is_some() => ShadowReuseStatus::Streaming,
            PoolAccess::Ordered if !self.deferred.is_empty() => {
                ShadowReuseStatus::UnprovenSubmission
            }
            PoolAccess::Ordered
                if scene.instance_data_revision().is_none()
                    || scene.revision() == u64::MAX
                    || scene.id() == u64::MAX
                    || self.next_epoch == u64::MAX =>
            {
                ShadowReuseStatus::UnknownRevision
            }
            PoolAccess::Ordered => ShadowReuseStatus::Ordered,
        };
        self.shadow_reuse_report = ShadowReuseReport {
            status,
            ..ShadowReuseReport::default()
        };
        (status == ShadowReuseStatus::Ordered).then(|| FrameStamp {
            scene: scene.id(),
            target_size,
            reference_order: crate::draw_list::reference(),
        })
    }

    pub(super) fn expose_recorded_shadow_maps(&mut self) {
        for (map, report) in [
            (
                &mut self.shadow_map,
                &mut self.shadow_reuse_report.directional,
            ),
            (
                &mut self.local_shadow_map,
                &mut self.shadow_reuse_report.local,
            ),
        ] {
            if report.recorded != 0
                && let Some(map) = map
            {
                map.expose_for_raw_commands();
                report.external_writes = true;
            }
        }
    }

    pub(super) fn invalidate_shadow_reuse(&mut self) {
        for map in [&mut self.shadow_map, &mut self.local_shadow_map]
            .into_iter()
            .flatten()
        {
            map.invalidate_reuse();
        }
    }

    pub(crate) fn abandon_shadow_frame(&mut self) {
        if self.shadow_reuse_enabled {
            self.invalidate_shadow_reuse();
            self.shadow_reuse_report.status = ShadowReuseStatus::Unsubmitted;
            self.shadow_reuse_report.submitted = false;
        }
    }

    pub(crate) fn shadow_frame_submitted(&mut self) {
        if self.shadow_reuse_enabled {
            for map in [&mut self.shadow_map, &mut self.local_shadow_map]
                .into_iter()
                .flatten()
            {
                map.confirm_reuse();
            }
            self.shadow_reuse_report.submitted = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoding_twice_without_confirming_does_not_seed_the_layer() {
        let mut reuse = MapReuse::default();
        let frame = FrameStamp {
            scene: 1,
            target_size: [50, 50],
            reference_order: false,
        };
        let begin = |map: &mut MapReuse| {
            map.begin(frame, [Mat4::IDENTITY], [Some(Assignment::Cascade(0))]);
        };
        begin(&mut reuse);
        assert_eq!(reuse.select(1), 0);
        begin(&mut reuse);
        assert_eq!(reuse.select(1), 0);
        reuse.confirm();
        begin(&mut reuse);
        assert_eq!(reuse.select(1), 1);
        // A hit also needs a positively submitted section. With no outcome,
        // the next begin discards the old ordered evidence.
        begin(&mut reuse);
        assert_eq!(reuse.select(1), 0);
    }
}
