//! Receipt capacity for the passes that will bind streamed material resources.

use std::cmp::Reverse;
use std::collections::BTreeMap;

use super::super::geometry::GeometryRead;
use super::{Recording, StagedUpload, UploadBinding};
use crate::streaming::session::{FrameUses, SessionError};
use crate::uniforms::{MAX_LOCAL_SHADOW_LAYERS, MAX_SHADOW_CASCADES};
use crate::{BufferHandle, MeshHandle, TextureHandle};

/// One selected allocation and whole sampled/storage range for each binding.
/// A replacement takes the same read positions as its preceding selection.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::renderer) enum BindingRead {
    Texture(TextureHandle),
    Buffer(BufferHandle),
}

const MATERIAL_PASS_COUNT: usize = 3;
const MAIN_DOMAIN_INDEX: usize = 2;
const MATERIAL_PASS_BITS: u64 = (1 << MATERIAL_PASS_COUNT) - 1;
const _: () = assert!(MATERIAL_PASS_COUNT + MAX_SHADOW_CASCADES + MAX_LOCAL_SHADOW_LAYERS <= 64);

#[derive(Clone, Copy)]
pub(in crate::renderer) enum DrawPass {
    DepthFirst,
    DepthSecond,
    Main,
    Shadow { layer: u32, local: bool },
}

impl DrawPass {
    fn bit(self) -> u64 {
        1 << match self {
            Self::DepthFirst => 0,
            Self::DepthSecond => 1,
            Self::Main => MAIN_DOMAIN_INDEX as u32,
            Self::Shadow { layer, local } => {
                MATERIAL_PASS_COUNT as u32 + layer + u32::from(local) * MAX_SHADOW_CASCADES as u32
            }
        }
    }
}

#[derive(Default)]
struct ReadPasses {
    selected: u64,
    potential: u64,
}

#[derive(Clone, Copy, Default)]
pub(in crate::renderer) struct ReadFootprint {
    passes: [usize; MATERIAL_PASS_COUNT],
    geometry_uses: [usize; MATERIAL_PASS_COUNT],
    shadow_material_domains: u64,
    shadow_material_uses: usize,
    shadow_geometry_domains: u64,
    shadow_geometry_uses: usize,
    readback: usize,
}

struct Footprint {
    passes: usize,
    uses: usize,
}

impl ReadFootprint {
    fn work(self) -> Footprint {
        let (passes, uses) = self.material_reads();
        Footprint {
            passes: passes.saturating_add(self.readback),
            uses: uses.saturating_add(self.readback),
        }
    }

    pub(in crate::renderer) fn material_reads(self) -> (usize, usize) {
        let mut passes =
            (self.shadow_material_domains | self.shadow_geometry_domains).count_ones() as usize;
        let mut uses = self
            .shadow_material_uses
            .saturating_add(self.shadow_geometry_uses);
        for (materials, geometry) in self.passes.into_iter().zip(self.geometry_uses) {
            passes = passes.saturating_add(usize::from(materials != 0 || geometry != 0));
            uses = uses.saturating_add(materials).saturating_add(geometry);
        }
        (passes, uses)
    }

    pub(in crate::renderer) fn with_environment(mut self, uses: usize) -> Self {
        self.passes[MAIN_DOMAIN_INDEX] = self.passes[MAIN_DOMAIN_INDEX].saturating_add(uses);
        self
    }

    pub(in crate::renderer::streaming) fn check(
        self,
        frame: &FrameUses,
        extra_passes: usize,
        extra_uses: usize,
    ) -> Result<(), SessionError> {
        let (passes, uses) = self.material_reads();
        frame.check_capacity(
            passes
                .saturating_add(self.readback)
                .saturating_add(extra_passes),
            uses.saturating_add(self.readback)
                .saturating_add(extra_uses),
        )
    }

    fn with_reads(mut self, passes: u64) -> Self {
        for (index, count) in self.passes.iter_mut().enumerate() {
            *count = count.saturating_add(usize::from(passes & (1 << index) != 0));
        }
        let shadow_domains = passes & !MATERIAL_PASS_BITS;
        self.shadow_material_domains |= shadow_domains;
        self.shadow_material_uses = self
            .shadow_material_uses
            .saturating_add(shadow_domains.count_ones() as usize);
        self
    }

    fn clear_material_draws(&mut self) {
        self.passes = [0; MATERIAL_PASS_COUNT];
        self.shadow_material_domains = 0;
        self.shadow_material_uses = 0;
    }

    fn material_domains(self) -> u64 {
        self.passes
            .into_iter()
            .enumerate()
            .fold(self.shadow_material_domains, |domains, (i, uses)| {
                domains | (u64::from(uses != 0) << i)
            })
    }
}

struct GeometryContribution {
    read: GeometryRead,
    domains: u64,
}

#[derive(Default)]
struct InstallationReads {
    mesh: Option<MeshHandle>,
    domains: u64,
    uses: usize,
}

pub(in crate::renderer) struct DrawReads {
    // At most one entry per live streaming binding, irrespective of draw count.
    bindings: BTreeMap<BindingRead, ReadPasses>,
    geometry: BTreeMap<MeshHandle, GeometryContribution>,
    footprint: ReadFootprint,
    environment: usize,
}

impl DrawReads {
    pub(in crate::renderer) fn new(environment: usize, readback: bool) -> Self {
        Self {
            bindings: BTreeMap::new(),
            geometry: BTreeMap::new(),
            footprint: ReadFootprint {
                passes: [0, 0, environment],
                readback: usize::from(readback),
                ..ReadFootprint::default()
            },
            environment,
        }
    }

    pub(in crate::renderer) fn note(&mut self, binding: BindingRead, pass: DrawPass, active: bool) {
        let entry = self.bindings.entry(binding).or_default();
        let bit = pass.bit();
        entry.potential |= bit;
        if active {
            self.footprint = self.footprint.with_reads(bit & !entry.selected);
            entry.selected |= bit;
        }
    }

    /// Adds each paged mesh once in a material pass, regardless of placements.
    pub(in crate::renderer) fn note_geometry(&mut self, pass: DrawPass, read: GeometryRead) {
        let domain = pass.bit();
        let index = domain.trailing_zeros() as usize;
        if self.note_geometry_domain(read, domain) {
            self.footprint.geometry_uses[index] =
                self.footprint.geometry_uses[index].saturating_add(read.ranges.saturating_mul(2));
        }
    }

    pub(in crate::renderer) fn has_geometry_shadow(
        &self,
        mesh: MeshHandle,
        layer: u32,
        local: bool,
    ) -> bool {
        self.geometry
            .get(&mesh)
            .is_some_and(|row| row.domains & (DrawPass::Shadow { layer, local }).bit() != 0)
    }

    pub(in crate::renderer) fn note_geometry_shadow(
        &mut self,
        layer: u32,
        local: bool,
        read: GeometryRead,
    ) {
        let domain = (DrawPass::Shadow { layer, local }).bit();
        if self.note_geometry_domain(read, domain) {
            self.footprint.shadow_geometry_domains |= domain;
            self.footprint.shadow_geometry_uses = self
                .footprint
                .shadow_geometry_uses
                .saturating_add(read.ranges.saturating_mul(2));
        }
    }

    fn note_geometry_domain(&mut self, read: GeometryRead, domain: u64) -> bool {
        let entry = self
            .geometry
            .entry(read.mesh)
            .or_insert(GeometryContribution { read, domains: 0 });
        let new = entry.domains & domain == 0;
        entry.domains |= domain;
        new
    }

    pub(in crate::renderer) fn geometry_contributors(
        &self,
    ) -> impl Iterator<Item = MeshHandle> + '_ {
        self.geometry.keys().copied()
    }

    fn installations(&self) -> BTreeMap<u64, InstallationReads> {
        let mut installs = BTreeMap::<u64, InstallationReads>::new();
        for row in self.geometry.values() {
            let install = installs.entry(row.read.binding).or_default();
            install.mesh.get_or_insert(row.read.mesh);
            install.domains |= row.domains;
            install.uses = install.uses.saturating_add(
                row.read
                    .ranges
                    .saturating_mul(2)
                    .saturating_mul(row.domains.count_ones() as usize),
            );
        }
        installs
    }

    pub(in crate::renderer) fn geometry_progress(&self) -> (usize, usize) {
        let uses = self
            .footprint
            .geometry_uses
            .into_iter()
            .fold(self.footprint.shadow_geometry_uses, usize::saturating_add);
        (uses, self.installations().len())
    }

    pub(in crate::renderer::streaming) fn detail_relief(
        &self,
        frame: &FrameUses,
        mut roots: impl FnMut(MeshHandle) -> Option<usize>,
    ) -> Vec<MeshHandle> {
        let (work, _) = self.empty_frame_work(frame);
        if frame.fits_empty(0, work.uses) {
            return Vec::new();
        }
        let mut contributing = Vec::new();
        let mut sufficient = None;
        for row in self.geometry.values() {
            let Some(roots) = roots(row.read.mesh) else {
                continue;
            };
            if roots >= row.read.ranges {
                continue;
            }
            let savings = (row.read.ranges - roots)
                .saturating_mul(2)
                .saturating_mul(row.domains.count_ones() as usize);
            if frame.fits_empty(work.passes, work.uses.saturating_sub(savings))
                && sufficient.is_none_or(|(prior, _)| savings > prior)
            {
                sufficient = Some((savings, row.read.mesh));
            }
            contributing.push(row.read.mesh);
        }
        if let Some((_, mesh)) = sufficient {
            contributing.clear();
            contributing.push(mesh);
        }
        contributing
    }

    pub(in crate::renderer::streaming) fn suppression_victim(
        &self,
        frame: &FrameUses,
    ) -> Option<MeshHandle> {
        let (work, material_domains) = self.empty_frame_work(frame);
        let needs_passes = !frame.fits_empty(work.passes, 0);
        let installs = self.installations();
        let mut used_by_one = 0_u64;
        let mut shared_domains = material_domains;
        for install in installs.values() {
            shared_domains |= used_by_one & install.domains;
            used_by_one |= install.domains;
        }
        installs
            .into_iter()
            .filter_map(|(binding, install)| {
                let passes = (install.domains & !shared_domains).count_ones() as usize;
                let uses = install.uses;
                let fits = frame.fits_empty(
                    work.passes.saturating_sub(passes),
                    work.uses.saturating_sub(uses),
                );
                let (priority, secondary) = if needs_passes {
                    (passes, uses)
                } else {
                    (uses, passes)
                };
                Some(((fits, priority, secondary, Reverse(binding)), install.mesh?))
            })
            .max_by_key(|(score, _)| *score)
            .map(|(_, mesh)| mesh)
    }

    pub(in crate::renderer::streaming) fn geometry_fits_empty(&self, frame: &FrameUses) -> bool {
        let (work, _) = self.empty_frame_work(frame);
        frame.fits_empty(work.passes, work.uses)
    }

    fn empty_frame_work(&self, frame: &FrameUses) -> (Footprint, u64) {
        let mut baseline = self.footprint;
        baseline.shadow_geometry_domains = 0;
        baseline.shadow_geometry_uses = 0;
        baseline.geometry_uses = [0; MATERIAL_PASS_COUNT];
        let baseline = baseline.work();
        if frame.fits_empty(baseline.passes, baseline.uses) {
            return (self.footprint.work(), self.footprint.material_domains());
        }

        // Existing material-only admission can select frame-local fallback bindings.
        let mut geometry = self.footprint;
        geometry.clear_material_draws();
        (geometry.work(), 0)
    }

    pub(in crate::renderer) fn material_footprint(&self) -> ReadFootprint {
        let mut result = self.footprint;
        result.passes[MAIN_DOMAIN_INDEX] -= self.environment;
        result
    }

    /// Cap frame-local selections. Published leases stay available for
    /// later views, and a carried upload still needs its write.
    pub(in crate::renderer::streaming) fn fit_baseline(
        &mut self,
        recording: &mut Recording,
    ) -> Result<bool, SessionError> {
        match self.check(recording) {
            Ok(()) => return Ok(false),
            Err(SessionError::Capacity) => {}
            Err(error) => return Err(error),
        }
        self.footprint.clear_material_draws();
        self.footprint.passes[MAIN_DOMAIN_INDEX] = self.environment;
        self.check(recording)?;
        for (&binding, reads) in &mut self.bindings {
            let chosen = self.footprint.with_reads(reads.selected);
            match chosen.check(&recording.frame, 0, 0) {
                Ok(()) => self.footprint = chosen,
                Err(SessionError::Capacity) => {
                    recording.hide_read(binding);
                    reads.selected = 0;
                }
                Err(error) => return Err(error),
            }
        }
        Ok(true)
    }

    pub(in crate::renderer::streaming) fn check(
        &self,
        recording: &Recording,
    ) -> Result<(), SessionError> {
        self.footprint.check(&recording.frame, 0, 0)
    }

    pub(in crate::renderer::streaming) fn write_fits_empty(&self, frame: &FrameUses) -> bool {
        let work = self.footprint.work();
        frame.fits_empty(work.passes.saturating_add(1), work.uses.saturating_add(1))
    }

    pub(in crate::renderer::streaming) fn check_write(
        &self,
        recording: &Recording,
    ) -> Result<(), SessionError> {
        self.footprint.check(
            &recording.frame,
            usize::from(recording.upload_pass.is_none()),
            1,
        )
    }

    pub(super) fn candidate_with_uses(
        &self,
        recording: &Recording,
        binding: BindingRead,
        upload_uses: usize,
    ) -> Result<Option<Selection>, SessionError> {
        let extra_pass = usize::from(recording.upload_pass.is_none());
        let footprint = self.bindings.get(&binding).map_or(self.footprint, |reads| {
            self.footprint.with_reads(reads.potential & !reads.selected)
        });
        match footprint.check(&recording.frame, extra_pass, upload_uses) {
            Ok(()) => Ok(Some(Selection::Draw)),
            Err(SessionError::Capacity) => {
                match self
                    .footprint
                    .check(&recording.frame, extra_pass, upload_uses)
                {
                    Ok(()) => Ok(Some(Selection::UploadOnly)),
                    Err(SessionError::Capacity) => Ok(None),
                    Err(error) => Err(error),
                }
            }
            Err(error) => Err(error),
        }
    }

    pub(super) fn accept(&mut self, binding: BindingRead, selection: Selection) {
        if selection.draws()
            && let Some(reads) = self.bindings.get_mut(&binding)
        {
            self.footprint = self.footprint.with_reads(reads.potential & !reads.selected);
            reads.selected = reads.potential;
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Selection {
    Draw,
    UploadOnly,
}

impl Selection {
    pub(super) fn draws(self) -> bool {
        matches!(self, Self::Draw)
    }
}

impl Recording {
    fn hide_read(&mut self, binding: BindingRead) {
        match binding {
            BindingRead::Texture(handle) => {
                self.textures.remove(&handle);
            }
            BindingRead::Buffer(handle) => {
                self.selected.remove(&handle);
            }
        }
        for StagedUpload {
            binding: upload,
            draw,
            ..
        } in &mut self.uploads
        {
            let uploaded = match upload {
                UploadBinding::Texture(texture) => {
                    BindingRead::Texture(super::super::texture_handle(&texture.intent))
                }
                UploadBinding::Buffer(buffer) => BindingRead::Buffer(buffer.handle()),
                UploadBinding::BakeUniform(_)
                | UploadBinding::ClusterInput(_)
                | UploadBinding::Geometry { .. } => continue,
            };
            if uploaded == binding {
                *draw = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(
        max_passes: usize,
        max_uses: usize,
    ) -> (
        crate::streaming::session::Retirement,
        FrameUses,
        crate::streaming::StreamHub,
    ) {
        use crate::streaming::session::{SessionLimits, StreamSession};
        use crate::streaming::{Budget, Cost, StreamHub, StreamLimits};
        let cost = Cost {
            cpu: 32 << 20,
            gpu: 4096,
            staging: 4096,
            slots: 64,
        };
        let hub = StreamHub::new(Budget::new(cost), StreamLimits::default()).unwrap();
        let consumer = hub.subscribe(std::sync::Arc::new(|| {})).unwrap();
        let mut session = StreamSession::new(
            consumer,
            Budget::new(cost),
            SessionLimits {
                max_passes,
                max_uses,
                ..SessionLimits::default()
            },
        )
        .unwrap();
        let retirement = session.attach_host().unwrap();
        session.activate_device(1).unwrap();
        let frame = session.begin_frame(1).unwrap();
        (retirement, frame, hub)
    }

    #[test]
    fn solo_layer_relief_beats_many_shared_geometry_uses_for_a_pass_limit() {
        let (_retirement, frame, _hub) = frame(3, 64);
        let a = GeometryRead {
            mesh: MeshHandle::from_raw_parts(0, 1),
            binding: 1,
            ranges: 5,
        };
        let b = GeometryRead {
            mesh: MeshHandle::from_raw_parts(1, 1),
            binding: 2,
            ranges: 1,
        };
        let c = GeometryRead {
            mesh: MeshHandle::from_raw_parts(2, 1),
            binding: 3,
            ranges: 1,
        };
        let mut reads = DrawReads::new(0, true);
        reads.note_geometry(DrawPass::Main, a);
        reads.note_geometry(DrawPass::Main, b);
        reads.note_geometry(DrawPass::Main, c);
        reads.note_geometry_shadow(0, false, a);
        reads.note_geometry_shadow(0, false, c);
        reads.note_geometry_shadow(0, true, b);
        let mut queried = false;
        assert!(
            reads
                .detail_relief(&frame, |_| {
                    queried = true;
                    Some(1)
                })
                .is_empty()
        );
        assert!(
            !queried,
            "coarsening the same active domains cannot relieve a pass limit"
        );
        assert_eq!(reads.suppression_victim(&frame), Some(b.mesh));
    }

    #[test]
    fn detail_relief_requires_positive_savings_and_prefers_a_sufficient_mesh() {
        let (_retirement, frame, _hub) = frame(4, 12);
        let a = GeometryRead {
            mesh: MeshHandle::from_raw_parts(0, 1),
            binding: 1,
            ranges: 1,
        };
        let b = GeometryRead {
            mesh: MeshHandle::from_raw_parts(1, 1),
            binding: 2,
            ranges: 4,
        };
        let c = GeometryRead {
            mesh: MeshHandle::from_raw_parts(2, 1),
            binding: 2,
            ranges: 2,
        };
        let mut reads = DrawReads::new(0, false);
        reads.note_geometry(DrawPass::Main, a);
        reads.note_geometry(DrawPass::Main, b);
        reads.note_geometry(DrawPass::Main, c);
        reads.note_geometry(DrawPass::DepthFirst, c);
        assert_eq!(reads.geometry_progress(), (18, 2));
        let candidates = reads.detail_relief(&frame, |_| Some(1));
        assert_eq!(candidates, [b.mesh]);
    }

    #[test]
    fn shadow_texture_and_geometry_share_layers_through_capacity_relief() {
        let (_retirement, frame, _hub) = frame(2, 2);
        let a = GeometryRead {
            mesh: MeshHandle::from_raw_parts(0, 1),
            binding: 1,
            ranges: 1,
        };
        let mask = BindingRead::Texture(TextureHandle::from_raw_parts(0, 1));
        let single = DrawPass::Shadow {
            layer: 0,
            local: false,
        };
        let mut reads = DrawReads::new(0, false);
        reads.note_geometry_shadow(0, false, a);
        reads.note(mask, single, true);
        reads.note(mask, single, true);
        for layer in 0..MAX_LOCAL_SHADOW_LAYERS as u32 {
            let local = DrawPass::Shadow { layer, local: true };
            reads.note(mask, local, true);
            reads.note(mask, local, true);
        }
        let max_directional = DrawPass::Shadow {
            layer: MAX_SHADOW_CASCADES as u32 - 1,
            local: false,
        };
        reads.note(mask, max_directional, true);
        let layers = MAX_LOCAL_SHADOW_LAYERS + 2;
        assert_eq!(reads.footprint.material_reads(), (layers, layers + 2));

        // Material-only work exceeds the empty limit and can be hidden.
        // The geometry still occupies its original directional layer.
        let (retained, domains) = reads.empty_frame_work(&frame);
        assert_eq!((retained.passes, retained.uses, domains), (1, 2, 0));
        assert!(reads.geometry_fits_empty(&frame));
        let mut selected = reads.footprint;
        selected.clear_material_draws();
        assert_eq!(selected.with_reads(single.bit()).material_reads(), (1, 3));
    }

    #[test]
    fn geometry_range_uses_share_passes_but_keep_separate_shadow_layers() {
        let buffer = BufferHandle::from_raw_parts(2, 3);
        let mut reads = DrawReads::new(2, true);
        reads.note(BindingRead::Buffer(buffer), DrawPass::DepthFirst, true);
        let mesh = |index, ranges| GeometryRead {
            mesh: MeshHandle::from_raw_parts(index, 3),
            binding: 7,
            ranges,
        };
        reads.note_geometry(DrawPass::DepthFirst, mesh(0, 2));
        reads.note_geometry(DrawPass::DepthFirst, mesh(0, 2));
        reads.note_geometry(DrawPass::Main, mesh(1, 1));
        reads.note_geometry_shadow(0, false, mesh(2, 3));
        reads.note_geometry_shadow(0, true, mesh(3, 1));
        assert_eq!(reads.footprint.material_reads(), (4, 17));
        assert_eq!(reads.material_footprint().material_reads(), (4, 15));
    }
}
