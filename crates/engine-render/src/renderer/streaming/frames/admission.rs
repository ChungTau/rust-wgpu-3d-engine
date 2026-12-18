//! Receipt capacity for the passes that will bind streamed material resources.

use std::collections::BTreeMap;

use super::{Recording, StagedUpload, UploadBinding};
use crate::streaming::session::{FrameUses, SessionError};
use crate::{BufferHandle, TextureHandle};

/// One selected allocation and whole sampled/storage range for each binding.
/// A replacement takes the same read positions as its preceding selection.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::renderer) enum BindingRead {
    Texture(TextureHandle),
    Buffer(BufferHandle),
}

#[derive(Clone, Copy)]
pub(in crate::renderer) enum DrawPass {
    DepthFirst = 0,
    DepthSecond = 1,
    Main = 2,
}

impl DrawPass {
    fn bit(self) -> u8 {
        1 << self as u8
    }
}

#[derive(Default)]
struct ReadPasses {
    selected: u8,
    potential: u8,
}

#[derive(Clone, Copy, Default)]
pub(in crate::renderer) struct ReadFootprint {
    passes: [usize; 3],
    readback: usize,
}

impl ReadFootprint {
    pub(in crate::renderer) fn material_reads(self) -> (usize, usize) {
        (
            self.passes.iter().filter(|&&count| count != 0).count(),
            self.passes.iter().sum(),
        )
    }

    pub(in crate::renderer) fn with_environment(mut self, uses: usize) -> Self {
        self.passes[DrawPass::Main as usize] += uses;
        self
    }

    fn check(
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

    fn with_reads(mut self, passes: u8) -> Self {
        for (index, count) in self.passes.iter_mut().enumerate() {
            *count += usize::from(passes & (1 << index) != 0);
        }
        self
    }
}

pub(in crate::renderer) struct DrawReads {
    // At most one entry per live streaming binding, irrespective of draw count.
    bindings: BTreeMap<BindingRead, ReadPasses>,
    footprint: ReadFootprint,
    environment: usize,
}

impl DrawReads {
    pub(in crate::renderer) fn new(environment: usize, readback: bool) -> Self {
        Self {
            bindings: BTreeMap::new(),
            footprint: ReadFootprint {
                passes: [0, 0, environment],
                readback: usize::from(readback),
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

    pub(in crate::renderer) fn material_footprint(&self) -> ReadFootprint {
        let mut result = self.footprint;
        result.passes[DrawPass::Main as usize] -= self.environment;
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
        self.footprint.passes = [0, 0, self.environment];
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

    pub(super) fn candidate(
        &self,
        recording: &Recording,
        binding: BindingRead,
    ) -> Result<Option<Selection>, SessionError> {
        let extra_pass = usize::from(recording.upload_pass.is_none());
        let footprint = self.bindings.get(&binding).map_or(self.footprint, |reads| {
            self.footprint.with_reads(reads.potential & !reads.selected)
        });
        match footprint.check(&recording.frame, extra_pass, 1) {
            Ok(()) => Ok(Some(Selection::Draw)),
            Err(SessionError::Capacity) => match self.check_write(recording) {
                Ok(()) => Ok(Some(Selection::UploadOnly)),
                Err(SessionError::Capacity) => Ok(None),
                Err(error) => Err(error),
            },
            Err(error) => Err(error),
        }
    }

    pub(super) fn accept(&mut self, binding: BindingRead, selection: Selection) {
        if selection.draws() {
            if let Some(reads) = self.bindings.get_mut(&binding) {
                self.footprint = self.footprint.with_reads(reads.potential & !reads.selected);
                reads.selected = reads.potential;
            }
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
                UploadBinding::BakeUniform(_) => continue,
            };
            if uploaded == binding {
                *draw = false;
            }
        }
    }
}
