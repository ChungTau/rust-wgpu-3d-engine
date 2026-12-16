//! What became of earlier frames' uploads: each frame's staged writes are a
//! batch whose ticket the renderer keeps (see [`crate::upload`]). Before
//! encoding, the renderer reads the tickets: a committed batch needs
//! nothing, a deferred one is trusted to follow, and a discarded one is
//! rolled back — only what its writes created or updated is re-created,
//! from CPU copies that the batch gives back to the scene if the scene had
//! released them.

use std::sync::Arc;

use super::{PendingBatch, Renderer};
use crate::error::RenderError;
use crate::scene::Scene;
use crate::upload::{Batch, BatchState, Source, UploadQueue};

impl Renderer {
    /// Reads the tickets of earlier batches and rolls back the discarded
    /// ones. Fails if the last frame's batch is still pending: its writes
    /// would be overwritten (same queue) or left behind (another queue).
    pub(super) fn resolve_batches(&mut self, scene: &mut Scene) -> Result<(), RenderError> {
        if self
            .pending
            .as_ref()
            .is_some_and(|batch| batch.ticket.state() == BatchState::Pending)
        {
            return Err(RenderError::PendingUploads);
        }
        if self.pending.is_none() && self.deferred.is_empty() && self.orphans.is_empty() {
            return Ok(());
        }
        let mut discarded: Vec<u64> = Vec::new();
        let mut sources: Vec<Source> = Vec::new();
        if let Some(batch) = self.pending.take() {
            match batch.ticket.state() {
                BatchState::Committed => self.recycled = Some(batch.ticket),
                BatchState::Deferred => self.deferred.push(batch),
                BatchState::Discarded | BatchState::Pending => {
                    sources.append(&mut batch.ticket.take_sources());
                    discarded.push(batch.serial);
                }
            }
        }
        self.deferred.retain(|batch| match batch.ticket.state() {
            BatchState::Deferred | BatchState::Pending => true,
            BatchState::Committed => false,
            BatchState::Discarded => {
                sources.append(&mut batch.ticket.take_sources());
                discarded.push(batch.serial);
                false
            }
        });
        self.orphans
            .retain(|ticket: &Arc<Batch>| match ticket.state() {
                BatchState::Deferred | BatchState::Pending => true,
                BatchState::Committed => false,
                BatchState::Discarded => {
                    sources.append(&mut ticket.take_sources());
                    false
                }
            });
        self.restore(scene, sources);
        if !discarded.is_empty() {
            self.roll_back(scene, &discarded);
        }
        Ok(())
    }

    /// Starts this frame's batch in `uploads`.
    pub(super) fn open_batch(&mut self, uploads: &mut UploadQueue) {
        self.batch_serial += 1;
        let ticket = uploads.observe(&mut self.recycled);
        self.pending = Some(PendingBatch {
            ticket,
            serial: self.batch_serial,
        });
    }

    /// Gives the CPU copies of discarded batches back to `scene`, where the
    /// resource is still the one released and has no copy since.
    fn restore(&mut self, scene: &mut Scene, sources: Vec<Source>) {
        let id = scene.id();
        for source in sources {
            match source {
                Source::Mesh {
                    scene: of,
                    index,
                    generation,
                    revision,
                    vertex_revision,
                    data,
                } if of == id => {
                    let Some(entry) = scene.meshes.get_mut(index, generation) else {
                        continue;
                    };
                    if entry.revision != revision || entry.data.is_some() {
                        continue;
                    }
                    if entry.vertex_revision != vertex_revision {
                        // Updates made after the release went to the GPU
                        // only; the copy given back predates them.
                        self.record(RenderError::ResourceUnavailable(format!(
                            "updates of mesh {index} made after its CPU copy was released were \
                             discarded"
                        )));
                        entry.patches.clear();
                    }
                    entry.data = Some(data);
                }
                Source::Texture {
                    scene: of,
                    index,
                    generation,
                    revision,
                    levels,
                } if of == id => {
                    if let Some(entry) = scene.textures.get_mut(index, generation) {
                        if entry.revision == revision && entry.levels.is_none() {
                            entry.levels = Some(levels);
                        }
                    }
                }
                // Another scene's: it cannot be given back from here.
                Source::Mesh { .. } | Source::Texture { .. } => {}
            }
        }
    }

    /// Re-creates, on the next sync, what the batches with the serials
    /// `discarded` created or updated, and the renderer's own state they
    /// carried. Mirrors those batches did not touch stay.
    fn roll_back(&mut self, scene: &Scene, discarded: &[u64]) {
        let first = discarded.iter().copied().min().unwrap_or(u64::MAX);
        let created = |serial: u64| discarded.contains(&serial);
        // A later update of a mirror may overlap an earlier discarded one:
        // any update since the first discarded batch counts.
        let patched = |serial: u64| serial >= first;
        for mirror in &mut self.mirrors.textures {
            if mirror.as_ref().is_some_and(|m| created(m.created_batch)) {
                *mirror = None;
            }
        }
        for mirror in &mut self.mirrors.buffers {
            if mirror
                .as_ref()
                .is_some_and(|m| created(m.created_batch) || patched(m.patched_batch))
            {
                *mirror = None;
            }
        }
        let mut lost = Vec::new();
        for (index, mirror) in self.mirrors.meshes.iter_mut().enumerate() {
            let Some(m) = mirror else {
                continue;
            };
            if created(m.created_batch) {
                *mirror = None;
            } else if patched(m.patched_batch) {
                let copy = scene
                    .meshes
                    .get(index as u32, m.generation)
                    .is_some_and(|entry| entry.data.is_some());
                if copy {
                    *mirror = None;
                } else {
                    // Its contents before the update were committed; the
                    // update itself cannot be staged again.
                    m.patched_batch = 0;
                    lost.push(index);
                }
            }
        }
        for index in lost {
            self.record(RenderError::ResourceUnavailable(format!(
                "an update of mesh {index} was discarded and its CPU copy was released"
            )));
        }
        // Materials are cheap to rebuild and stage their parameters.
        self.mirrors.materials.clear();
        // The renderer's own per-device state written with those uploads.
        self.core = None;
        self.ibl = None;
        self.environment = None;
        self.group3 = None;
        self.light_grid.trim();
        if let Some(culler) = &mut self.occlusion {
            culler.reset();
        }
        self.synced_revision = 0;
        self.synced_removal_epoch = 0;
    }
}
