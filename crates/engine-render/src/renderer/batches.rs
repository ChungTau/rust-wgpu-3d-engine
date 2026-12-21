//! What became of earlier frames' uploads: each frame's staged writes are a
//! batch whose ticket the renderer keeps (see [`crate::upload`]). Before
//! encoding, the renderer reads the tickets: a committed batch needs
//! nothing, a deferred one is trusted to follow, and a discarded one is
//! rolled back — only what its writes created or updated is re-created,
//! from CPU copies that the batch gives back to the scene if the scene had
//! released them.

use std::sync::Arc;

use engine_core::MeshData;

use super::shared::InstanceUpload;
use super::{PendingBatch, Renderer};
use crate::MeshHandle;
use crate::error::RenderError;
use crate::scene::{Scene, cooked::CookedCharge};
use crate::upload::{Batch, BatchState, MeshRelease, OtherSource, Source, UploadQueue};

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
            let state = batch.ticket.state();
            if let Some(core) = &mut self.core
                && let Some(InstanceUpload::Staged(key)) = core.instance_upload
            {
                core.instance_upload =
                    (state == BatchState::Committed).then_some(InstanceUpload::Resident(key));
            }
            match state {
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
            self.roll_back(&discarded);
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
                Source::Mesh { key, data } => self.restore_mesh(scene, key, data, None),
                Source::Other(OtherSource::CookedMesh(released)) => {
                    self.restore_mesh(
                        scene,
                        released.key,
                        Arc::clone(&released.mesh.data),
                        Some(&released.mesh.charge),
                    );
                }
                Source::Other(OtherSource::Texture {
                    scene: of,
                    index,
                    generation,
                    revision,
                    levels,
                }) if of == id => {
                    if let Some(entry) = scene.textures.get_mut(index, generation)
                        && entry.revision == revision
                        && entry.levels.is_none()
                    {
                        entry.levels = Some(levels);
                    }
                }
                // Another scene's: it cannot be given back from here.
                Source::Other(OtherSource::Texture { .. }) => {}
            }
        }
    }

    fn restore_mesh(
        &mut self,
        scene: &mut Scene,
        key: MeshRelease,
        data: Arc<MeshData>,
        charge: Option<&Arc<CookedCharge>>,
    ) {
        if key.scene != scene.id() {
            return;
        }
        let Some(entry) = scene.meshes.get_mut(key.index, key.generation) else {
            return;
        };
        if entry.revision != key.revision || entry.data.is_some() {
            return;
        }
        if let Some(charge) = charge {
            let current = scene.cooked.as_deref().and_then(|ledger| {
                ledger.mesh_charge(MeshHandle::from_raw_parts(key.index, key.generation))
            });
            if !current.is_some_and(|current| Arc::ptr_eq(&current, charge)) {
                return;
            }
        }
        if entry.vertex_revision != key.vertex_revision {
            // Updates made after the release went to the GPU only; the
            // copy given back predates them.
            let index = key.index;
            self.record(RenderError::ResourceUnavailable(format!(
                "updates of mesh {index} made after its CPU copy was released were discarded"
            )));
            entry.patch_base_revision = None;
            entry.patches.clear();
        }
        entry.data = Some(data);
    }

    /// Re-creates, on the next sync, what the batches with the serials
    /// `discarded` created or updated, and the renderer's own state they
    /// carried. Mirrors those batches did not touch stay.
    fn roll_back(&mut self, discarded: &[u64]) {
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
        for mirror in &mut self.mirrors.meshes {
            if mirror
                .as_ref()
                .is_some_and(|m| created(m.created_batch) || patched(m.patched_batch))
            {
                // A discarded update leaves no usable base for later patches.
                // Sync re-creates the mirror or reports that its copy is gone.
                *mirror = None;
            }
        }
        // Materials are cheap to rebuild and stage their parameters.
        self.clear_surface_gpu();
        self.clear_baked_gpu();
        self.mirrors.materials.clear();
        self.pipelines.warm.clear();
        // The renderer's own per-device state written with those uploads.
        self.core = None;
        self.discard_cooked_bake();
        self.group3 = None;
        if self
            .environment
            .as_ref()
            .is_none_or(|environment| !environment.is_cooked())
        {
            self.ibl = None;
            self.environment = None;
        }
        self.light_grid.trim();
        if let Some(culler) = &mut self.occlusion {
            culler.reset();
        }
        self.synced_revision = 0;
        self.synced_removal_epoch = 0;
    }
}
