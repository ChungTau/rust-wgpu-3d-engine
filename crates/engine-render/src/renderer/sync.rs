//! Realising scene resources on the device: textures, storage buffers,
//! shader modules and meshes are (re)created or updated when the scene's
//! revisions say they changed, with their bytes staged in the upload
//! arena.

use std::sync::Arc;

use super::Mirrors;
use super::Renderer;
use super::mirrors::{
    BufferMirror, MeshMirror, PagedMesh, ResourceArena, ShaderMirror, TextureMirror, lookup, slot,
};
use super::shared::create_buffer;
use crate::MeshHandle;
use crate::error::{RenderError, ShaderError};
use crate::pipeline::MeshLayoutKey;
use crate::scene::{DirtySpan, EnvironmentSource, ResourceRetention, Scene, ShaderEntry};
use crate::scope;
use crate::shader::{MSL_FRAGMENT_ENTRY, device_immediate_size};
use crate::texture::texture_format;
use crate::upload::{MeshPart, MeshRelease, MeshUpload, OtherSource, Source, UploadQueue};

impl Renderer {
    pub(super) fn sync_resources(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        uploads: &mut UploadQueue,
    ) {
        if self.synced_scene != Some(scene.id()) {
            if let Some(ranges) = &mut self.static_ranges {
                ranges.invalidate();
            }
            // Revisions, slots and generations are per scene: nothing
            // mirrored from another scene can be compared with this one.
            // Pipelines are keyed by shader handle, also per scene; the
            // layouts they share are not, and the storage-buffer layouts
            // belong to the device objects `core` (kept) was built with.
            self.mirrors = Mirrors::default();
            self.pipelines.clear_pipelines();
            // The baked environment's key is a texture slot of the old
            // scene: bake again from this one.
            self.environment = None;
            // Levels of detail are kept per node slot: the previous scene's
            // levels would steer this one's hysteresis (and its shadows).
            self.lod_levels.clear();
            self.quarantine.clear();
            self.synced_revision = 0;
            self.synced_removal_epoch = 0;
            self.synced_scene = Some(scene.id());
        }
        let removed = scene.removal_epoch != self.synced_removal_epoch;
        if removed {
            // Every cached pipeline names a shader with a mirror. Check
            // them before pruning so other kinds of removal leave the
            // pipeline cache alone.
            let shader_removed = self
                .mirrors
                .shaders
                .iter()
                .enumerate()
                .any(|(index, mirror)| {
                    mirror.as_ref().is_some_and(|mirror| {
                        scene.shaders.live_generation(index as u32) != Some(mirror.generation)
                    })
                });
            if shader_removed {
                self.pipelines.retain_live_shaders(scene);
            }
            self.mirrors.retain_live(scene);
            self.synced_removal_epoch = scene.removal_epoch;
        }
        let stream_epoch = self.stream_epoch();
        let stream_changed = stream_epoch != self.mirrors.stream_epoch;
        if scene.resource_revision == self.synced_revision && !stream_changed {
            let baked_changed = self.sync_baked(device, scene, uploads);
            let surface_changed = self.sync_surface(device, scene, uploads, baked_changed);
            if baked_changed || surface_changed {
                self.sync_materials(device, scene, uploads, true);
                self.retain_warm_bindings(scene);
            }
            self.synced_recipe_scene_revision = scene.revision();
            return;
        }
        let since = self.synced_revision;
        let release = scene.retention() == ResourceRetention::ReleaseAfterUpload;
        let changes = &scene.resource_changes;
        let full =
            since == 0 || removed || self.mirrors.resource_sync_incomplete || changes.full > since;
        let buffers = full || changes.buffer_writes > since;
        let meshes = full || changes.mesh_vertices > since;
        let materials = full || stream_changed || changes.material_params > since;

        let mut complete = true;
        if full {
            complete = self.sync_textures(device, scene, uploads, release);
        }
        if buffers {
            self.sync_buffers(device, scene, uploads);
        }
        if full {
            self.sync_shaders(device, scene);
        }
        if meshes {
            complete &= self.sync_meshes(device, scene, uploads, release);
        }
        let baked_changed = self.sync_baked(device, scene, uploads);
        let surface_changed = self.sync_surface(device, scene, uploads, baked_changed);
        if materials || baked_changed || surface_changed {
            self.sync_materials(
                device,
                scene,
                uploads,
                full || stream_changed || baked_changed || surface_changed,
            );
        }
        if full || stream_changed || baked_changed || surface_changed {
            self.retain_warm_bindings(scene);
        }
        self.mirrors.resource_sync_incomplete = !complete;
        self.mirrors.stream_epoch = stream_epoch;
        self.synced_revision = scene.resource_revision;
        self.synced_recipe_scene_revision = scene.revision();
    }

    fn sync_textures(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        uploads: &mut UploadQueue,
        release: bool,
    ) -> bool {
        self.mirrors.instrumentation.scan(ResourceArena::Textures);
        let mut complete = true;
        // An equirectangular environment's irradiance is computed from the
        // CPU image at every bake: its texture keeps its CPU copy.
        let environment = match scene.environment().map(|e| e.source) {
            Some(EnvironmentSource::Equirect(handle)) => {
                Some((handle.index(), handle.generation()))
            }
            _ => None,
        };
        let (scene_id, serial) = (scene.id(), self.batch_serial);
        for (index, generation, entry) in scene.textures.iter_mut() {
            let current = lookup(&self.mirrors.textures, index, generation, |m| m.generation);
            if current.is_some_and(|m| m.revision == entry.revision) {
                continue;
            }
            let Some(levels) = entry.levels.clone() else {
                complete = false;
                self.record(RenderError::ResourceUnavailable(format!(
                    "texture {index} was released after upload and cannot be re-created"
                )));
                continue;
            };
            let info = entry.info;
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("scene texture"),
                size: wgpu::Extent3d {
                    width: info.width,
                    height: info.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: info.mip_level_count,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: texture_format(info.format),
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            for level in 0..levels.levels.len() {
                uploads.stage_level(&texture, &levels, level);
            }
            if release && environment != Some((index, generation)) {
                // The batch keeps the copy until it is committed.
                if let (Some(batch), Some(levels)) = (&self.pending, entry.levels.take()) {
                    batch.ticket.keep(Source::Other(OtherSource::Texture {
                        scene: scene_id,
                        index,
                        generation,
                        revision: entry.revision,
                        levels,
                    }));
                }
            }
            let sampler = {
                let desc = info.options.sampler.normalized();
                self.samplers
                    .entry(desc)
                    .or_insert_with(|| device.create_sampler(&desc.to_wgpu()))
                    .clone()
            };
            self.next_epoch += 1;
            *slot(&mut self.mirrors.textures, index) = Some(TextureMirror {
                generation,
                revision: entry.revision,
                epoch: self.next_epoch,
                created_batch: serial,
                view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
                sampler,
            });
        }
        complete
    }

    fn sync_buffers(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        uploads: &mut UploadQueue,
    ) {
        self.mirrors.instrumentation.scan(ResourceArena::Buffers);
        let serial = self.batch_serial;
        for (index, generation, entry) in scene.buffers.iter_mut() {
            let mirror = slot(&mut self.mirrors.buffers, index);
            match mirror {
                Some(m) if m.generation == generation && m.revision == entry.revision => {
                    if m.write_revision != entry.write_revision {
                        let (start, end) = DirtySpan::upload_range(
                            entry.dirty.take(),
                            m.write_revision,
                            entry.size,
                        );
                        uploads.stage_shared(
                            &m.buffer,
                            start,
                            &entry.data,
                            start as usize,
                            (end - start) as usize,
                        );
                        m.write_revision = entry.write_revision;
                        m.patched_batch = serial;
                    }
                }
                _ => {
                    let buffer = create_buffer(
                        device,
                        "scene storage buffer",
                        entry.size,
                        wgpu::BufferUsages::STORAGE,
                    );
                    uploads.stage_shared(&buffer, 0, &entry.data, 0, entry.size as usize);
                    entry.dirty = None;
                    self.next_epoch += 1;
                    *mirror = Some(BufferMirror {
                        generation,
                        revision: entry.revision,
                        write_revision: entry.write_revision,
                        epoch: self.next_epoch,
                        created_batch: serial,
                        patched_batch: 0,
                        buffer,
                    });
                }
            }
        }
    }

    fn sync_shaders(&mut self, device: &wgpu::Device, scene: &Scene) {
        self.mirrors.instrumentation.scan(ResourceArena::Shaders);
        for (index, generation, entry) in scene.shaders.iter() {
            if lookup(&self.mirrors.shaders, index, generation, |m| m.generation).is_some() {
                continue;
            }
            let (module, msl_fragment) = match unavailable(device, entry) {
                Some(message) => {
                    self.record(RenderError::Shader(ShaderError::Interface {
                        name: entry.info.name.clone(),
                        message,
                    }));
                    (None, None)
                }
                None => self.create_shader(device, entry),
            };
            *slot(&mut self.mirrors.shaders, index) = Some(ShaderMirror {
                generation,
                module,
                msl_fragment,
                info: Arc::clone(&entry.info),
            });
        }
    }

    /// Creates the shader's modules (WGSL, and the MSL fragment stage if it
    /// has one). Both or neither: a failure is recorded and gives `None`.
    fn create_shader(
        &mut self,
        device: &wgpu::Device,
        entry: &ShaderEntry,
    ) -> (Option<wgpu::ShaderModule>, Option<wgpu::ShaderModule>) {
        let name = &entry.info.name;
        let (module, error) = scope::capture(device, || {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl((&*entry.source).into()),
            })
        });
        let (msl_fragment, msl_error) = match &entry.msl_fragment {
            None => (None, None),
            Some(msl) => {
                let (msl_module, msl_error) =
                    scope::capture(device, || create_msl_fragment(device, name, msl));
                (Some(msl_module), msl_error)
            }
        };
        match error.or(msl_error) {
            None => (Some(module), msl_fragment),
            Some(message) => {
                self.record(RenderError::Shader(ShaderError::Device {
                    name: name.clone(),
                    message,
                }));
                (None, None)
            }
        }
    }

    fn sync_meshes(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        uploads: &mut UploadQueue,
        release: bool,
    ) -> bool {
        self.mirrors.instrumentation.scan(ResourceArena::Meshes);
        let mut complete = true;
        let (scene_id, serial) = (scene.id(), self.batch_serial);
        let range_layout = self
            .static_ranges
            .is_some()
            .then(engine_core::VertexLayout::standard);
        let cooked = scene.cooked.as_deref();
        self.mirrors.paged_meshes.clear();
        if cooked.is_some() {
            for (index, generation, entry) in scene.meshes.iter() {
                let handle = MeshHandle::from_raw_parts(index, generation);
                if entry.data.is_none()
                    && let Some((asset, _)) = scene.paged_mesh(handle)
                {
                    let layout = self.pipelines.intern_layout(MeshLayoutKey {
                        layout: entry.info.layout.clone(),
                        topology: entry.info.topology,
                        index_format: entry.info.index_format,
                    });
                    self.mirrors.paged_meshes.insert(
                        index,
                        PagedMesh {
                            handle,
                            asset_revision: asset.manifest().key.revision,
                            layout,
                        },
                    );
                }
            }
        }
        for (index, generation, entry) in scene.meshes.iter_mut() {
            let charge = || {
                cooked.and_then(|ledger| {
                    ledger.mesh_charge(MeshHandle::from_raw_parts(index, generation))
                })
            };
            if entry.data.is_none() && self.mirrors.paged_meshes.contains_key(&index) {
                if let Some(mirror) = self.mirrors.meshes.get_mut(index as usize) {
                    *mirror = None;
                }
                continue;
            }
            let mirror = slot(&mut self.mirrors.meshes, index);
            if let Some(m) = mirror
                .as_mut()
                .filter(|m| m.generation == generation && m.revision == entry.revision)
            {
                // Only vertex updates can be pending.
                if m.vertex_revision == entry.vertex_revision {
                    if self.synced_revision == 0 && m.static_ranges.is_none() {
                        m.static_ranges = range_layout
                            .as_ref()
                            .and_then(|layout| super::static_ranges::for_mesh(entry, layout));
                    }
                    continue;
                }
                m.static_ranges = range_layout
                    .as_ref()
                    .and_then(|layout| super::static_ranges::for_mesh(entry, layout));
                match &entry.data {
                    Some(data) => {
                        let (start, end) = DirtySpan::upload_range(
                            entry.dirty.take(),
                            m.vertex_revision,
                            entry.info.vertex_bytes(),
                        );
                        uploads.stage_mesh(
                            &m.vertex,
                            start,
                            &MeshUpload::new(data, charge()),
                            MeshPart::Vertices,
                            start as usize,
                            (end - start) as usize,
                        );
                    }
                    None if entry.patch_base_revision == Some(m.vertex_revision) => {
                        entry.patch_base_revision = None;
                        for (offset, bytes) in entry.patches.drain(..) {
                            // Patches are whole vertices: 4-byte aligned.
                            let _ = uploads.stage_buffer_owned(&m.vertex, offset, bytes);
                        }
                    }
                    None => {
                        // Leave the patches for a renderer at their base revision.
                        *mirror = None;
                        complete = false;
                        self.record(RenderError::ResourceUnavailable(format!(
                            "mesh {index} missed vertex updates after its CPU copy was released"
                        )));
                        continue;
                    }
                }
                m.vertex_revision = entry.vertex_revision;
                m.patched_batch = serial;
                continue;
            }
            let Some(data) = &entry.data else {
                *mirror = None;
                complete = false;
                self.record(RenderError::ResourceUnavailable(format!(
                    "mesh {index} was released after upload and cannot be re-created"
                )));
                continue;
            };
            let upload = MeshUpload::new(data, charge());
            let vertex_bytes = data.vertex_data.len() as u64;
            let dynamic = entry.info.usage == crate::scene::MeshUsage::Dynamic;
            let capacity =
                |len: u64| super::budget::mesh_buffer_capacity(len, dynamic).unwrap_or(len);
            let vertex = create_buffer(
                device,
                "scene vertices",
                capacity(vertex_bytes),
                wgpu::BufferUsages::VERTEX,
            );
            uploads.stage_mesh(
                &vertex,
                0,
                &upload,
                MeshPart::Vertices,
                0,
                vertex_bytes as usize,
            );
            let index_buffer = data.indices.as_ref().map(|indices| {
                let len = indices.as_bytes().len();
                let buffer = create_buffer(
                    device,
                    "scene indices",
                    capacity(len as u64),
                    wgpu::BufferUsages::INDEX,
                );
                uploads.stage_mesh(&buffer, 0, &upload, MeshPart::Indices, 0, len);
                (buffer, crate::convert::index_format(indices.format()))
            });
            let mesh_layout = self.pipelines.intern_layout(MeshLayoutKey {
                layout: entry.info.layout.clone(),
                topology: entry.info.topology,
                index_format: entry.info.index_format,
            });
            let element_count = data.element_count() as u32;
            let static_ranges = range_layout
                .as_ref()
                .and_then(|layout| super::static_ranges::for_mesh(entry, layout));
            entry.dirty = None;
            entry.patch_base_revision = None;
            entry.patches.clear();
            if release
                && !scene.baked.as_deref().is_some_and(|baked| {
                    baked.retain_mesh(MeshHandle::from_raw_parts(index, generation))
                })
            {
                // The batch keeps the copy until it is committed.
                if let Some(batch) = &self.pending {
                    batch.ticket.keep(upload.released(MeshRelease {
                        scene: scene_id,
                        index,
                        generation,
                        revision: entry.revision,
                        vertex_revision: entry.vertex_revision,
                    }));
                }
                drop(upload);
                entry.data = None;
            }
            *mirror = Some(MeshMirror {
                generation,
                revision: entry.revision,
                vertex_revision: entry.vertex_revision,
                created_batch: serial,
                patched_batch: 0,
                vertex,
                index: index_buffer,
                element_count,
                mesh_layout,
                triangles: entry.info.triangle_count(),
                static_ranges,
            });
        }
        complete
    }
}

/// Why the device cannot create `entry`'s modules, if it cannot: wgpu
/// would reject them with a less helpful message.
fn unavailable(device: &wgpu::Device, entry: &ShaderEntry) -> Option<String> {
    let needed = entry.info.immediate_size.unwrap_or(0);
    let available = device_immediate_size(device);
    if needed > available {
        return Some(format!(
            "the shader uses {needed} bytes of immediate data but the device allows \
             {available}; set GpuConfig::immediate_size"
        ));
    }
    if entry.msl_fragment.is_some() {
        if !device
            .features()
            .contains(wgpu::Features::PASSTHROUGH_SHADERS)
        {
            return Some(
                "MSL fragment stages need a device created with GpuConfig::passthrough_shaders"
                    .to_owned(),
            );
        }
        let backend = device.adapter_info().backend;
        if backend != wgpu::Backend::Metal {
            return Some(format!(
                "MSL fragment stages run only on Metal, not on {backend:?}"
            ));
        }
    }
    None
}

/// The MSL fragment stage as a passthrough module.
#[allow(unsafe_code)]
fn create_msl_fragment(device: &wgpu::Device, name: &str, msl: &str) -> wgpu::ShaderModule {
    let entry_points = [wgpu::PassthroughShaderEntryPoint {
        name: MSL_FRAGMENT_ENTRY.into(),
        workgroup_size: (0, 0, 0),
    }];
    // SAFETY: the source came through `ValidatedShader::with_msl_fragment`, whose caller
    // guarantees that it is a correct MSL fragment stage for this shader; the device has
    // `PASSTHROUGH_SHADERS` (checked by `unavailable`). The entry point is listed, as the
    // Metal backend looks it up by name.
    unsafe {
        device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
            label: Some(name),
            entry_points: std::borrow::Cow::Borrowed(&entry_points),
            msl: Some(msl.into()),
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod mesh_retention_tests {
    use super::*;
    use crate::streaming::Budget;
    use crate::streaming::texture::{CookedInstance, test_mesh_asset};
    use crate::{GpuConfig, GpuContext, RenderSettings};
    use engine_core::primitives;

    fn gpu() -> Option<GpuContext> {
        match GpuContext::new_headless(&GpuConfig::default()) {
            Ok(gpu) => Some(gpu),
            Err(error) => {
                assert_ne!(
                    std::env::var("W3D_REQUIRE_GPU").as_deref(),
                    Ok("1"),
                    "W3D_REQUIRE_GPU=1 but no GPU is available: {error}"
                );
                eprintln!("SKIPPED (no GPU adapter): {error}");
                None
            }
        }
    }

    fn installed() -> (Scene, CookedInstance, [Budget; 2]) {
        let (asset, global, retained) = test_mesh_asset();
        let mut scene = Scene::new();
        let instance = scene.add_cooked(&asset).unwrap();
        (scene, instance, [global, retained])
    }

    fn charged_bytes(budgets: &[Budget; 2]) -> u64 {
        let [global, retained] = budgets;
        let cpu = global.used().cpu;
        assert_eq!(cpu, retained.used().cpu);
        cpu
    }

    fn sync(renderer: &mut Renderer, gpu: &GpuContext, scene: &mut Scene, queue: &mut UploadQueue) {
        renderer.open_batch(queue);
        assert!(renderer.sync_meshes(
            gpu.device(),
            scene,
            queue,
            scene.retention() == ResourceRetention::ReleaseAfterUpload,
        ));
    }

    #[test]
    fn repeated_cooked_mesh_uploads_share_one_charge_through_deferral() {
        let Some(gpu) = gpu() else { return };
        let mut first = Renderer::new(gpu.device(), RenderSettings::default());
        let mut second = Renderer::new(gpu.device(), RenderSettings::default());
        let (mut scene, instance, budgets) = installed();
        let handle = instance.meshes()[0].handle();
        let mesh = scene.mesh(handle).unwrap();
        let index_bytes = mesh.indices.as_ref().unwrap().as_bytes().len();
        assert_eq!(index_bytes, 6, "fixture includes a padded U16 index tail");
        let write_bytes = mesh.vertex_data.len() as u64 + index_bytes.next_multiple_of(4) as u64;
        let installed_bytes = charged_bytes(&budgets);
        let mut uploads = UploadQueue::new();
        let mut later = UploadQueue::new();
        let mut repeated = UploadQueue::new();
        sync(&mut first, &gpu, &mut scene, &mut uploads);
        uploads.defer_into(&mut later);
        sync(&mut second, &gpu, &mut scene, &mut repeated);
        assert_eq!(charged_bytes(&budgets), installed_bytes);
        assert_eq!(repeated.pending_bytes(), write_bytes);
        assert_eq!(later.pending_bytes(), write_bytes);

        scene.remove_cooked(&instance).unwrap();
        drop(instance);
        drop(scene);
        let geometry_bytes = charged_bytes(&budgets);
        assert!(geometry_bytes >= write_bytes && geometry_bytes < installed_bytes);
        let stats = later.flush(gpu.queue());
        assert_eq!(stats.buffer_writes, 3);
        assert_eq!(stats.bytes, write_bytes);
        assert_eq!(charged_bytes(&budgets), geometry_bytes);
        repeated.discard();
        assert_eq!(charged_bytes(&budgets), 0);
        assert!(gpu.errors().take().is_empty());
    }

    #[test]
    fn partial_cooked_vertex_write_keeps_the_original_allocation_until_queue_drop() {
        let Some(gpu) = gpu() else { return };
        let mut renderer = Renderer::new(gpu.device(), RenderSettings::default());
        let (mut scene, instance, budgets) = installed();
        let handle = instance.meshes()[0].handle();
        let mut initial = UploadQueue::new();
        sync(&mut renderer, &gpu, &mut scene, &mut initial);
        initial.flush(gpu.queue());
        renderer.resolve_batches(&mut scene).unwrap();

        // Cooked meshes are static. Use a temporary dynamic update to mark a
        // dirty range, then put the original immutable allocation back.
        let mesh = scene
            .meshes
            .get_mut(handle.index(), handle.generation())
            .unwrap();
        mesh.info.usage = crate::MeshUsage::Dynamic;
        let stride = mesh.info.layout.stride as usize;
        let original = Arc::clone(mesh.data.as_ref().unwrap());
        let mut vertex = original.vertex_data[stride..2 * stride].to_vec();
        vertex[0] ^= 1;
        assert!(scene.update_mesh_vertices(handle, 1, &vertex).unwrap());
        let mesh = scene
            .meshes
            .get_mut(handle.index(), handle.generation())
            .unwrap();
        mesh.info.usage = crate::MeshUsage::Static;
        mesh.data = Some(original);
        let mut partial = UploadQueue::new();
        let mut later = UploadQueue::new();
        sync(&mut renderer, &gpu, &mut scene, &mut partial);
        assert_eq!(partial.len(), 1);
        assert_eq!(partial.pending_bytes(), stride as u64);
        partial.defer_into(&mut later);
        drop(instance);
        drop(scene);
        assert!(charged_bytes(&budgets) > stride as u64);
        drop(later);
        assert_eq!(charged_bytes(&budgets), 0);
        assert!(gpu.errors().take().is_empty());
    }

    #[test]
    fn released_cooked_copy_is_restored_after_the_deferred_queue_drops() {
        let Some(gpu) = gpu() else { return };
        let mut first = Renderer::new(gpu.device(), RenderSettings::default());
        let mut second = Renderer::new(gpu.device(), RenderSettings::default());
        let (mut scene, instance, budgets) = installed();
        let handle = instance.meshes()[0].handle();
        let original = Arc::downgrade(
            scene
                .meshes
                .get(handle.index(), handle.generation())
                .unwrap()
                .data
                .as_ref()
                .unwrap(),
        );
        let installed_bytes = charged_bytes(&budgets);

        let mut uploads = UploadQueue::new();
        sync(&mut first, &gpu, &mut scene, &mut uploads);
        uploads.flush(gpu.queue());
        first.resolve_batches(&mut scene).unwrap();
        scene.set_retention(ResourceRetention::ReleaseAfterUpload);

        let mut later = UploadQueue::new();
        sync(&mut second, &gpu, &mut scene, &mut uploads);
        assert!(scene.mesh(handle).is_none());
        uploads.defer_into(&mut later);
        drop(later);
        assert!(scene.mesh(handle).is_none());
        assert_eq!(charged_bytes(&budgets), installed_bytes);

        second.resolve_batches(&mut scene).unwrap();
        let restored = scene
            .meshes
            .get(handle.index(), handle.generation())
            .unwrap()
            .data
            .as_ref()
            .unwrap();
        assert_eq!(Arc::as_ptr(restored), original.as_ptr());
        assert_eq!(charged_bytes(&budgets), installed_bytes);

        sync(&mut second, &gpu, &mut scene, &mut uploads);
        uploads.flush(gpu.queue());
        second.resolve_batches(&mut scene).unwrap();
        assert!(scene.mesh(handle).is_none());
        scene.remove_cooked(&instance).unwrap();
        drop(instance);
        assert_eq!(charged_bytes(&budgets), 0);
        assert!(original.upgrade().is_none());
        assert!(first.take_errors().is_empty());
        assert!(second.take_errors().is_empty());
        assert!(gpu.errors().take().is_empty());
    }

    #[test]
    fn discarded_cooked_release_cannot_restore_or_charge_user_replacements() {
        let Some(gpu) = gpu() else { return };
        for recycle_slot in [false, true] {
            let mut first = Renderer::new(gpu.device(), RenderSettings::default());
            let mut second = Renderer::new(gpu.device(), RenderSettings::default());
            let (mut scene, instance, budgets) = installed();
            let old = instance.meshes()[0].handle();
            scene.set_retention(ResourceRetention::ReleaseAfterUpload);
            let mut uploads = UploadQueue::new();
            let mut later = UploadQueue::new();
            sync(&mut first, &gpu, &mut scene, &mut uploads);
            uploads.defer_into(&mut later);
            drop(later);

            let replacement = primitives::cube(1.0);
            let new = if recycle_slot {
                scene.remove_mesh(old).unwrap();
                let new = scene.add_mesh(replacement).unwrap();
                assert_eq!(old.index(), new.index());
                assert_ne!(old.generation(), new.generation());
                new
            } else {
                scene.replace_mesh(old, replacement).unwrap();
                old
            };
            scene.remove_cooked(&instance).unwrap();
            drop(instance);
            let geometry_bytes = charged_bytes(&budgets);
            assert!(geometry_bytes > 0, "discarded Batch still owns the copy");

            sync(&mut second, &gpu, &mut scene, &mut uploads);
            assert!(scene.mesh(new).is_none());
            assert_eq!(charged_bytes(&budgets), geometry_bytes);
            first.resolve_batches(&mut scene).unwrap();
            assert!(scene.mesh(new).is_none());
            assert_eq!(charged_bytes(&budgets), 0);
            assert!(!uploads.is_empty(), "replacement staged its own upload");
            uploads.flush(gpu.queue());
        }
        assert!(gpu.errors().take().is_empty());
    }
}
