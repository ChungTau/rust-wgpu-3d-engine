//! Realising scene resources on the device: textures, storage buffers,
//! shader modules and meshes are (re)created or updated when the scene's
//! revisions say they changed, with their bytes staged in the upload
//! arena.

use std::sync::Arc;

use super::mirrors::{lookup, slot, BufferMirror, MeshMirror, ShaderMirror, TextureMirror};
use super::shared::create_buffer;
use super::Mirrors;
use super::Renderer;
use crate::error::{RenderError, ShaderError};
use crate::pipeline::MeshLayoutKey;
use crate::scene::{EnvironmentSource, ResourceRetention, Scene, ShaderEntry};
use crate::scope;
use crate::shader::{device_immediate_size, MSL_FRAGMENT_ENTRY};
use crate::texture::texture_format;
use crate::upload::{MeshPart, Source, UploadQueue};

impl Renderer {
    pub(super) fn sync_resources(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        uploads: &mut UploadQueue,
    ) {
        if self.synced_scene != Some(scene.id()) {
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
        if scene.removal_epoch != self.synced_removal_epoch {
            self.mirrors.retain_live(scene);
            self.synced_removal_epoch = scene.removal_epoch;
        }
        if scene.resource_revision == self.synced_revision {
            return;
        }
        let release = scene.retention() == ResourceRetention::ReleaseAfterUpload;
        self.sync_textures(device, scene, uploads, release);
        self.sync_buffers(device, scene, uploads);
        self.sync_shaders(device, scene);
        self.sync_meshes(device, scene, uploads, release);
        self.sync_materials(device, scene, uploads);
        self.synced_revision = scene.resource_revision;
    }

    fn sync_textures(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        uploads: &mut UploadQueue,
        release: bool,
    ) {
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
                    batch.ticket.keep(Source::Texture {
                        scene: scene_id,
                        index,
                        generation,
                        revision: entry.revision,
                        levels,
                    });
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
    }

    fn sync_buffers(
        &mut self,
        device: &wgpu::Device,
        scene: &mut Scene,
        uploads: &mut UploadQueue,
    ) {
        let serial = self.batch_serial;
        for (index, generation, entry) in scene.buffers.iter_mut() {
            let mirror = slot(&mut self.mirrors.buffers, index);
            match mirror {
                Some(m) if m.generation == generation && m.revision == entry.revision => {
                    if m.write_revision != entry.write_revision {
                        let (start, end) = entry.dirty.take().unwrap_or((0, entry.size));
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
    ) {
        let (scene_id, serial) = (scene.id(), self.batch_serial);
        for (index, generation, entry) in scene.meshes.iter_mut() {
            let existing = lookup(&self.mirrors.meshes, index, generation, |m| m.generation);
            let up_to_date = existing.is_some_and(|m| m.revision == entry.revision);
            if up_to_date {
                // Only vertex updates can be pending.
                let Some(Some(m)) = self.mirrors.meshes.get_mut(index as usize) else {
                    continue;
                };
                if m.vertex_revision == entry.vertex_revision {
                    continue;
                }
                match &entry.data {
                    Some(data) => {
                        let (start, end) =
                            entry.dirty.take().unwrap_or((0, entry.info.vertex_bytes()));
                        uploads.stage_mesh(
                            &m.vertex,
                            start,
                            data,
                            MeshPart::Vertices,
                            start as usize,
                            (end - start) as usize,
                        );
                    }
                    None => {
                        for (offset, bytes) in entry.patches.drain(..) {
                            // Patches are whole vertices: 4-byte aligned.
                            let _ = uploads.stage_buffer_owned(&m.vertex, offset, bytes);
                        }
                    }
                }
                m.vertex_revision = entry.vertex_revision;
                m.patched_batch = serial;
                continue;
            }
            let Some(data) = entry.data.clone() else {
                self.record(RenderError::ResourceUnavailable(format!(
                    "mesh {index} was released after upload and cannot be re-created"
                )));
                continue;
            };
            let vertex_bytes = data.vertex_data.len() as u64;
            let dynamic = entry.info.usage == crate::scene::MeshUsage::Dynamic;
            let capacity = |len: u64| {
                if dynamic {
                    len.next_power_of_two()
                } else {
                    len
                }
            };
            let vertex = create_buffer(
                device,
                "scene vertices",
                capacity(vertex_bytes),
                wgpu::BufferUsages::VERTEX,
            );
            uploads.stage_mesh(
                &vertex,
                0,
                &data,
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
                uploads.stage_mesh(&buffer, 0, &data, MeshPart::Indices, 0, len);
                (buffer, crate::convert::index_format(indices.format()))
            });
            let mesh_layout = self.pipelines.intern_layout(MeshLayoutKey {
                layout: entry.info.layout.clone(),
                topology: entry.info.topology,
                index_format: entry.info.index_format,
            });
            entry.dirty = None;
            entry.patches.clear();
            if release {
                // The batch keeps the copy until it is committed.
                if let (Some(batch), Some(data)) = (&self.pending, entry.data.take()) {
                    batch.ticket.keep(Source::Mesh {
                        scene: scene_id,
                        index,
                        generation,
                        revision: entry.revision,
                        vertex_revision: entry.vertex_revision,
                        data,
                    });
                }
            }
            *slot(&mut self.mirrors.meshes, index) = Some(MeshMirror {
                generation,
                revision: entry.revision,
                vertex_revision: entry.vertex_revision,
                created_batch: serial,
                patched_batch: 0,
                vertex,
                index: index_buffer,
                element_count: data.element_count() as u32,
                mesh_layout,
                triangles: entry.info.triangle_count(),
            });
        }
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
