//! Realising materials on the device: the parameter buffer and the
//! `@group(1)` / `@group(2)` bind groups of every scene material.

use std::sync::Arc;

use super::mirrors::{lookup, slot, Group2Bind, MaterialGpu, MaterialMirror};
use super::shared::{create_buffer, Core};
use super::Renderer;
use crate::error::RenderError;
use crate::pipeline::Group2Key;
use crate::scene::Scene;
use crate::shader::{MATERIAL_TEXTURE_SLOTS, MAX_PARAMS_SIZE};
use crate::upload::UploadQueue;

impl Renderer {
    pub(super) fn sync_materials(
        &mut self,
        device: &wgpu::Device,
        scene: &Scene,
        uploads: &mut UploadQueue,
    ) {
        let Some(core) = self.core.as_ref() else {
            return;
        };
        let mut errors = Vec::new();
        for (index, generation, entry) in scene.materials.iter() {
            let material = &entry.material;
            let mut deps = [0u64; 9];
            for (i, t) in material.textures.iter().enumerate() {
                deps[i] = t
                    .and_then(|h| {
                        lookup(&self.mirrors.textures, h.index(), h.generation(), |m| {
                            m.generation
                        })
                    })
                    .map_or(0, |m| m.epoch);
            }
            for (i, b) in material.buffers.iter().take(4).enumerate() {
                deps[4 + i] = lookup(&self.mirrors.buffers, b.index(), b.generation(), |m| {
                    m.generation
                })
                .map_or(0, |m| m.epoch);
            }
            // A removed shader (or a new one in its slot) rebuilds the
            // material, which then fails and is skipped by the draws.
            deps[8] = u64::from(
                lookup(
                    &self.mirrors.shaders,
                    material.shader.index(),
                    material.shader.generation(),
                    |m| m.generation,
                )
                .is_some(),
            );
            let previous = slot(&mut self.mirrors.materials, index)
                .take()
                .filter(|m| m.generation == generation);
            if let Some(m) = &previous {
                if m.revision == entry.revision && m.deps == deps {
                    self.mirrors.materials[index as usize] = previous;
                    continue;
                }
            }
            // A material whose raw bind group was in a frame that failed
            // validation stays skipped (reported then) until it changes.
            let mut quarantined = false;
            if !self.quarantine.is_empty() {
                let current = (index, generation, entry.revision);
                self.quarantine.retain(|q| q.0 != index || *q == current);
                quarantined = self.quarantine.contains(&current);
            }
            let params = previous.and_then(|m| m.params).unwrap_or_else(|| {
                create_buffer(
                    device,
                    "material params",
                    u64::from(MAX_PARAMS_SIZE),
                    wgpu::BufferUsages::UNIFORM,
                )
            });
            let built = if quarantined {
                Err(None)
            } else {
                self.build_material(device, core, scene, material, &params, uploads)
                    .map_err(Some)
            };
            let gpu = match built {
                Ok(gpu) => Some(gpu),
                Err(None) => None,
                Err(Some(message)) => {
                    errors.push(RenderError::Scene(
                        crate::error::SceneError::InvalidMaterial(format!(
                            "material {index}: {message}"
                        )),
                    ));
                    None
                }
            };
            self.mirrors.materials[index as usize] = Some(MaterialMirror {
                generation,
                revision: entry.revision,
                deps,
                params: Some(params),
                gpu,
            });
        }
        for e in errors {
            self.record(e);
        }
    }

    fn build_material(
        &self,
        device: &wgpu::Device,
        core: &Core,
        scene: &Scene,
        material: &crate::material::Material,
        params: &wgpu::Buffer,
        uploads: &mut UploadQueue,
    ) -> Result<MaterialGpu, String> {
        material.validate()?;
        let shader = lookup(
            &self.mirrors.shaders,
            material.shader.index(),
            material.shader.generation(),
            |m| m.generation,
        )
        .ok_or("its shader does not exist")?;
        if shader.module.is_none() {
            return Err(format!(
                "shader `{}` could not be created on this device",
                shader.info.name
            ));
        }
        if let Some(size) = shader.info.params_size {
            if (material.params.len() as u32) < size {
                return Err(format!(
                    "shader `{}` reads {size} parameter bytes but the material has {}",
                    shader.info.name,
                    material.params.len()
                ));
            }
        }
        if !material.params.is_empty() {
            uploads
                .stage_buffer(params, 0, &material.params)
                .map_err(|e| e.to_string())?;
        }
        let _ = scene;

        let mut views: [&wgpu::TextureView; MATERIAL_TEXTURE_SLOTS] =
            [&core.white_view; MATERIAL_TEXTURE_SLOTS];
        let mut samplers: [&wgpu::Sampler; MATERIAL_TEXTURE_SLOTS] =
            [&core.default_sampler; MATERIAL_TEXTURE_SLOTS];
        for (i, t) in material.textures.iter().enumerate() {
            if let Some(m) = t.and_then(|h| {
                lookup(&self.mirrors.textures, h.index(), h.generation(), |m| {
                    m.generation
                })
            }) {
                views[i] = &m.view;
                samplers[i] = &m.sampler;
            }
        }
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: params.as_entire_binding(),
        }];
        for i in 0..MATERIAL_TEXTURE_SLOTS {
            entries.push(wgpu::BindGroupEntry {
                binding: 1 + 2 * i as u32,
                resource: wgpu::BindingResource::TextureView(views[i]),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 2 + 2 * i as u32,
                resource: wgpu::BindingResource::Sampler(samplers[i]),
            });
        }
        let group1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("material"),
            layout: &core.material_layout,
            entries: &entries,
        });

        let (group2, group2_key) = if let Some(raw) = &material.raw_bind_group {
            (
                Group2Bind::Raw(Arc::clone(&raw.group)),
                Group2Key::Raw((*raw.layout).clone()),
            )
        } else if !material.buffers.is_empty() {
            let mut buffers = Vec::with_capacity(material.buffers.len());
            for (i, b) in material.buffers.iter().enumerate() {
                let m = lookup(&self.mirrors.buffers, b.index(), b.generation(), |m| {
                    m.generation
                })
                .ok_or_else(|| format!("storage buffer {i} does not exist"))?;
                buffers.push(&m.buffer);
            }
            check_storage_bindings(&shader.info, &buffers)?;
            let count = buffers.len() as u8;
            let layout = self.pipelines.buffer_layouts[usize::from(count)]
                .as_ref()
                .ok_or("internal: missing storage buffer layout")?;
            let entries: Vec<_> = buffers
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("material storage buffers"),
                layout,
                entries: &entries,
            });
            (Group2Bind::Owned(group), Group2Key::Buffers(count))
        } else {
            (Group2Bind::None, Group2Key::None)
        };
        if shader.info.uses_group2 && group2_key == Group2Key::None {
            return Err(format!(
                "shader `{}` uses @group(2) but the material binds no buffers or bind group",
                shader.info.name
            ));
        }
        Ok(MaterialGpu {
            shader: material.shader,
            state: material.render_state,
            group1,
            group2,
            group2_key,
            pipelines: Vec::new(),
            pipelines_epoch: self.pipelines.epoch,
            prepass: prepass_eligible(material),
        })
    }
}

/// Checks the storage buffers a material binds against what `info`'s entry
/// points read from them: every `@group(2)` binding they use must be a
/// `var<storage, read>` buffer, bound, and at least as large as its type.
/// wgpu would otherwise only notice when the frame's commands are finished,
/// which invalidates the whole frame.
fn check_storage_bindings(
    info: &crate::shader::ShaderInfo,
    buffers: &[&wgpu::Buffer],
) -> Result<(), String> {
    let name = &info.name;
    for used in &info.storage_bindings {
        let at = used.binding;
        if !used.read_only_storage {
            return Err(format!(
                "shader `{name}` @group(2) @binding({at}) is not a var<storage, read> buffer, \
                 which is all a material's storage buffers can fill (use a raw bind group)"
            ));
        }
        let Some(buffer) = buffers.get(at as usize) else {
            return Err(format!(
                "shader `{name}` reads @group(2) @binding({at}) but the material binds {} \
                 storage buffer(s)",
                buffers.len()
            ));
        };
        let (min, actual) = (used.min_size, buffer.size());
        if actual < min {
            return Err(format!(
                "shader `{name}` @group(2) @binding({at}) needs at least {min} bytes; the \
                 buffer bound there has {actual}"
            ));
        }
    }
    Ok(())
}

/// Whether the depth prepass can draw `material`'s depth ahead of the main
/// pass: a built-in shader (its vertex stage places the mesh and its
/// position output is invariant), opaque, depth tested and written with
/// `<=` (so the main pass passes where the prepass wrote), and no alpha
/// cutoff (no fragment is discarded, so the vertex stage alone gives the
/// depth).
fn prepass_eligible(material: &crate::material::Material) -> bool {
    let state = &material.render_state;
    let cutoff = material
        .pbr_params()
        .map(|p| p.alpha_cutoff)
        .or_else(|| material.standard_params().map(|p| p.alpha_cutoff));
    material.shader.is_builtin()
        && !state.blend.is_blended()
        && state.depth_test
        && state.depth_write
        && state.depth_compare == crate::material::DepthCompare::LessEqual
        // The shaders discard only when the cutoff is above 0.
        && cutoff.is_some_and(|c| c.is_nan() || c <= 0.0)
}
