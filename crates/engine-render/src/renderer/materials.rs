//! Realising materials on the device: the parameter buffer and the
//! `@group(1)` / `@group(2)` bind groups of every scene material.

pub(super) mod cooked;
pub(in crate::renderer) mod unlit_table;

use std::sync::Arc;

use cooked::CookedMaterial;

use super::Renderer;
use super::mirrors::{
    BufferPin, Group2Bind, MaterialGpu, MaterialMirror, MaterialPins, ResourceArena, ShaderMirror,
    lookup, slot,
};
use super::shared::{Core, create_buffer};
use crate::error::{RenderError, ShaderError};
use crate::handle::{MaterialHandle, ShaderHandle};
use crate::pipeline::{self, CookedShaderKey, Group2Key, MaterialLayout};
use crate::scene::{MaterialEntry, Scene};
use crate::shader::{MATERIAL_BUFFER_SLOTS, MATERIAL_TEXTURE_SLOTS, MAX_PARAMS_SIZE};
use crate::upload::UploadQueue;

// A failed mirror can remember an unrepresentable length, distinct from every
// validated material length.
const _: () = assert!(MAX_PARAMS_SIZE < u16::MAX as u32);

struct MaterialDetails {
    cooked: Option<CookedMaterial>,
    private_group: Option<(Group2Key, wgpu::BindGroup)>,
}

impl Renderer {
    pub(super) fn sync_materials(
        &mut self,
        device: &wgpu::Device,
        scene: &Scene,
        uploads: &mut UploadQueue,
        full: bool,
    ) {
        self.mirrors.instrumentation.scan(ResourceArena::Materials);
        let Some(core) = self.core.as_ref() else {
            return;
        };
        let use_table = self.wants_unlit_table(device, scene);
        let mut errors = Vec::new();
        for (index, generation, entry) in scene.materials.iter() {
            // In-place writes to other arenas preserve binding identities.
            if !full
                && lookup(&self.mirrors.materials, index, generation, |m| m.generation)
                    .is_some_and(|m| m.revision == entry.revision)
            {
                continue;
            }
            let material = &entry.material;
            let compatible = (use_table || self.mirrors.deferred_unlit_params)
                && unlit_table::compatible(material);
            let table_material = use_table && compatible;
            // Parameter-only updates keep pipeline identity. A deferred
            // mirror stays deferred across a path switch until preparation
            // can stage its latest parameters successfully.
            if compatible
                && let Some(mirror) = self
                    .mirrors
                    .materials
                    .get_mut(index as usize)
                    .and_then(Option::as_mut)
                && mirror.generation == generation
                && mirror.binding_revision == entry.binding_revision
                && mirror.params_len as usize == unlit_table::PARAMS_BYTES
                && let Some(gpu) = &mut mirror.gpu
                && gpu.cooked_epoch().is_none()
                && (use_table || gpu.has_deferred_unlit())
            {
                if mirror.revision != entry.revision {
                    mirror.revision = entry.revision;
                    mirror.legacy_params_dirty = true;
                    self.mirrors.deferred_unlit_params = true;
                    gpu.prepass = prepass_eligible(material);
                }
                continue;
            }
            let mut cooked = if self.streaming.is_some()
                && matches!(material.shader, ShaderHandle::PBR | ShaderHandle::UNLIT)
            {
                self.cooked_slots(scene, MaterialHandle::from_raw_parts(index, generation))
            } else {
                None
            };
            let mut emissive_unavailable = false;
            if let Some(slots) = &mut cooked
                && slots.slots[4].is_some()
                && !pipeline::supports_cooked_emissive(&device.limits())
            {
                slots.slots[4] = None;
                emissive_unavailable = true;
            }
            let cooked_epoch = cooked.as_ref().map(|current| current.epoch);
            let private_group = if cooked.is_none() {
                let handle = MaterialHandle::from_raw_parts(index, generation);
                let surface = self
                    .surface
                    .as_deref()
                    .and_then(|state| state.binding(handle));
                surface
                    .map(|(mode, group)| (Group2Key::Surface(mode), group.clone()))
                    .or_else(|| {
                        self.baked
                            .as_deref()
                            .and_then(|state| state.binding(handle))
                            .map(|(mode, group)| (Group2Key::Baked(mode), group.clone()))
                    })
            } else {
                None
            };
            let mut deps = [0u64; 8];
            for (i, t) in material.textures.iter().enumerate() {
                deps[i] = t
                    .and_then(|h| {
                        lookup(&self.mirrors.textures, h.index(), h.generation(), |m| {
                            m.generation
                        })
                    })
                    .map_or(0, |m| m.epoch);
                if let Some((_, _, sampled)) =
                    cooked.as_ref().and_then(|slots| slots.slots[i].as_ref())
                {
                    deps[i] = sampled.epoch;
                }
            }
            for (i, b) in material.buffers.iter().take(4).enumerate() {
                deps[4 + i] = self.material_buffer(*b).map_or(0, |(m, _)| m.epoch);
            }
            // A removed shader (or a new one in its slot) rebuilds the
            // material, which then fails and is skipped by the draws.
            let shader_present = lookup(
                &self.mirrors.shaders,
                material.shader.index(),
                material.shader.generation(),
                |m| m.generation,
            )
            .is_some();
            if let Some(m) = lookup(&self.mirrors.materials, index, generation, |m| m.generation) {
                let previous_epoch = m.gpu.as_ref().and_then(MaterialGpu::cooked_epoch);
                let same_selection = previous_epoch == cooked_epoch
                    || (m.binding_revision == entry.binding_revision
                        && m.gpu
                            .as_ref()
                            .is_some_and(|gpu| gpu.cooked_matches(cooked.as_ref())));
                let params_changed = m.revision != entry.revision;
                if same_selection
                    && m.gpu.as_ref().map_or(private_group.is_none(), |gpu| {
                        gpu.private_group_matches(private_group.as_ref())
                    })
                    && m.deps == deps
                    && m.shader_present == shader_present
                    && (!params_changed
                        || ((!full || cooked_epoch.is_some()) && m.stage_params(entry, uploads)))
                {
                    if let Some(m) = &mut self.mirrors.materials[index as usize] {
                        if !params_changed && previous_epoch == cooked_epoch {
                            continue;
                        }
                        m.revision = entry.revision;
                        if params_changed {
                            m.legacy_params_dirty = false;
                        }
                        if let Some(gpu) = &mut m.gpu {
                            if params_changed {
                                gpu.prepass = prepass_eligible(material);
                            }
                            if let Some(epoch) = cooked_epoch {
                                gpu.refresh_cooked_epoch(epoch);
                            }
                        }
                    }
                    continue;
                }
            }
            let cooked = cooked
                .map(|slots| CookedMaterial::capture(device, material.shader, slots))
                .transpose();
            let previous = slot(&mut self.mirrors.materials, index)
                .take()
                .filter(|m| m.generation == generation);
            // A material whose raw bind group was in a frame that failed
            // validation stays skipped (reported then) until it changes.
            let mut quarantined = false;
            if !self.quarantine.is_empty() {
                let current = (index, generation, entry.revision);
                self.quarantine.retain(|q| q.0 != index || *q == current);
                quarantined = self.quarantine.contains(&current);
            }
            let mut params = previous.and_then(|m| m.params);
            if emissive_unavailable && !quarantined {
                errors.push(RenderError::Shader(ShaderError::Interface {
                    name: "cooked PBR".to_owned(),
                    message: format!("material {index}: device limits prevent sampling the cooked emissive map; using its emissive factor"),
                }));
            }
            let gpu = if quarantined {
                None
            } else {
                let built = cooked
                    .and_then(|cooked| {
                        if let Some(material) = &cooked {
                            let cache = self.pipelines.cooked.get_or_insert_with(Default::default);
                            material.prepare(cache, device)?;
                        }
                        Ok(cooked)
                    })
                    .map_err(RenderError::Shader)
                    .and_then(|cooked| {
                        let built = if table_material
                            && params.is_none()
                            && cooked.is_none()
                            && private_group.is_none()
                        {
                            self.validate_material_shader(material).and_then(|shader| {
                                check_group2(&shader.info, &Group2Key::None)?;
                                Ok(MaterialGpu::deferred_unlit(
                                    material.render_state,
                                    self.pipelines.epoch,
                                    prepass_eligible(material),
                                ))
                            })
                        } else {
                            self.build_material(
                                device,
                                core,
                                material,
                                params.get_or_insert_with(|| create_material_params(device)),
                                (!table_material).then_some(&mut *uploads),
                                MaterialDetails {
                                    cooked,
                                    private_group,
                                },
                            )
                        };
                        built.map_err(|message| {
                            RenderError::Scene(crate::error::SceneError::InvalidMaterial(format!(
                                "material {index}: {message}"
                            )))
                        })
                    });
                match built {
                    Ok(gpu) => Some(gpu),
                    Err(error) => {
                        errors.push(error);
                        None
                    }
                }
            };
            let legacy_params_dirty = gpu.is_some() && table_material;
            self.mirrors.deferred_unlit_params |= legacy_params_dirty;
            self.mirrors.materials[index as usize] = Some(MaterialMirror {
                generation,
                revision: entry.revision,
                binding_revision: entry.binding_revision,
                params_len: u16::try_from(material.params.len()).unwrap_or(u16::MAX),
                shader_present,
                legacy_params_dirty,
                deps,
                params,
                gpu,
            });
        }
        for e in errors {
            self.record(e);
        }
    }

    fn validate_material_shader(
        &self,
        material: &crate::material::Material,
    ) -> Result<&ShaderMirror, String> {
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
        if let Some(size) = shader.info.params_size
            && (material.params.len() as u32) < size
        {
            return Err(format!(
                "shader `{}` reads {size} parameter bytes but the material has {}",
                shader.info.name,
                material.params.len()
            ));
        }
        Ok(shader)
    }

    fn build_material(
        &self,
        device: &wgpu::Device,
        core: &Core,
        material: &crate::material::Material,
        params: &wgpu::Buffer,
        uploads: Option<&mut UploadQueue>,
        details: MaterialDetails,
    ) -> Result<MaterialGpu, String> {
        let MaterialDetails {
            cooked,
            private_group,
        } = details;
        let shader = self.validate_material_shader(material)?;
        if !material.params.is_empty()
            && let Some(uploads) = uploads
        {
            uploads
                .stage_buffer(params, 0, &material.params)
                .map_err(|e| e.to_string())?;
        }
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
        let variant = cooked
            .as_ref()
            .map_or(CookedShaderKey::Public, |c| c.shader);
        let shape = MaterialLayout::for_shader(
            material.shader,
            variant,
            material.raw_bind_group.is_some() || !material.buffers.is_empty(),
        );
        let cache = self.pipelines.cooked.as_deref();
        let layout = match shape {
            MaterialLayout::Public => &core.material_layout,
            MaterialLayout::UnlitFiltered => core.unlit_material_layout(device),
            _ => cache
                .and_then(|cache| cache.layout(shape))
                .ok_or("missing cooked material bind group layout")?,
        };
        for i in 0..shape.texture_slots() {
            let selected = cooked.as_ref().and_then(|c| c.slots[i].as_ref());
            // A private slot beyond the public layout is present only when
            // its texture is resident. Ordinary slots retain their fallback.
            let view = selected
                .map(|slot| &slot.view)
                .or_else(|| views.get(i).copied())
                .ok_or("missing cooked material view")?;
            entries.push(wgpu::BindGroupEntry {
                binding: 1 + 2 * i as u32,
                resource: wgpu::BindingResource::TextureView(view),
            });
            if shape != MaterialLayout::PreviewLoad {
                let sampler = selected
                    .and_then(|slot| cache.map(|cache| cache.sampler(slot.sampler)))
                    .or_else(|| samplers.get(i).copied())
                    .ok_or("missing cooked material sampler")?;
                entries.push(wgpu::BindGroupEntry {
                    binding: 2 + 2 * i as u32,
                    resource: wgpu::BindingResource::Sampler(sampler),
                });
            }
        }
        self.mirrors.instrumentation.material_bind_group_created();
        let descriptor = wgpu::BindGroupDescriptor {
            label: Some("material"),
            layout,
            entries: &entries,
        };
        let group1 = if cooked.is_some() {
            let (group, error) =
                crate::scope::capture(device, || device.create_bind_group(&descriptor));
            if let Some(message) = error {
                return Err(message);
            }
            group
        } else {
            device.create_bind_group(&descriptor)
        };

        let mut pins = [const { None }; MATERIAL_BUFFER_SLOTS];
        let (group2, group2_key) = if let Some(raw) = &material.raw_bind_group {
            (
                Group2Bind::Raw(Arc::clone(&raw.group)),
                Group2Key::Raw((*raw.layout).clone()),
            )
        } else if !material.buffers.is_empty() {
            let mut buffers = Vec::with_capacity(material.buffers.len());
            for (i, b) in material.buffers.iter().enumerate() {
                let (m, lease) = self
                    .material_buffer(*b)
                    .ok_or_else(|| format!("storage buffer {i} does not exist"))?;
                if let Some(lease) = lease {
                    pins[i] = Some(BufferPin {
                        handle: *b,
                        lease: lease.clone(),
                    });
                }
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
            self.mirrors.instrumentation.material_bind_group_created();
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("material storage buffers"),
                layout,
                entries: &entries,
            });
            (Group2Bind::Owned(group), Group2Key::Buffers(count))
        } else if let Some((key, group)) = private_group {
            (Group2Bind::Owned(group), key)
        } else {
            (Group2Bind::None, Group2Key::None)
        };
        check_group2(&shader.info, &group2_key)?;
        Ok(MaterialGpu::new(
            material.shader,
            material.render_state,
            group1,
            (group2, group2_key),
            MaterialPins {
                buffers: pins,
                cooked: cooked.map(CookedMaterial::into_pins),
            },
            self.pipelines.epoch,
            prepass_eligible(material),
        ))
    }
}

fn check_group2(info: &crate::shader::ShaderInfo, key: &Group2Key) -> Result<(), String> {
    if info.uses_group2 && *key == Group2Key::None {
        return Err(format!(
            "shader `{}` uses @group(2) but the material binds no buffers or bind group",
            info.name
        ));
    }
    Ok(())
}

fn create_material_params(device: &wgpu::Device) -> wgpu::Buffer {
    create_buffer(
        device,
        "material params",
        u64::from(MAX_PARAMS_SIZE),
        wgpu::BufferUsages::UNIFORM,
    )
}

impl MaterialMirror {
    fn stage_params(&self, entry: &MaterialEntry, uploads: &mut UploadQueue) -> bool {
        let material = &entry.material;
        let (Some(_), Some(params)) = (&self.gpu, &self.params) else {
            return false;
        };
        // A successfully built mirror validated this length against the
        // same shader. Arbitrary edits change binding_revision.
        self.binding_revision == entry.binding_revision
            && usize::from(self.params_len) == material.params.len()
            && material.raw_bind_group.is_none()
            && uploads.stage_buffer(params, 0, &material.params).is_ok()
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

#[cfg(test)]
mod tests;
