//! Scene materials: the material entry and the [`Scene`] methods that add,
//! edit and remove materials.

use engine_core::Color;

use super::{ResourceChange, Scene};
use crate::error::SceneError;
use crate::handle::{MaterialHandle, TextureHandle};
use crate::material::{Material, RenderState};
use crate::shader::MATERIAL_TEXTURE_SLOTS;

pub(crate) struct MaterialEntry {
    pub material: Material,
    pub revision: u64,
    /// Last change that could affect bindings or their validation.
    pub binding_revision: u64,
}

impl Scene {
    /// Adds a material after checking its CPU-side invariants
    /// ([`Material::validate`]). Referenced resources are resolved at render
    /// time.
    pub fn add_material(&mut self, material: Material) -> Result<MaterialHandle, SceneError> {
        material.validate().map_err(SceneError::InvalidMaterial)?;
        let revision = self.bump_resource();
        let (index, generation) = self.materials.insert(MaterialEntry {
            material,
            revision,
            binding_revision: revision,
        });
        Ok(MaterialHandle::from_raw_parts(index, generation))
    }

    /// The material.
    pub fn material(&self, handle: MaterialHandle) -> Option<&Material> {
        Some(
            &self
                .materials
                .get(handle.index(), handle.generation())?
                .material,
        )
    }

    /// Mutable access to a material. Always marks the scene changed (bumps
    /// the revision), whether or not the caller changes anything; prefer
    /// [`Scene::set_material`] and the `set_material_*` setters in code that
    /// runs every tick. Invalid edits are reported at render time and the
    /// material's nodes are skipped.
    pub fn material_mut(&mut self, handle: MaterialHandle) -> Option<&mut Material> {
        self.mutate_material(handle, ResourceChange::Full)
    }

    fn mutate_material(
        &mut self,
        handle: MaterialHandle,
        change: ResourceChange,
    ) -> Option<&mut Material> {
        self.materials.get(handle.index(), handle.generation())?;
        let params_only = matches!(change, ResourceChange::MaterialParams);
        let revision = self.bump_resource_change(change);
        if !params_only {
            self.forget_cooked_material(handle);
        }
        let entry = self
            .materials
            .get_mut(handle.index(), handle.generation())?;
        entry.revision = revision;
        if !params_only {
            entry.binding_revision = revision;
        }
        Some(&mut entry.material)
    }

    /// Replaces a material after validating it. Returns whether it changed
    /// (an equal material changes nothing).
    pub fn set_material(
        &mut self,
        handle: MaterialHandle,
        material: Material,
    ) -> Result<bool, SceneError> {
        let current = self.material(handle).ok_or(SceneError::StaleHandle)?;
        if *current == material {
            return Ok(false);
        }
        material.validate().map_err(SceneError::InvalidMaterial)?;
        let slot = self.material_mut(handle).ok_or(SceneError::StaleHandle)?;
        *slot = material;
        Ok(true)
    }

    /// Sets the base colour of a built-in material (one whose parameter
    /// block is a [`StandardParams`](crate::StandardParams); see
    /// [`Material::set_base_color`]). Returns whether it changed: an equal
    /// colour, or a material without such a block, changes nothing.
    pub fn set_material_color(
        &mut self,
        handle: MaterialHandle,
        color: Color,
    ) -> Result<bool, SceneError> {
        let current = self.material(handle).ok_or(SceneError::StaleHandle)?;
        let Some(previous) = current.base_color() else {
            return Ok(false);
        };
        // Material equality compares the parameter bytes, including signed
        // zeros and the payloads of NaNs.
        if bytemuck::bytes_of(&previous) == bytemuck::bytes_of(&color.to_array()) {
            return Ok(false);
        }
        current.validate().map_err(SceneError::InvalidMaterial)?;
        let change = if current.raw_bind_group.is_some() {
            ResourceChange::Full
        } else {
            ResourceChange::MaterialParams
        };
        self.mutate_material(handle, change)
            .ok_or(SceneError::StaleHandle)?
            .set_base_color(color);
        Ok(true)
    }

    /// Replaces a material's parameter block (validated as by
    /// [`Material::validate`]). Returns whether it changed.
    pub fn set_material_params(
        &mut self,
        handle: MaterialHandle,
        params: Vec<u8>,
    ) -> Result<bool, SceneError> {
        let current = self.material(handle).ok_or(SceneError::StaleHandle)?;
        if current.params == params {
            return Ok(false);
        }
        current
            .validate_with_params_len(params.len())
            .map_err(SceneError::InvalidMaterial)?;
        let change = if current.params.len() == params.len() && current.raw_bind_group.is_none() {
            ResourceChange::MaterialParams
        } else {
            ResourceChange::Full
        };
        self.mutate_material(handle, change)
            .ok_or(SceneError::StaleHandle)?
            .params = params;
        Ok(true)
    }

    /// Sets (or clears) texture slot `slot` (0–3) of a material. Returns
    /// whether it changed.
    pub fn set_material_texture(
        &mut self,
        handle: MaterialHandle,
        slot: usize,
        texture: Option<TextureHandle>,
    ) -> Result<bool, SceneError> {
        if slot >= MATERIAL_TEXTURE_SLOTS {
            return Err(SceneError::InvalidMaterial(format!(
                "texture slot {slot} (allowed 0..{MATERIAL_TEXTURE_SLOTS})"
            )));
        }
        let current = self.material(handle).ok_or(SceneError::StaleHandle)?;
        if current.textures[slot] == texture {
            return Ok(false);
        }
        current.validate().map_err(SceneError::InvalidMaterial)?;
        self.material_mut(handle)
            .ok_or(SceneError::StaleHandle)?
            .textures[slot] = texture;
        Ok(true)
    }

    /// Sets a material's fixed-function state. Returns whether it changed.
    pub fn set_material_render_state(
        &mut self,
        handle: MaterialHandle,
        state: RenderState,
    ) -> Result<bool, SceneError> {
        let current = self.material(handle).ok_or(SceneError::StaleHandle)?;
        if current.render_state == state {
            return Ok(false);
        }
        current.validate().map_err(SceneError::InvalidMaterial)?;
        self.material_mut(handle)
            .ok_or(SceneError::StaleHandle)?
            .render_state = state;
        Ok(true)
    }

    /// Removes a material. Nodes still using it are skipped.
    pub fn remove_material(&mut self, handle: MaterialHandle) -> Result<(), SceneError> {
        self.materials
            .remove(handle.index(), handle.generation())
            .ok_or(SceneError::StaleHandle)?;
        self.forget_cooked_material(handle);
        self.remove_baked_receiver(handle);
        if let Some(requests) = &mut self.surface_effects {
            requests.glass.remove(&handle);
        }
        self.bump_removal();
        Ok(())
    }

    /// Number of live materials.
    pub fn material_count(&self) -> usize {
        self.materials.len()
    }
}
