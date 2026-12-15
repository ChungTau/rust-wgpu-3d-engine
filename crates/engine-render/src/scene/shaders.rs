//! Scene shaders: the shader entry, the built-in shaders and the [`Scene`]
//! methods that register and remove material shaders.

use std::sync::Arc;

use super::Scene;
use crate::error::{SceneError, ShaderError};
use crate::handle::ShaderHandle;
use crate::shader::{self, ShaderInfo};

pub(crate) struct ShaderEntry {
    pub source: Arc<str>,
    pub info: Arc<ShaderInfo>,
    /// Experimental MSL fragment stage replacing the WGSL one.
    pub msl_fragment: Option<Arc<str>>,
}

pub(super) fn builtin_entry(builtin: shader::Builtin) -> ShaderEntry {
    let (name, source) = (builtin.name(), builtin.source());
    // The built-in shaders are validated by unit tests; should reflection
    // ever fail, the entry still exists and the device reports the error.
    let info = shader::builtin_info(builtin)
        .cloned()
        .unwrap_or_else(|_| ShaderInfo {
            name: name.to_owned(),
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_main".to_owned()),
            ..ShaderInfo::default()
        });
    ShaderEntry {
        source: Arc::from(source),
        info: Arc::new(info),
        msl_fragment: None,
    }
}

impl Scene {
    /// Registers a WGSL material shader. The source is parsed and
    /// validated immediately on the CPU and checked against the engine
    /// interface (see `shaders/standard.wgsl`), so invalid WGSL is an
    /// error here and never reaches a device.
    pub fn add_shader(&mut self, name: &str, wgsl: &str) -> Result<ShaderHandle, ShaderError> {
        Ok(self.add_validated_shader(shader::ValidatedShader::new(name, wgsl)?))
    }

    /// Registers a material shader that was validated already, possibly on
    /// another thread (see [`ValidatedShader`](shader::ValidatedShader)).
    /// Cannot fail.
    pub fn add_validated_shader(&mut self, shader: shader::ValidatedShader) -> ShaderHandle {
        let (source, info, msl_fragment) = shader.into_parts();
        self.bump_resource();
        let (index, generation) = self.shaders.insert(ShaderEntry {
            source,
            info: Arc::new(info),
            msl_fragment,
        });
        ShaderHandle::from_raw_parts(index, generation)
    }

    /// **Experimental.** Registers a shader with a WGSL vertex stage and an
    /// MSL fragment stage; see
    /// [`ValidatedShader::with_msl_fragment`](shader::ValidatedShader::with_msl_fragment).
    ///
    /// # Safety
    ///
    /// As for [`ValidatedShader::with_msl_fragment`](shader::ValidatedShader::with_msl_fragment):
    /// nothing checks the MSL. Compile failure is not a safety violation
    /// (it is reported and the shader's materials are skipped); the caller
    /// guarantees that the fragment matches the WGSL vertex outputs and the
    /// engine's resource slots, that every resource access stays within what
    /// is bound, and that the source is trusted.
    ///
    /// Requires the `experimental-metal` feature; outside the semver
    /// guarantees.
    #[cfg(feature = "experimental-metal")]
    #[allow(unsafe_code)]
    pub unsafe fn add_shader_with_msl_fragment(
        &mut self,
        name: &str,
        wgsl: &str,
        msl: &str,
    ) -> Result<ShaderHandle, ShaderError> {
        // SAFETY: the caller's guarantee about `msl` is passed on unchanged.
        let shader = unsafe { shader::ValidatedShader::with_msl_fragment(name, wgsl, msl) }?;
        Ok(self.add_validated_shader(shader))
    }

    /// Removes a registered shader (built-ins cannot be removed).
    /// Materials still using it are skipped.
    pub fn remove_shader(&mut self, handle: ShaderHandle) -> Result<(), SceneError> {
        if handle.is_builtin() {
            return Err(SceneError::BuiltinShader);
        }
        self.shaders
            .remove(handle.index(), handle.generation())
            .ok_or(SceneError::StaleHandle)?;
        self.bump_removal();
        Ok(())
    }

    /// Reflection data of a shader.
    pub fn shader_info(&self, handle: ShaderHandle) -> Option<&ShaderInfo> {
        Some(&self.shaders.get(handle.index(), handle.generation())?.info)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtins_exist_and_cannot_be_removed() {
        let mut scene = Scene::new();
        assert!(scene.shader_info(ShaderHandle::UNLIT).is_some());
        assert_eq!(scene.shader_info(ShaderHandle::PBR).unwrap().name, "pbr");
        assert_eq!(
            scene.remove_shader(ShaderHandle::PBR),
            Err(SceneError::BuiltinShader)
        );
        assert_eq!(
            scene.shader_info(ShaderHandle::STANDARD).unwrap().name,
            "standard"
        );
        assert_eq!(
            scene.remove_shader(ShaderHandle::STANDARD),
            Err(SceneError::BuiltinShader)
        );
    }
}
