//! Materials: a shader, fixed-function render state and the resources bound
//! in bind groups 1 and 2.

use std::sync::Arc;

use engine_core::{AlphaMode, Color, MaterialDesc};

use crate::handle::{BufferHandle, ShaderHandle, TextureHandle};
use crate::shader::{MATERIAL_BUFFER_SLOTS, MATERIAL_TEXTURE_SLOTS, MAX_PARAMS_SIZE};
use crate::uniforms::StandardParams;

/// Which triangle faces are discarded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum CullMode {
    /// Draw both faces.
    None,
    /// Discard back faces (the default).
    #[default]
    Back,
    /// Discard front faces.
    Front,
}

/// Winding order of front faces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum FrontFace {
    /// Counter-clockwise (the engine convention).
    #[default]
    Ccw,
    /// Clockwise.
    Cw,
}

/// Depth comparison function (the fragment passes if
/// `fragment_depth <op> stored_depth`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum DepthCompare {
    /// Never passes.
    Never,
    /// `<`.
    Less,
    /// `==`.
    Equal,
    /// `<=` (the default; depth is cleared to 1.0).
    #[default]
    LessEqual,
    /// `>`.
    Greater,
    /// `!=`.
    NotEqual,
    /// `>=`.
    GreaterEqual,
    /// Always passes.
    Always,
}

/// Colour blending.
///
/// [`BlendMode::Opaque`] creates pipelines **without** a blend state (on
/// tile-based GPUs any blend state, even "replace", disables hidden-surface
/// removal). All other modes are drawn after the opaque draws, sorted back
/// to front, with depth writes disabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum BlendMode {
    /// No blending; the fragment replaces the target (the default).
    #[default]
    Opaque,
    /// Straight-alpha "over": `src × a + dst × (1 − a)`.
    AlphaBlend,
    /// Premultiplied-alpha "over": `src + dst × (1 − a)`.
    Premultiplied,
    /// Additive: `src × a + dst`.
    Additive,
    /// **Experimental.** No fixed-function blending: the shader computes
    /// the final colour itself, typically from the colour already in the
    /// target, read by an MSL fragment stage
    /// ([`ValidatedShader::with_msl_fragment`](crate::shader::ValidatedShader::with_msl_fragment)).
    /// Drawn like the other blended modes: after opaque draws, back to
    /// front, without depth writes.
    Programmable,
}

impl BlendMode {
    /// Returns `true` for every mode except [`BlendMode::Opaque`].
    #[inline]
    pub fn is_blended(self) -> bool {
        self != BlendMode::Opaque
    }
}

/// Fixed-function pipeline state of a material.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RenderState {
    /// Face culling.
    pub cull: CullMode,
    /// Front-face winding.
    pub front_face: FrontFace,
    /// Test fragments against the depth buffer.
    pub depth_test: bool,
    /// Write depth (ignored, i.e. forced off, for blended materials).
    pub depth_write: bool,
    /// Depth comparison used when `depth_test` is on.
    pub depth_compare: DepthCompare,
    /// Colour blending.
    pub blend: BlendMode,
    /// Write colour (off for depth-only materials).
    pub color_write: bool,
}

impl Default for RenderState {
    /// Opaque, back-face culled, depth tested and written with `<=`.
    fn default() -> Self {
        Self {
            cull: CullMode::Back,
            front_face: FrontFace::Ccw,
            depth_test: true,
            depth_write: true,
            depth_compare: DepthCompare::LessEqual,
            blend: BlendMode::Opaque,
            color_write: true,
        }
    }
}

impl RenderState {
    /// The default opaque state.
    #[inline]
    pub fn opaque() -> Self {
        Self::default()
    }

    /// A blended state: depth tested, no depth writes.
    #[inline]
    pub fn blended(blend: BlendMode) -> Self {
        Self {
            blend,
            depth_write: false,
            ..Self::default()
        }
    }

    /// Whether depth is actually written (never for blended modes).
    #[inline]
    pub fn effective_depth_write(&self) -> bool {
        self.depth_write && !self.blend.is_blended()
    }
}

/// An application-built bind group for `@group(2)` together with its
/// layout (the pipeline layout needs the layout).
///
/// Raw bind groups belong to the device they were created on: after a
/// device loss the application must build and assign new ones.
///
/// Two raw bind groups are equal when they share the same layout and bind
/// group objects (`Arc` identity).
#[derive(Clone, Debug)]
pub struct RawBindGroup {
    /// Layout the bind group was created with.
    pub layout: Arc<wgpu::BindGroupLayout>,
    /// The bind group.
    pub group: Arc<wgpu::BindGroup>,
}

impl PartialEq for RawBindGroup {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.layout, &other.layout) && Arc::ptr_eq(&self.group, &other.group)
    }
}

impl Eq for RawBindGroup {}

/// How a surface is drawn: a shader, render state, a parameter block and
/// bound resources.
///
/// Bind group 1 holds the parameter block (`params`, at binding 0) and the
/// four texture/sampler pairs (bindings 1–8; empty slots bind a 1×1 white
/// texture). Bind group 2 holds either up to four application storage
/// buffers (`buffers`, read-only, binding *i* = `buffers[i]`) or an
/// application-built [`RawBindGroup`]; the two are mutually exclusive.
///
/// Materials compare equal field by field (raw bind groups by identity);
/// [`Scene`](crate::Scene)'s material setters use this to skip changes that
/// change nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Material {
    /// The shader (built-in or registered with
    /// [`Scene::add_shader`](crate::Scene::add_shader)).
    pub shader: ShaderHandle,
    /// Fixed-function state.
    pub render_state: RenderState,
    /// Opaque uniform parameter block: a multiple of 16 bytes, at most
    /// [`MAX_PARAMS_SIZE`] (256) bytes. The built-in shaders read a
    /// [`StandardParams`].
    pub params: Vec<u8>,
    /// Texture slots 0–3 (the built-in shaders sample slot 0).
    pub textures: [Option<TextureHandle>; MATERIAL_TEXTURE_SLOTS],
    /// Application storage buffers bound at `@group(2) @binding(i)`.
    pub buffers: Vec<BufferHandle>,
    /// Application-built `@group(2)` bind group.
    pub raw_bind_group: Option<RawBindGroup>,
}

impl Material {
    /// A material using `shader` with default render state and no
    /// parameters or resources.
    pub fn custom(shader: ShaderHandle) -> Self {
        Self {
            shader,
            render_state: RenderState::default(),
            params: Vec::new(),
            textures: [None; MATERIAL_TEXTURE_SLOTS],
            buffers: Vec::new(),
            raw_bind_group: None,
        }
    }

    fn builtin(shader: ShaderHandle, color: Color, texture: Option<TextureHandle>) -> Self {
        let mut material = Self::custom(shader).with_params_pod(&StandardParams::new(color));
        material.textures[0] = texture;
        if color.a < 1.0 {
            material.render_state = RenderState::blended(BlendMode::AlphaBlend);
        }
        material
    }

    /// Unlit, solid `color`. A colour with alpha < 1 selects
    /// [`BlendMode::AlphaBlend`].
    pub fn unlit(color: Color) -> Self {
        Self::builtin(ShaderHandle::UNLIT, color, None)
    }

    /// Unlit, `color` × `texture`.
    pub fn unlit_textured(color: Color, texture: TextureHandle) -> Self {
        Self::builtin(ShaderHandle::UNLIT, color, Some(texture))
    }

    /// Lambert-lit `color`. A colour with alpha < 1 selects
    /// [`BlendMode::AlphaBlend`].
    pub fn lit(color: Color) -> Self {
        Self::builtin(ShaderHandle::STANDARD, color, None)
    }

    /// Lambert-lit `color` × `texture`.
    pub fn lit_textured(color: Color, texture: TextureHandle) -> Self {
        Self::builtin(ShaderHandle::STANDARD, color, Some(texture))
    }

    /// A lit material from a loader's [`MaterialDesc`]; `texture` is the
    /// scene texture created for `desc.base_color_texture`, if any.
    pub fn from_desc(desc: &MaterialDesc, texture: Option<TextureHandle>) -> Self {
        let mut material = Self::builtin(ShaderHandle::STANDARD, desc.base_color, texture);
        material.render_state = match desc.alpha_mode {
            AlphaMode::Blend => RenderState::blended(BlendMode::AlphaBlend),
            AlphaMode::Opaque | AlphaMode::Mask(_) => RenderState::default(),
        };
        if let AlphaMode::Mask(cutoff) = desc.alpha_mode {
            material = material.with_alpha_cutoff(cutoff);
        }
        if desc.double_sided {
            material.render_state.cull = CullMode::None;
        }
        material
    }

    /// Replaces the parameter block with raw bytes.
    #[must_use]
    pub fn with_params(mut self, params: Vec<u8>) -> Self {
        self.params = params;
        self
    }

    /// Replaces the parameter block with the bytes of a `Pod` value.
    #[must_use]
    pub fn with_params_pod<T: bytemuck::Pod>(mut self, params: &T) -> Self {
        self.params = bytemuck::bytes_of(params).to_vec();
        self
    }

    /// Sets texture `slot` (0–3; out-of-range slots are ignored).
    #[must_use]
    pub fn with_texture(mut self, slot: usize, texture: TextureHandle) -> Self {
        if let Some(entry) = self.textures.get_mut(slot) {
            *entry = Some(texture);
        }
        self
    }

    /// Appends an application storage buffer (bound at the next `@group(2)`
    /// binding).
    #[must_use]
    pub fn with_buffer(mut self, buffer: BufferHandle) -> Self {
        self.buffers.push(buffer);
        self
    }

    /// Uses an application-built `@group(2)` bind group.
    #[must_use]
    pub fn with_raw_bind_group(mut self, group: RawBindGroup) -> Self {
        self.raw_bind_group = Some(group);
        self
    }

    /// Replaces the render state.
    #[must_use]
    pub fn with_render_state(mut self, state: RenderState) -> Self {
        self.render_state = state;
        self
    }

    /// Sets the blend mode; blended modes also disable depth writes.
    #[must_use]
    pub fn with_blend(mut self, blend: BlendMode) -> Self {
        self.render_state.blend = blend;
        if blend.is_blended() {
            self.render_state.depth_write = false;
        }
        self
    }

    /// Sets the cull mode.
    #[must_use]
    pub fn with_cull(mut self, cull: CullMode) -> Self {
        self.render_state.cull = cull;
        self
    }

    /// Draws both faces (`CullMode::None`).
    #[must_use]
    pub fn double_sided(self) -> Self {
        self.with_cull(CullMode::None)
    }

    /// Sets the alpha-test threshold of a built-in material (no effect if
    /// `params` is not a [`StandardParams`] block).
    #[must_use]
    pub fn with_alpha_cutoff(mut self, cutoff: f32) -> Self {
        self.update_standard_params(|p| p.alpha_cutoff = cutoff);
        self
    }

    /// Sets the base colour of a built-in material (no effect if `params`
    /// is not a [`StandardParams`] block).
    pub fn set_base_color(&mut self, color: Color) {
        self.update_standard_params(|p| p.base_color = color.to_array());
    }

    /// The parameter block read as [`StandardParams`], if it has that size.
    pub fn standard_params(&self) -> Option<StandardParams> {
        bytemuck::try_pod_read_unaligned(&self.params).ok()
    }

    fn update_standard_params(&mut self, f: impl FnOnce(&mut StandardParams)) {
        if let Some(mut p) = self.standard_params() {
            f(&mut p);
            self.params.copy_from_slice(bytemuck::bytes_of(&p));
        }
    }

    /// Checks the CPU-side invariants: params size and alignment, slot
    /// counts, and that `buffers` and `raw_bind_group` are not both used.
    pub fn validate(&self) -> Result<(), String> {
        if self.params.len() > MAX_PARAMS_SIZE as usize {
            return Err(format!(
                "parameter block is {} bytes (max {MAX_PARAMS_SIZE})",
                self.params.len()
            ));
        }
        if !self.params.len().is_multiple_of(16) {
            return Err(format!(
                "parameter block is {} bytes, not a multiple of 16",
                self.params.len()
            ));
        }
        if self.buffers.len() > MATERIAL_BUFFER_SLOTS {
            return Err(format!(
                "{} storage buffers (max {MATERIAL_BUFFER_SLOTS})",
                self.buffers.len()
            ));
        }
        if !self.buffers.is_empty() && self.raw_bind_group.is_some() {
            return Err("`buffers` and `raw_bind_group` are mutually exclusive".to_owned());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructors_fill_standard_params() {
        let m = Material::lit(Color::RED);
        assert_eq!(m.shader, ShaderHandle::STANDARD);
        assert_eq!(m.params.len(), 32);
        assert_eq!(
            m.standard_params().unwrap().base_color,
            [1.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(m.render_state.blend, BlendMode::Opaque);
        assert!(m.validate().is_ok());

        let t = Material::unlit(Color::new(1.0, 1.0, 1.0, 0.5));
        assert_eq!(t.shader, ShaderHandle::UNLIT);
        assert_eq!(t.render_state.blend, BlendMode::AlphaBlend);
        assert!(!t.render_state.effective_depth_write());

        let mut c = Material::lit(Color::WHITE).with_alpha_cutoff(0.5);
        c.set_base_color(Color::BLUE);
        let p = c.standard_params().unwrap();
        assert_eq!(p.alpha_cutoff, 0.5);
        assert_eq!(p.base_color, [0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn validation_rules() {
        let shader = ShaderHandle::UNLIT;
        assert!(Material::custom(shader)
            .with_params(vec![0; 17])
            .validate()
            .is_err());
        assert!(Material::custom(shader)
            .with_params(vec![0; 272])
            .validate()
            .is_err());
        assert!(Material::custom(shader)
            .with_params(vec![0; 256])
            .validate()
            .is_ok());
        let b = BufferHandle::from_raw_parts(0, 1);
        let five = (0..5).fold(Material::custom(shader), |m, _| m.with_buffer(b));
        assert!(five.validate().is_err());
    }

    #[test]
    fn from_desc_maps_alpha_and_sides() {
        let desc = MaterialDesc {
            alpha_mode: AlphaMode::Mask(0.3),
            double_sided: true,
            ..MaterialDesc::default()
        };
        let m = Material::from_desc(&desc, None);
        assert_eq!(m.render_state.cull, CullMode::None);
        assert_eq!(m.standard_params().unwrap().alpha_cutoff, 0.3);
        let blend = Material::from_desc(
            &MaterialDesc {
                alpha_mode: AlphaMode::Blend,
                ..MaterialDesc::default()
            },
            None,
        );
        assert!(blend.render_state.blend.is_blended());
    }
}
