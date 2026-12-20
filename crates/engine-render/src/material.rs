//! Materials: a shader, fixed-function render state and the resources bound
//! in bind groups 1 and 2.

use std::sync::Arc;

use engine_core::{AlphaMode, Color, MaterialDesc};

use crate::handle::{BufferHandle, ShaderHandle, TextureHandle};
use crate::shader::{MATERIAL_BUFFER_SLOTS, MATERIAL_TEXTURE_SLOTS, MAX_PARAMS_SIZE};
use crate::uniforms::{PBR_FLAG_NORMAL_MAP, PbrParams, StandardParams};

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
    /// (`ValidatedShader::with_msl_fragment`, feature `experimental-metal`).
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
    ///
    /// An opaque material that writes depth but no colour is a depth mask:
    /// an occluder, drawn before every other opaque draw whatever the order
    /// the nodes were added in and whether the depth prepass
    /// ([`RenderSettings::depth_prepass`](crate::RenderSettings::depth_prepass))
    /// runs, so it hides the opaque surfaces behind it in both cases.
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
/// A raw bind group is an exception to the scene being CPU-only: the scene
/// holds these two GPU objects, which belong to the device they were
/// created on and stay alive (with that device) until the material is
/// changed or removed. After [`Engine::recover_device`](crate::Engine::recover_device)
/// the application must build new ones and assign them
/// ([`Engine::device_generation`](crate::Engine::device_generation) says
/// when); the renderer re-creates everything else.
///
/// The renderer cannot check a raw bind group against its shader (sizes,
/// binding types, device) before drawing. If a frame that draws it fails
/// validation, the frame is not submitted and the material is reported and
/// skipped until it changes (see
/// [`Renderer::encode`](crate::Renderer::encode)).
///
/// Two raw bind groups are equal when they share the same layout and bind
/// group objects (`Arc` identity).
///
/// # Sealed
///
/// Making one takes the wgpu objects, so only owner or trusted code can
/// ([`RawBindGroup::new`]); once made, its objects cannot be read back. A
/// frame hook sees the scene, and every wgpu object leads to the device's
/// queue (see [`ext`](crate::ext#why-no-wgpu-object)), so the fields are
/// private:
///
/// ```compile_fail,E0451
/// use std::sync::Arc;
/// use engine_render::{wgpu, RawBindGroup};
///
/// fn make(layout: Arc<wgpu::BindGroupLayout>, group: Arc<wgpu::BindGroup>) -> RawBindGroup {
///     RawBindGroup { layout, group }
/// }
/// ```
///
/// ```
/// use std::sync::Arc;
/// use engine_render::{wgpu, RawBindGroup};
///
/// fn make(layout: Arc<wgpu::BindGroupLayout>, group: Arc<wgpu::BindGroup>) -> RawBindGroup {
///     RawBindGroup::new(layout, group)
/// }
/// ```
///
/// ```compile_fail,E0616
/// use std::sync::Arc;
/// use engine_render::{wgpu, Material};
///
/// fn leak(material: &Material) -> Option<Arc<wgpu::BindGroup>> {
///     material.raw_bind_group.as_ref().map(|raw| raw.group.clone())
/// }
/// ```
///
/// ```
/// use engine_render::{Material, RawBindGroup};
///
/// fn keep(material: &Material) -> Option<RawBindGroup> {
///     material.raw_bind_group.as_ref().map(|raw| raw.clone())
/// }
/// ```
#[derive(Clone, Debug)]
pub struct RawBindGroup {
    /// Layout the bind group was created with.
    pub(crate) layout: Arc<wgpu::BindGroupLayout>,
    /// The bind group.
    pub(crate) group: Arc<wgpu::BindGroup>,
}

impl RawBindGroup {
    /// A raw bind group of `group`, created with `layout`.
    pub fn new(layout: Arc<wgpu::BindGroupLayout>, group: Arc<wgpu::BindGroup>) -> Self {
        Self { layout, group }
    }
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
    /// [`MAX_PARAMS_SIZE`] (256) bytes. The built-in unlit and standard
    /// shaders read a [`StandardParams`], the PBR shader a
    /// [`PbrParams`](crate::PbrParams).
    pub params: Vec<u8>,
    /// Texture slots 0–3 (the built-in unlit and standard shaders sample
    /// slot 0, the PBR shader all four; see [`PbrMaterial`]).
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

    /// A metallic-roughness PBR material of `color`, a dielectric of
    /// roughness 0.5 (see [`PbrMaterial`] for the other parameters and
    /// textures). A colour with alpha < 1 selects [`BlendMode::AlphaBlend`].
    pub fn pbr(color: Color) -> Self {
        PbrMaterial::new(color).into_material()
    }

    /// A PBR material from a loader's [`MaterialDesc`] with only its base
    /// colour texture: `texture` is the scene texture created for
    /// `desc.base_color_texture`, if any. See
    /// [`Material::from_desc_with_textures`].
    pub fn from_desc(desc: &MaterialDesc, texture: Option<TextureHandle>) -> Self {
        Self::from_desc_with_textures(desc, [texture, None, None, None])
    }

    /// A PBR material ([`ShaderHandle::PBR`]) from a loader's
    /// [`MaterialDesc`]. `textures` are the scene textures created for the
    /// description's base colour, metallic-roughness, normal and occlusion
    /// textures, in that order (the shader's texture slots 0–3). Alpha mode
    /// `Blend` selects [`BlendMode::AlphaBlend`], `Mask` an alpha test, and
    /// `double_sided` turns back-face culling off.
    pub fn from_desc_with_textures(
        desc: &MaterialDesc,
        textures: [Option<TextureHandle>; MATERIAL_TEXTURE_SLOTS],
    ) -> Self {
        let [
            base_color_texture,
            metallic_roughness_texture,
            normal_texture,
            occlusion_texture,
        ] = textures;
        let mut material = PbrMaterial {
            base_color: desc.base_color,
            metallic: desc.metallic,
            roughness: desc.roughness,
            emissive: desc.emissive,
            normal_scale: desc.normal_scale,
            occlusion_strength: desc.occlusion_strength,
            alpha_cutoff: match desc.alpha_mode {
                AlphaMode::Mask(cutoff) => cutoff,
                AlphaMode::Opaque | AlphaMode::Blend => 0.0,
            },
            base_color_texture,
            metallic_roughness_texture,
            normal_texture,
            occlusion_texture,
        }
        .into_material();
        material.render_state = match desc.alpha_mode {
            AlphaMode::Blend => RenderState::blended(BlendMode::AlphaBlend),
            AlphaMode::Opaque | AlphaMode::Mask(_) => RenderState::default(),
        };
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
    /// binding). The shader must declare that binding `var<storage, read>`,
    /// and the buffer must be at least as large as the binding's minimum
    /// size ([`StorageBinding::min_size`](crate::shader::StorageBinding::min_size);
    /// a runtime-sized array counts one element). Otherwise the material is
    /// not drawn and the renderer reports
    /// [`SceneError::InvalidMaterial`](crate::SceneError::InvalidMaterial),
    /// again whenever the buffer is resized.
    #[must_use]
    pub fn with_buffer(mut self, buffer: BufferHandle) -> Self {
        self.buffers.push(buffer);
        self
    }

    /// Uses an application-built `@group(2)` bind group (see
    /// [`RawBindGroup`] for who owns it and what happens after a device
    /// loss).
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
    /// `params` is neither a [`StandardParams`] block nor, for
    /// [`ShaderHandle::PBR`], a [`PbrParams`] block).
    #[must_use]
    pub fn with_alpha_cutoff(mut self, cutoff: f32) -> Self {
        self.update_builtin_params(|p| p.alpha_cutoff = cutoff, |p| p.alpha_cutoff = cutoff);
        self
    }

    /// Sets the base colour of a built-in material (no effect if `params`
    /// is neither a [`StandardParams`] block nor, for
    /// [`ShaderHandle::PBR`], a [`PbrParams`] block).
    pub fn set_base_color(&mut self, color: Color) {
        let color = color.to_array();
        self.update_builtin_params(|p| p.base_color = color, |p| p.base_color = color);
    }

    pub(crate) fn base_color(&self) -> Option<[f32; 4]> {
        self.pbr_params()
            .map(|p| p.base_color)
            .or_else(|| self.standard_params().map(|p| p.base_color))
    }

    /// The parameter block read as [`StandardParams`], if it has that size.
    pub fn standard_params(&self) -> Option<StandardParams> {
        bytemuck::try_pod_read_unaligned(&self.params).ok()
    }

    /// The parameter block read as [`PbrParams`], if the material uses
    /// [`ShaderHandle::PBR`] and the block has that size.
    pub fn pbr_params(&self) -> Option<PbrParams> {
        if self.shader != ShaderHandle::PBR {
            return None;
        }
        bytemuck::try_pod_read_unaligned(&self.params).ok()
    }

    fn update_builtin_params(
        &mut self,
        standard: impl FnOnce(&mut StandardParams),
        pbr: impl FnOnce(&mut PbrParams),
    ) {
        if let Some(mut p) = self.pbr_params() {
            pbr(&mut p);
            self.params.copy_from_slice(bytemuck::bytes_of(&p));
        } else if let Some(mut p) = self.standard_params() {
            standard(&mut p);
            self.params.copy_from_slice(bytemuck::bytes_of(&p));
        }
    }

    /// Checks the CPU-side invariants: params size and alignment, slot
    /// counts, and that `buffers` and `raw_bind_group` are not both used.
    pub fn validate(&self) -> Result<(), String> {
        self.validate_with_params_len(self.params.len())
    }

    pub(crate) fn validate_with_params_len(&self, len: usize) -> Result<(), String> {
        if len > MAX_PARAMS_SIZE as usize {
            return Err(format!(
                "parameter block is {len} bytes (max {MAX_PARAMS_SIZE})"
            ));
        }
        if !len.is_multiple_of(16) {
            return Err(format!(
                "parameter block is {len} bytes, not a multiple of 16"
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

/// A material for the built-in metallic-roughness PBR shader
/// ([`ShaderHandle::PBR`], `shaders/pbr.wgsl`), built into a [`Material`]
/// with [`PbrMaterial::into_material`].
///
/// Texture slots: 0 base colour (sRGB colour), 1 metallic-roughness (linear
/// data: green = roughness, blue = metalness), 2 tangent-space normal map
/// (linear data), 3 ambient occlusion (linear data, red). Each factor
/// multiplies its texture; a slot left empty reads white, which leaves its
/// factor unchanged (and, for the normal map, means no normal map).
///
/// Normal maps use the mesh's tangents (`Tangent: Float32x4`, location 4;
/// see `MeshData::compute_tangents` and `MeshData::with_tangent_attribute`);
/// without them the shader derives a tangent frame from screen-space
/// derivatives, which is less smooth across triangles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PbrMaterial {
    /// Linear RGBA base colour.
    pub base_color: Color,
    /// Metalness, 0 (dielectric) to 1 (metal).
    pub metallic: f32,
    /// Perceptual roughness, 0 (mirror) to 1 (fully rough); values below
    /// 0.045 shade as 0.045.
    pub roughness: f32,
    /// Linear emitted colour (alpha ignored).
    pub emissive: Color,
    /// Scale of the normal map's x and y.
    pub normal_scale: f32,
    /// How much the occlusion texture darkens ambient light, 0 to 1.
    pub occlusion_strength: f32,
    /// Alpha-test threshold; 0 disables the test.
    pub alpha_cutoff: f32,
    /// Texture slot 0.
    pub base_color_texture: Option<TextureHandle>,
    /// Texture slot 1.
    pub metallic_roughness_texture: Option<TextureHandle>,
    /// Texture slot 2.
    pub normal_texture: Option<TextureHandle>,
    /// Texture slot 3.
    pub occlusion_texture: Option<TextureHandle>,
}

impl PbrMaterial {
    /// A dielectric of `base_color` with roughness 0.5, no emission and no
    /// textures.
    pub fn new(base_color: Color) -> Self {
        Self {
            base_color,
            metallic: 0.0,
            roughness: 0.5,
            emissive: Color::BLACK,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            alpha_cutoff: 0.0,
            base_color_texture: None,
            metallic_roughness_texture: None,
            normal_texture: None,
            occlusion_texture: None,
        }
    }

    /// The shader's parameter block.
    pub fn params(&self) -> PbrParams {
        PbrParams {
            base_color: self.base_color.to_array(),
            emissive: [self.emissive.r, self.emissive.g, self.emissive.b, 0.0],
            metallic: self.metallic,
            roughness: self.roughness,
            normal_scale: self.normal_scale,
            occlusion_strength: self.occlusion_strength,
            alpha_cutoff: self.alpha_cutoff,
            flags: if self.normal_texture.is_some() {
                PBR_FLAG_NORMAL_MAP
            } else {
                0
            },
            _pad: [0.0; 2],
        }
    }

    /// The material: [`ShaderHandle::PBR`], the parameter block and the four
    /// texture slots. A base colour with alpha < 1 selects
    /// [`BlendMode::AlphaBlend`].
    pub fn into_material(self) -> Material {
        let mut material = Material::custom(ShaderHandle::PBR).with_params_pod(&self.params());
        material.textures = [
            self.base_color_texture,
            self.metallic_roughness_texture,
            self.normal_texture,
            self.occlusion_texture,
        ];
        if self.base_color.a < 1.0 {
            material.render_state = RenderState::blended(BlendMode::AlphaBlend);
        }
        material
    }
}

impl From<PbrMaterial> for Material {
    fn from(material: PbrMaterial) -> Self {
        material.into_material()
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
        assert!(
            Material::custom(shader)
                .with_params(vec![0; 17])
                .validate()
                .is_err()
        );
        assert!(
            Material::custom(shader)
                .with_params(vec![0; 272])
                .validate()
                .is_err()
        );
        assert!(
            Material::custom(shader)
                .with_params(vec![0; 256])
                .validate()
                .is_ok()
        );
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
        assert_eq!(m.shader, ShaderHandle::PBR);
        assert_eq!(m.render_state.cull, CullMode::None);
        assert_eq!(m.pbr_params().unwrap().alpha_cutoff, 0.3);
        let blend = Material::from_desc(
            &MaterialDesc {
                alpha_mode: AlphaMode::Blend,
                ..MaterialDesc::default()
            },
            None,
        );
        assert!(blend.render_state.blend.is_blended());
    }

    #[test]
    fn pbr_materials_carry_their_parameters_and_textures() {
        let t = |i| Some(TextureHandle::from_raw_parts(i, 1));
        let desc = MaterialDesc {
            base_color: Color::new(0.5, 0.5, 0.5, 1.0),
            metallic: 0.8,
            roughness: 0.3,
            normal_scale: 0.5,
            occlusion_strength: 0.7,
            emissive: Color::rgb(1.0, 0.5, 0.25),
            ..MaterialDesc::default()
        };
        let m = Material::from_desc_with_textures(&desc, [t(1), t(2), t(3), t(4)]);
        assert_eq!(m.textures, [t(1), t(2), t(3), t(4)]);
        assert_eq!(m.params.len(), 64);
        let p = m.pbr_params().unwrap();
        assert_eq!((p.metallic, p.roughness), (0.8, 0.3));
        assert_eq!((p.normal_scale, p.occlusion_strength), (0.5, 0.7));
        assert_eq!(p.emissive, [1.0, 0.5, 0.25, 0.0]);
        assert_eq!(p.flags, PBR_FLAG_NORMAL_MAP);
        // Without a normal texture the flag is off.
        let plain = Material::from_desc(&desc, t(1));
        assert_eq!(plain.pbr_params().unwrap().flags, 0);
        // The shared setters edit the PBR block.
        let mut m = Material::pbr(Color::RED).with_alpha_cutoff(0.4);
        m.set_base_color(Color::BLUE);
        let p = m.pbr_params().unwrap();
        assert_eq!((p.base_color, p.alpha_cutoff), ([0.0, 0.0, 1.0, 1.0], 0.4));
        assert_eq!(p.roughness, 0.5);
        assert!(
            Material::pbr(Color::new(1.0, 1.0, 1.0, 0.5))
                .render_state
                .blend
                .is_blended()
        );
        assert!(m.validate().is_ok());
    }
}
