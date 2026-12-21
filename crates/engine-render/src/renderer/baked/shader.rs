//! The baked pipeline derives from the ordinary PBR module.

use std::sync::Arc;

use crate::error::ShaderError;
use crate::scene::baked::BakedMode;
use crate::scope;
use crate::shader::{PBR_WGSL, ShaderInfo, reflect_material_shader};

use super::super::materials::cooked::replace;
use super::resources::group_layout;

const NAME: &str = "baked PBR";
const PBR_ENVIRONMENT: &str = r#"    if environment_enabled() {
        let split = environment_split_sum(n_dot_v, roughness);
        let reflected = environment_radiance(reflect(-v, n), roughness);
        ambient += occlusion
            * (diffuse_color * environment_irradiance(n) + reflected * (f0 * split.x + split.y));
    }"#;

pub(in crate::renderer) struct Pipeline {
    pub(in crate::renderer) layout: wgpu::BindGroupLayout,
    atlas: Variant,
    grid: Variant,
}

pub(in crate::renderer) struct Variant {
    pub(in crate::renderer) module: wgpu::ShaderModule,
    pub(in crate::renderer) info: Arc<ShaderInfo>,
}

impl Pipeline {
    pub(super) fn new(device: &wgpu::Device) -> Result<Self, ShaderError> {
        let (layout, error) = scope::capture(device, || group_layout(device));
        if let Some(message) = error {
            return Err(ShaderError::Device {
                name: NAME.to_owned(),
                message,
            });
        }
        Ok(Self {
            layout,
            atlas: Variant::new(device, BakedMode::Atlas)?,
            grid: Variant::new(device, BakedMode::Grid)?,
        })
    }

    pub(in crate::renderer) fn variant(&self, mode: BakedMode) -> &Variant {
        match mode {
            BakedMode::Atlas => &self.atlas,
            BakedMode::Grid => &self.grid,
        }
    }
}

impl Variant {
    fn new(device: &wgpu::Device, mode: BakedMode) -> Result<Self, ShaderError> {
        let source = source(mode)?;
        let info = Arc::new(reflect_material_shader(NAME, &source)?);
        let (module, error) = scope::capture(device, || {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(NAME),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        });
        if let Some(message) = error {
            return Err(ShaderError::Device {
                name: NAME.to_owned(),
                message,
            });
        }
        Ok(Self { module, info })
    }
}

pub(in crate::renderer) fn source(mode: BakedMode) -> Result<String, ShaderError> {
    let mut source = PBR_WGSL.to_owned();
    let (uv1, uses_atlas) = match mode {
        BakedMode::Atlas => {
            replace(
                &mut source,
                "    @location(4) tangent: vec4<f32>,",
                "    @location(4) tangent: vec4<f32>,\n    @location(5) uv1: vec2<f32>,",
            )?;
            replace(
                &mut source,
                "    @location(4) world_tangent: vec4<f32>,",
                "    @location(4) world_tangent: vec4<f32>,\n    @location(5) uv1: vec2<f32>,",
            )?;
            replace(
                &mut source,
                "    out.uv = vertex.uv;",
                "    out.uv = vertex.uv;\n    out.uv1 = vertex.uv1;",
            )?;
            ("in.uv1", true)
        }
        BakedMode::Grid => ("vec2<f32>(0.0)", false),
    };
    let replacement = format!(
        r#"
    var local_irradiance = environment_irradiance(n);
    if !BAKED_USE_ATLAS || front_facing {{
        local_irradiance = baked_diffuse({uv1}, in.world_position, n);
    }}
    let reflected = baked_radiance(in.world_position, reflect(-v, n), roughness);
    var reflectance = environment_brdf(f0, roughness, n_dot_v);
    if environment_enabled() {{
        let split = environment_split_sum(n_dot_v, roughness);
        reflectance = f0 * split.x + split.y;
    }}
    ambient += occlusion * (diffuse_color * local_irradiance + reflected * reflectance);"#
    );
    replace(&mut source, PBR_ENVIRONMENT, &replacement)?;
    source.push_str(&format!("\nconst BAKED_USE_ATLAS: bool = {uses_atlas};\n"));
    source.push_str(include_str!("lighting.wgsl"));
    Ok(source)
}
