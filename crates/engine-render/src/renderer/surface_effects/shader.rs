//! Private derivatives of Standard, PBR and the two baked PBR variants.

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::ShaderError;
use crate::scene::baked::BakedMode;
use crate::scope;
use crate::shader::{PBR_WGSL, STANDARD_WGSL, ShaderInfo, reflect_material_shader};

use super::super::{baked, materials::cooked::replace};
use super::Mode;

const NAME: &str = "surface effects";
const UNIFORM_BYTES: u64 = size_of::<super::Params>() as u64;

#[derive(Default)]
pub(in crate::renderer) struct Cache {
    plain: Option<wgpu::BindGroupLayout>,
    baked: Option<wgpu::BindGroupLayout>,
    modules: HashMap<Mode, Variant>,
}

pub(in crate::renderer) struct Variant {
    pub(in crate::renderer) module: wgpu::ShaderModule,
    pub(in crate::renderer) info: Arc<ShaderInfo>,
}

impl Cache {
    pub(super) fn prepare(
        &mut self,
        device: &wgpu::Device,
        mode: Mode,
    ) -> Result<&wgpu::BindGroupLayout, ShaderError> {
        let reflected = match self.modules.entry(mode) {
            std::collections::hash_map::Entry::Occupied(_) => Ok(()),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let source = source(mode)?;
                let info = Arc::new(reflect_material_shader(NAME, &source)?);
                let (module, error) = scope::capture(device, || {
                    device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some(NAME),
                        source: wgpu::ShaderSource::Wgsl(source.into()),
                    })
                });
                match error {
                    Some(message) => Err(device_error(message)),
                    None => {
                        entry.insert(Variant { module, info });
                        Ok(())
                    }
                }
            }
        };
        reflected?;
        let slot = if mode.baked() {
            &mut self.baked
        } else {
            &mut self.plain
        };
        if let Some(layout) = slot {
            return Ok(layout);
        }
        let param = wgpu::BindGroupLayoutEntry {
            binding: 4,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: std::num::NonZeroU64::new(UNIFORM_BYTES),
            },
            count: None,
        };
        let (layout, error) = scope::capture(device, || {
            if mode.baked() {
                baked::layout_with(device, Some(param))
            } else {
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(NAME),
                    entries: &[param],
                })
            }
        });
        if let Some(message) = error {
            return Err(device_error(message));
        }
        Ok(slot.insert(layout))
    }

    pub(in crate::renderer) fn variant(&self, mode: Mode) -> Option<&Variant> {
        self.modules.get(&mode)
    }

    pub(in crate::renderer) fn layout(&self, mode: Mode) -> Option<&wgpu::BindGroupLayout> {
        if mode.baked() {
            self.baked.as_ref()
        } else {
            self.plain.as_ref()
        }
    }

    pub(in crate::renderer) fn layout_count(&self) -> usize {
        usize::from(self.plain.is_some()) + usize::from(self.baked.is_some())
    }
}

fn device_error(message: String) -> ShaderError {
    ShaderError::Device {
        name: NAME.to_owned(),
        message,
    }
}

fn source(mode: Mode) -> Result<String, ShaderError> {
    let mut source = match mode {
        Mode::Standard => {
            let mut source = STANDARD_WGSL.to_owned();
            replace(
                &mut source,
                "return vec4<f32>(base.rgb * light, base.a);",
                "return vec4<f32>(surface_fog(base.rgb * light, in.world_position, base.a), base.a);",
            )?;
            source
        }
        Mode::Pbr => PBR_WGSL.to_owned(),
        Mode::Baked(mode) => baked::source(mode)?,
    };
    if mode != Mode::Standard {
        patch_pbr(&mut source, mode)?;
    }
    source.push_str(include_str!("surface.wgsl"));
    Ok(source)
}

fn patch_pbr(source: &mut String, mode: Mode) -> Result<(), ShaderError> {
    const CUTOFF: &str = "    if material.alpha_cutoff > 0.0 && base.a < material.alpha_cutoff {\n        discard;\n    }";
    const ROUGHNESS: &str = "    let roughness = clamp(material.roughness * mr.g, 0.045, 1.0);";
    replace(source, CUTOFF, "")?;
    replace(source, ROUGHNESS, "")?;
    replace(
        source,
        "    let n = shading_normal(in, geometric, flip);",
        &format!(
            "    let n = shading_normal(in, geometric, flip);\n    let roughness = surface_roughness(clamp(material.roughness * mr.g, 0.045, 1.0), n);\n{CUTOFF}\n    if surface_settings.glass_ior_transmit.x != 0.0 {{\n        return thin_glass(in, front_facing, base, n, roughness);\n    }}"
        ),
    )?;
    replace(
        source,
        "return vec4<f32>(color, base.a);",
        "return vec4<f32>(surface_fog(color, in.world_position, base.a), base.a);",
    )?;
    let probe = if matches!(mode, Mode::Baked(BakedMode::Atlas | BakedMode::Grid)) {
        "baked_radiance(point, direction, roughness)"
    } else {
        "environment_radiance(direction, roughness)"
    };
    source.push_str(&format!(
        "\nfn surface_probe_radiance(point: vec3<f32>, direction: vec3<f32>, roughness: f32) -> vec3<f32> {{ return {probe}; }}\n"
    ));
    source.push_str(include_str!("../baked/glass.wgsl"));
    Ok(())
}
