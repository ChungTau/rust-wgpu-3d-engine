//! Private material shader variants and manifest samplers for resident textures.

use std::collections::HashMap;

use crate::error::ShaderError;
use crate::pipeline::{self, CookedShaderKey, MaterialLayout};
use crate::shader::{self, PBR_WGSL, UNLIT_WGSL};
use crate::streaming::codec::{Decode, NativeEncoding, Sampling, TextureFormat};
use crate::streaming::manifest::{MagFilter, MinFilter, Sampler, WrapMode};

const SHADER_NAME: &str = "cooked material";
const PBR_NORMAL: &str =
    "var m = textureSample(normal_texture, normal_sampler, in.uv).xyz * 2.0 - vec3<f32>(1.0);";
const NORMAL_XY: &str =
    "let xy = textureSample(normal_texture, normal_sampler, in.uv).rg * 2.0 - vec2<f32>(1.0);
    var m = vec3<f32>(xy, sqrt(max(0.0, 1.0 - dot(xy, xy))));";
const PBR_OCCLUSION_SAMPLER: &str = "@group(1) @binding(8) var occlusion_sampler: sampler;";
const PBR_EMISSIVE_SAMPLERS: &str = "@group(1) @binding(8) var occlusion_sampler: sampler;
@group(1) @binding(9) var emissive_texture: texture_2d<f32>;
@group(1) @binding(10) var emissive_sampler: sampler;";
const PBR_BASE_SAMPLE: &str = "let texel = textureSample(base_texture, base_sampler, in.uv);";
const PBR_EMISSIVE_SAMPLE: &str = "let texel = textureSample(base_texture, base_sampler, in.uv);
    let emissive = textureSample(emissive_texture, emissive_sampler, in.uv).rgb * material.emissive.rgb;";
const UNLIT_SAMPLE: &str = "let texel = textureSample(base_texture, base_sampler, in.uv);";
const PREVIEW_LOAD: &str = "let size = vec2<i32>(textureDimensions(base_texture, 0));
    let at = min(vec2<i32>(clamp(in.uv, vec2<f32>(0.0), vec2<f32>(1.0)) * vec2<f32>(size)), size - vec2<i32>(1));
    let texel = textureLoad(base_texture, at, 0);";

#[derive(Default)]
pub(in crate::renderer) struct CookedCache {
    layouts: HashMap<MaterialLayout, Result<wgpu::BindGroupLayout, ShaderError>>,
    modules: HashMap<CookedShaderKey, Result<wgpu::ShaderModule, ShaderError>>,
    samplers: HashMap<SamplerKey, wgpu::Sampler>,
}

impl CookedCache {
    pub(in crate::renderer) fn prepare(
        &mut self,
        device: &wgpu::Device,
        key: CookedShaderKey,
    ) -> Result<(), ShaderError> {
        let shape = key.layout();
        if shape != MaterialLayout::Public {
            self.layouts
                .entry(shape)
                .or_insert_with(|| {
                    let (layout, error) = crate::scope::capture(device, || {
                        pipeline::create_material_layout(device, shape)
                    });
                    match error {
                        Some(message) => Err(device_error(message)),
                        None => Ok(layout),
                    }
                })
                .as_ref()
                .map_err(Clone::clone)?;
        }
        if key != CookedShaderKey::Public {
            self.modules
                .entry(key)
                .or_insert_with(|| create_shader(device, key))
                .as_ref()
                .map_err(Clone::clone)?;
        }
        Ok(())
    }

    pub(in crate::renderer) fn layout(
        &self,
        shape: MaterialLayout,
    ) -> Option<&wgpu::BindGroupLayout> {
        self.layouts.get(&shape)?.as_ref().ok()
    }

    pub(in crate::renderer) fn module(&self, key: CookedShaderKey) -> Option<&wgpu::ShaderModule> {
        self.modules.get(&key)?.as_ref().ok()
    }

    pub(super) fn prepare_sampler(&mut self, device: &wgpu::Device, sampler: Sampler) {
        self.samplers
            .entry(sampler_key(sampler))
            .or_insert_with(|| device.create_sampler(&sampler_descriptor(sampler)));
    }

    pub(in crate::renderer) fn checked_sampler(&self, sampler: Sampler) -> Option<&wgpu::Sampler> {
        self.samplers.get(&sampler_key(sampler))
    }

    pub(super) fn sampler(&self, sampler: Sampler) -> &wgpu::Sampler {
        &self.samplers[&sampler_key(sampler)]
    }
}

/// A manifest may bind one texture with several independent samplers. Keep the
/// absence of each filter distinct from its explicitly selected value.
type SamplerKey = (u8, u8, Option<u8>, Option<u8>);

fn sampler_key(sampler: Sampler) -> SamplerKey {
    (
        sampler.wrap_s as u8,
        sampler.wrap_t as u8,
        sampler.mag_filter.map(|filter| filter as u8),
        sampler.min_filter.map(|filter| filter as u8),
    )
}

fn sampler_descriptor(sampler: Sampler) -> wgpu::SamplerDescriptor<'static> {
    use wgpu::FilterMode::{Linear, Nearest};
    use wgpu::MipmapFilterMode;
    let address = |wrap| match wrap {
        WrapMode::Repeat => wgpu::AddressMode::Repeat,
        WrapMode::MirroredRepeat => wgpu::AddressMode::MirrorRepeat,
        WrapMode::ClampToEdge => wgpu::AddressMode::ClampToEdge,
    };
    let (min_filter, mipmap_filter, mipmapped) = match sampler.min_filter {
        Some(MinFilter::Nearest) => (Nearest, MipmapFilterMode::Nearest, false),
        Some(MinFilter::Linear) => (Linear, MipmapFilterMode::Nearest, false),
        Some(MinFilter::NearestMipmapNearest) => (Nearest, MipmapFilterMode::Nearest, true),
        Some(MinFilter::LinearMipmapNearest) => (Linear, MipmapFilterMode::Nearest, true),
        Some(MinFilter::NearestMipmapLinear) => (Nearest, MipmapFilterMode::Linear, true),
        None | Some(MinFilter::LinearMipmapLinear) => (Linear, MipmapFilterMode::Linear, true),
    };
    let defaults = wgpu::SamplerDescriptor::default();
    wgpu::SamplerDescriptor {
        label: Some("cooked material sampler"),
        address_mode_u: address(sampler.wrap_s),
        address_mode_v: address(sampler.wrap_t),
        mag_filter: match sampler.mag_filter {
            Some(MagFilter::Nearest) => Nearest,
            None | Some(MagFilter::Linear) => Linear,
        },
        min_filter,
        mipmap_filter,
        // Explicit non-mip minification must always sample local level zero.
        lod_max_clamp: if mipmapped {
            defaults.lod_max_clamp
        } else {
            0.0
        },
        ..defaults
    }
}

pub(super) fn pbr_key(normal: Option<NativeEncoding>, emissive: bool) -> CookedShaderKey {
    match (
        normal.is_some_and(|native| native.decode == Decode::NormalXyUnorm),
        emissive,
    ) {
        (false, false) => CookedShaderKey::Public,
        (true, false) => CookedShaderKey::PbrNormalXy,
        (false, true) => CookedShaderKey::PbrEmissive,
        (true, true) => CookedShaderKey::PbrNormalXyEmissive,
    }
}

pub(super) fn preview_key(native: NativeEncoding) -> Result<CookedShaderKey, ShaderError> {
    use CookedShaderKey::*;
    let load = native.sampling == Sampling::TexelLoad
        || matches!(
            native.format,
            TextureFormat::R16Float | TextureFormat::R32Float
        );
    match (native.decode, native.sampling, load) {
        (Decode::Direct | Decode::NormalXyzUnorm, Sampling::Filtering, false) => Ok(Public),
        (Decode::Direct | Decode::NormalXyzUnorm, Sampling::TexelLoad, true) => {
            Ok(PreviewDirectLoad)
        }
        (Decode::ScalarRed, Sampling::Filtering, false) => Ok(PreviewScalar),
        (Decode::ScalarRed, Sampling::TexelLoad | Sampling::Filtering, true) => {
            Ok(PreviewScalarLoad)
        }
        (Decode::HeightU16Rg8, Sampling::TexelLoad, true) => Ok(PreviewHeightLoad),
        (Decode::NormalXyUnorm, Sampling::Filtering, false) => Ok(PreviewNormalXy),
        (Decode::NormalXyUnorm, Sampling::TexelLoad, true) => Ok(PreviewNormalXyLoad),
        _ => Err(interface_error(
            "unsupported cooked preview sampling contract",
        )),
    }
}

fn interface_error(message: impl Into<String>) -> ShaderError {
    ShaderError::Interface {
        name: SHADER_NAME.to_owned(),
        message: message.into(),
    }
}

fn device_error(message: String) -> ShaderError {
    ShaderError::Device {
        name: SHADER_NAME.to_owned(),
        message,
    }
}

pub(in crate::renderer) fn replace(
    source: &mut String,
    anchor: &str,
    body: &str,
) -> Result<(), ShaderError> {
    if source.match_indices(anchor).count() != 1 {
        return Err(interface_error(format!(
            "expected one WGSL anchor: {anchor}"
        )));
    }
    *source = source.replacen(anchor, body, 1);
    Ok(())
}

/// Specialize engine-owned source with fixed fragments. Asset metadata can
/// select a supported variant but never contributes source text.
fn source(key: CookedShaderKey) -> Result<String, ShaderError> {
    use CookedShaderKey::*;
    match key {
        Public => Err(interface_error("the public shader has no private source")),
        PbrNormalXy | PbrEmissive | PbrNormalXyEmissive => {
            let mut source = PBR_WGSL.to_owned();
            if matches!(key, PbrNormalXy | PbrNormalXyEmissive) {
                replace(&mut source, PBR_NORMAL, NORMAL_XY)?;
            }
            if key.layout() == MaterialLayout::Emissive {
                replace(&mut source, PBR_OCCLUSION_SAMPLER, PBR_EMISSIVE_SAMPLERS)?;
                // Compute derivatives before any divergent alpha discard.
                replace(&mut source, PBR_BASE_SAMPLE, PBR_EMISSIVE_SAMPLE)?;
                replace(
                    &mut source,
                    "let color = direct + ambient + material.emissive.rgb;",
                    "let color = direct + ambient + emissive;",
                )?;
            }
            Ok(source)
        }
        PreviewScalar | PreviewScalarLoad | PreviewHeightLoad | PreviewDirectLoad
        | PreviewNormalXy | PreviewNormalXyLoad => {
            let mut source = UNLIT_WGSL.to_owned();
            let access = if key.layout() == MaterialLayout::PreviewLoad {
                replace(
                    &mut source,
                    "@group(1) @binding(2) var base_sampler: sampler;",
                    "",
                )?;
                PREVIEW_LOAD
            } else {
                UNLIT_SAMPLE
            };
            let decode = match key {
                PreviewScalar | PreviewScalarLoad => {
                    "let decoded = vec4<f32>(vec3<f32>(texel.r), 1.0);"
                }
                PreviewHeightLoad => {
                    "let bytes = vec2<u32>(round(texel.rg * 255.0));
    let height = bytes.r + 256u * bytes.g;
    let decoded = vec4<f32>(vec3<f32>(f32(height) / 65535.0), 1.0);"
                }
                PreviewNormalXy | PreviewNormalXyLoad => {
                    "let xy = texel.rg * 2.0 - vec2<f32>(1.0);
    let z = sqrt(max(0.0, 1.0 - dot(xy, xy)));
    let decoded = vec4<f32>(texel.rg, z * 0.5 + 0.5, texel.a);"
                }
                _ => "let decoded = texel;",
            };
            replace(
                &mut source,
                UNLIT_SAMPLE,
                &format!("{access}\n    {decode}"),
            )?;
            replace(
                &mut source,
                "material.base_color * texel * in.color;",
                "material.base_color * decoded * in.color;",
            )?;
            Ok(source)
        }
    }
}

fn create_shader(
    device: &wgpu::Device,
    key: CookedShaderKey,
) -> Result<wgpu::ShaderModule, ShaderError> {
    let source = source(key)?;
    shader::validate_wgsl(SHADER_NAME, &source)?;
    let (module, error) = crate::scope::capture(device, || {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(SHADER_NAME),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        })
    });
    match error {
        Some(message) => Err(device_error(message)),
        None => Ok(module),
    }
}

use super::super::mirrors::CookedPins;
use super::super::streaming::{CookedSlots, TexturePin};
use crate::ShaderHandle;

pub(super) struct SelectedTexture {
    pub(super) view: wgpu::TextureView,
    pub(super) sampler: Sampler,
    pin: TexturePin,
}

/// Retains the exact selection while the renderer mutates its material caches.
pub(super) struct CookedMaterial {
    pub(super) slots: [Option<SelectedTexture>; 5],
    pub(super) shader: CookedShaderKey,
    epoch: u64,
}

impl CookedMaterial {
    pub(super) fn capture(
        device: &wgpu::Device,
        shader: ShaderHandle,
        selection: CookedSlots<'_>,
    ) -> Result<Self, ShaderError> {
        let slots = &selection.slots;
        let native = |i: usize| slots[i].as_ref().map(|slot| slot.2.encoding);
        let key = if shader == ShaderHandle::PBR {
            for (index, slot) in slots.iter().enumerate() {
                let Some((_, _, sampled)) = slot else {
                    continue;
                };
                let native = sampled.encoding;
                let valid_decode = match index {
                    2 => matches!(
                        native.decode,
                        Decode::NormalXyzUnorm | Decode::NormalXyUnorm
                    ),
                    3 => matches!(native.decode, Decode::Direct | Decode::ScalarRed),
                    _ => native.decode == Decode::Direct,
                };
                let device_sample_type = native
                    .format
                    .wgpu_format()
                    .and_then(|format| format.sample_type(None, Some(device.features())));
                if !valid_decode
                    || native.sampling != Sampling::Filtering
                    || device_sample_type
                        != Some(wgpu::TextureSampleType::Float { filterable: true })
                {
                    return Err(interface_error(format!(
                        "unsupported decode or sampling for cooked PBR slot {index}"
                    )));
                }
            }
            pbr_key(native(2), slots[4].is_some())
        } else {
            debug_assert_eq!(shader, ShaderHandle::UNLIT);
            preview_key(
                native(0).ok_or_else(|| interface_error("missing cooked preview selection"))?,
            )?
        };
        let slots = selection.slots.map(|slot| {
            slot.map(|(handle, sampler, sampled)| SelectedTexture {
                view: sampled.view.clone(),
                sampler,
                pin: TexturePin {
                    handle,
                    lease: sampled.lease.clone(),
                    epoch: sampled.epoch,
                },
            })
        });
        Ok(Self {
            slots,
            shader: key,
            epoch: selection.epoch,
        })
    }

    pub(super) fn prepare(
        &self,
        cache: &mut CookedCache,
        device: &wgpu::Device,
    ) -> Result<(), ShaderError> {
        cache.prepare(device, self.shader)?;
        if self.shader.layout() != MaterialLayout::PreviewLoad {
            for slot in self.slots.iter().flatten() {
                cache.prepare_sampler(device, slot.sampler);
            }
        }
        Ok(())
    }

    pub(super) fn into_pins(self) -> CookedPins {
        CookedPins {
            textures: self.slots.map(|slot| slot.map(|slot| slot.pin)),
            shader: self.shader,
            epoch: self.epoch,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) const PRIVATE_KEYS: [CookedShaderKey; 9] = {
        use CookedShaderKey::*;
        [
            PbrNormalXy,
            PbrEmissive,
            PbrNormalXyEmissive,
            PreviewScalar,
            PreviewScalarLoad,
            PreviewHeightLoad,
            PreviewDirectLoad,
            PreviewNormalXy,
            PreviewNormalXyLoad,
        ]
    };

    #[test]
    fn private_sources_keep_vertex_and_oit_entries_and_expected_bindings() {
        for key in PRIVATE_KEYS {
            let wgsl = source(key).unwrap();
            let module = shader::validate_wgsl(SHADER_NAME, &wgsl)
                .unwrap_or_else(|error| panic!("{key:?}: {error}"));
            let entry_names: Vec<_> = module
                .entry_points
                .iter()
                .map(|entry| entry.name.as_str())
                .collect();
            assert_eq!(
                entry_names,
                ["vs_main", "fs_main", "fs_oit", "fs_oit_premultiplied"]
            );
            let group1: Vec<_> = module
                .global_variables
                .iter()
                .filter_map(|(_, global)| {
                    let binding = global.binding.as_ref()?;
                    (binding.group == 1).then_some(binding.binding)
                })
                .collect();
            use CookedShaderKey::*;
            assert_eq!(
                group1,
                match key {
                    PbrNormalXy => (0..9).collect::<Vec<_>>(),
                    PbrEmissive | PbrNormalXyEmissive => (0..11).collect(),
                    PreviewScalarLoad | PreviewHeightLoad | PreviewDirectLoad
                    | PreviewNormalXyLoad => vec![0, 1],
                    _ => vec![0, 1, 2],
                },
                "{key:?}",
            );
        }
    }

    #[test]
    fn wgsl_anchors_require_exactly_one_occurrence() {
        for value in ["source", "anchor anchor"] {
            let mut wgsl = value.to_owned();
            assert!(matches!(
                replace(&mut wgsl, "anchor", "new"),
                Err(ShaderError::Interface { .. })
            ));
            assert_eq!(wgsl, value);
        }
    }

    #[test]
    fn public_module_is_reused_for_xyz_pbr_and_direct_preview() {
        use CookedShaderKey::*;
        let native = |format, decode, sampling| NativeEncoding {
            format,
            decode,
            sampling,
        };
        let xyz = native(
            TextureFormat::Rgba8Unorm,
            Decode::NormalXyzUnorm,
            Sampling::Filtering,
        );
        let xy = native(
            TextureFormat::Bc5RgUnorm,
            Decode::NormalXyUnorm,
            Sampling::Filtering,
        );
        assert_eq!(pbr_key(None, false), Public);
        assert_eq!(pbr_key(Some(xyz), false), Public);
        assert_eq!(pbr_key(Some(xy), false), PbrNormalXy);
        assert_eq!(pbr_key(Some(xyz), true), PbrEmissive);
        assert_eq!(pbr_key(Some(xy), true), PbrNormalXyEmissive);
        assert_eq!(preview_key(xyz).unwrap(), Public);
        assert_eq!(preview_key(xy).unwrap(), PreviewNormalXy);
        assert_eq!(
            preview_key(native(
                TextureFormat::Rgba16Float,
                Decode::Direct,
                Sampling::Filtering
            ))
            .unwrap(),
            Public
        );
        for format in [TextureFormat::R16Float, TextureFormat::R32Float] {
            assert_eq!(
                preview_key(native(format, Decode::ScalarRed, Sampling::TexelLoad)).unwrap(),
                PreviewScalarLoad
            );
        }
        assert_eq!(
            preview_key(native(
                TextureFormat::Rgba32Float,
                Decode::Direct,
                Sampling::TexelLoad
            ))
            .unwrap(),
            PreviewDirectLoad
        );
        assert!(
            preview_key(native(
                TextureFormat::Rgba32Float,
                Decode::Direct,
                Sampling::NonFiltering
            ))
            .is_err()
        );
    }

    #[test]
    fn every_manifest_filter_and_wrap_mode_maps_to_its_own_sampler_contract() {
        use wgpu::AddressMode;
        use wgpu::FilterMode::{Linear, Nearest};
        use wgpu::MipmapFilterMode;
        let sampler = Sampler {
            wrap_s: WrapMode::Repeat,
            wrap_t: WrapMode::MirroredRepeat,
            mag_filter: None,
            min_filter: None,
        };
        let default = sampler_descriptor(sampler);
        assert_eq!(default.address_mode_u, AddressMode::Repeat);
        assert_eq!(default.address_mode_v, AddressMode::MirrorRepeat);
        assert_eq!(default.mag_filter, Linear);
        assert_eq!(default.min_filter, Linear);
        assert_eq!(default.mipmap_filter, MipmapFilterMode::Linear);
        assert!(default.lod_max_clamp > 0.0);
        let mut seen = std::collections::HashSet::from([sampler_key(sampler)]);
        for (min_filter, min, mip, lod_clamped) in [
            (MinFilter::Nearest, Nearest, MipmapFilterMode::Nearest, true),
            (MinFilter::Linear, Linear, MipmapFilterMode::Nearest, true),
            (
                MinFilter::NearestMipmapNearest,
                Nearest,
                MipmapFilterMode::Nearest,
                false,
            ),
            (
                MinFilter::LinearMipmapNearest,
                Linear,
                MipmapFilterMode::Nearest,
                false,
            ),
            (
                MinFilter::NearestMipmapLinear,
                Nearest,
                MipmapFilterMode::Linear,
                false,
            ),
            (
                MinFilter::LinearMipmapLinear,
                Linear,
                MipmapFilterMode::Linear,
                false,
            ),
        ] {
            for (mag_filter, mag) in [(MagFilter::Nearest, Nearest), (MagFilter::Linear, Linear)] {
                let sampler = Sampler {
                    wrap_s: WrapMode::ClampToEdge,
                    min_filter: Some(min_filter),
                    mag_filter: Some(mag_filter),
                    ..sampler
                };
                let desc = sampler_descriptor(sampler);
                assert!(seen.insert(sampler_key(sampler)));
                assert_eq!(desc.address_mode_u, AddressMode::ClampToEdge);
                assert_eq!(desc.mag_filter, mag);
                assert_eq!(desc.min_filter, min);
                assert_eq!(desc.mipmap_filter, mip);
                assert_eq!(desc.lod_max_clamp == 0.0, lod_clamped);
            }
        }
    }

    #[test]
    fn emissive_checks_group_count_entry_count_and_full_fragment_counts() {
        let mut limits = wgpu::Limits {
            max_bind_groups: 4,
            max_sampled_textures_per_shader_stage: 11,
            max_samplers_per_shader_stage: 7,
            max_bindings_per_bind_group: 11,
            ..Default::default()
        };
        assert!(pipeline::supports_cooked_emissive(&limits));
        for reject in [
            |limits: &mut wgpu::Limits| limits.max_bind_groups -= 1,
            |limits: &mut wgpu::Limits| limits.max_sampled_textures_per_shader_stage -= 1,
            |limits: &mut wgpu::Limits| limits.max_samplers_per_shader_stage -= 1,
            |limits: &mut wgpu::Limits| limits.max_bindings_per_bind_group -= 1,
        ] {
            let mut reduced = limits.clone();
            reject(&mut reduced);
            assert!(!pipeline::supports_cooked_emissive(&reduced));
        }
        limits.max_bindings_per_bind_group += 1;
        assert!(pipeline::supports_cooked_emissive(&limits));
    }
    #[test]
    fn native_pipeline_cache_compiles_private_and_public_variants_for_all_passes() {
        use crate::pipeline::{Group2Key, PipelineKey, TargetKey};
        use crate::renderer::pipeline_cache::{DrawStage, prepare_pipelines, resolve_pipeline};
        use crate::{
            BlendMode, GpuConfig, GpuContext, RenderSettings, RenderState, Renderer, Scene,
            UploadQueue,
        };

        let gpu = match GpuContext::new_headless(&GpuConfig::default()) {
            Ok(gpu) => gpu,
            Err(error) if std::env::var("W3D_REQUIRE_GPU").as_deref() == Ok("1") => {
                panic!("{error}")
            }
            Err(error) => {
                eprintln!("SKIPPED (no GPU adapter): {error}");
                return;
            }
        };
        let device = gpu.device();
        let info = device.adapter_info();
        eprintln!("backend={:?}, adapter={}", info.backend, info.name);
        let mut renderer = Renderer::new(device, RenderSettings::default());
        let mut scene = Scene::new();
        let mesh = scene
            .add_mesh(engine_core::primitives::quad(engine_core::glam::Vec2::ONE))
            .unwrap();
        let mut uploads = UploadQueue::new();
        renderer.ensure_core(device, &mut uploads);
        renderer.sync_resources(device, &mut scene, &mut uploads);
        assert!(renderer.take_errors().is_empty());
        let mesh_layout = renderer.mirrors.meshes[mesh.index() as usize]
            .as_ref()
            .unwrap()
            .mesh_layout;
        assert!(renderer.pipelines.cooked.is_none());
        let mut keys_and_stages = Vec::new();
        for key in [CookedShaderKey::Public].into_iter().chain(PRIVATE_KEYS) {
            let shader = match key {
                CookedShaderKey::Public
                | CookedShaderKey::PbrNormalXy
                | CookedShaderKey::PbrEmissive
                | CookedShaderKey::PbrNormalXyEmissive => ShaderHandle::PBR,
                _ => ShaderHandle::UNLIT,
            };
            if key.layout() == MaterialLayout::Emissive {
                assert!(pipeline::supports_cooked_emissive(&device.limits()));
            }
            if key != CookedShaderKey::Public {
                renderer
                    .pipelines
                    .cooked
                    .get_or_insert_default()
                    .prepare(device, key)
                    .unwrap();
            }
            let target = TargetKey {
                color: wgpu::TextureFormat::Rgba8UnormSrgb,
                depth: Some(wgpu::TextureFormat::Depth32Float),
                samples: 1,
                oit: false,
            };
            for (blend, depth_only, oit, stage) in [
                (BlendMode::Opaque, true, false, DrawStage::Opaque),
                (BlendMode::Opaque, false, false, DrawStage::Opaque),
                (BlendMode::AlphaBlend, false, false, DrawStage::Sorted),
                (BlendMode::AlphaBlend, false, true, DrawStage::Accumulate),
                (BlendMode::Premultiplied, false, true, DrawStage::Accumulate),
            ] {
                keys_and_stages.push((
                    PipelineKey {
                        shader,
                        cooked_shader: key,
                        mesh_layout,
                        state: RenderState {
                            blend,
                            ..Default::default()
                        },
                        group2: Group2Key::None,
                        target: TargetKey { oit, ..target },
                        sorted_alpha: false,
                        depth_only,
                    },
                    stage,
                ));
            }
        }

        let core = renderer.core.as_ref().unwrap();
        prepare_pipelines(
            device,
            core,
            &renderer.mirrors.shaders,
            &mut renderer.pipelines,
            keys_and_stages.iter().map(|(key, _)| key.clone()).collect(),
        );
        let mut stats = crate::RenderStats::default();
        let mut errors = Vec::new();
        for (key, stage) in keys_and_stages {
            let id = resolve_pipeline(
                device,
                core,
                &renderer.mirrors.shaders,
                &mut renderer.pipelines,
                key.clone(),
                &mut stats,
                &mut errors,
            )
            .unwrap_or_else(|| panic!("{key:?}: {errors:?}"));
            assert_eq!(renderer.pipelines.entries[id as usize].stage, stage);
            assert_eq!(renderer.pipelines.find(&key), Some(Some(id)));
        }
        assert_eq!(stats.pipelines_created, 50);
        assert_eq!(renderer.pipelines.layouts.len(), 3);
        let cache = renderer.pipelines.cooked.as_ref().unwrap();
        assert_ne!(
            cache.module(CookedShaderKey::PbrNormalXyEmissive),
            cache.module(CookedShaderKey::PbrEmissive)
        );
        assert!(gpu.errors().take().is_empty());
        renderer.pipelines.reset();
        assert!(renderer.pipelines.cooked.is_none());
        assert!(renderer.pipelines.layouts.is_empty());
    }
}
