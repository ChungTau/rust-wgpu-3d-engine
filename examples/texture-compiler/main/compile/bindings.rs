use std::collections::HashMap;

use engine_core::{
    AlphaMode, MaterialDesc,
    gltf_loader::{
        GltfDiscoveredMaterial, GltfMagFilter, GltfMinFilter, GltfSampler, GltfTextureRole,
        GltfTextureUse, GltfWrapMode,
    },
};
use engine_render::streaming::manifest::{
    AssetKey, Limits, MagFilter, Material, MaterialBindings, MinFilter, Sampler, TextureBinding,
    TextureRole, WrapMode,
};

use crate::{
    contract::{ColorSpace, Fault, Input, Outcome, Request},
    fail, reserve,
};

#[derive(Clone, Copy)]
pub(super) struct Job {
    pub image: usize,
    role: TextureRole,
    alpha: AlphaMode,
    alpha_factor: f32,
    normal_scale: f32,
    wrap: [WrapMode; 2],
}

impl Job {
    fn for_use(binding: &GltfTextureUse, factors: &MaterialDesc, paired: bool) -> Self {
        use GltfTextureRole as Role;

        let role = match binding.role {
            Role::BaseColor => TextureRole::BaseColor,
            Role::Emissive => TextureRole::Emissive,
            Role::Normal => TextureRole::Normal,
            Role::MetallicRoughness | Role::Occlusion if paired => TextureRole::Orm,
            Role::MetallicRoughness => TextureRole::MetallicRoughness,
            Role::Occlusion => TextureRole::Occlusion,
        };
        let alpha = if role == TextureRole::BaseColor {
            factors.alpha_mode
        } else {
            AlphaMode::Opaque
        };
        let alpha_factor = if alpha == AlphaMode::Opaque {
            1.0
        } else {
            factors.base_color.a
        };
        let normal_scale = if role == TextureRole::Normal {
            factors.normal_scale
        } else {
            1.0
        };
        Self {
            image: binding.image_index,
            role,
            alpha,
            alpha_factor,
            normal_scale,
            wrap: [wrap(binding.sampler.wrap_s), wrap(binding.sampler.wrap_t)],
        }
    }

    fn identity(self) -> Identity {
        let (alpha_mode, cutoff) = match self.alpha {
            AlphaMode::Opaque => (0, 0),
            AlphaMode::Mask(cutoff) => (1, cutoff.to_bits()),
            AlphaMode::Blend => (2, 0),
        };
        Identity {
            image: self.image,
            role: self.role as u8,
            alpha_mode,
            cutoff,
            alpha_factor: self.alpha_factor.to_bits(),
            normal_scale: self.normal_scale.to_bits(),
            wrap: self.wrap.map(|wrap| wrap as u8),
        }
    }

    pub fn request<'a>(self, name: Option<&'a str>, input: Input<'a>) -> Request<'a> {
        Request {
            key: AssetKey {
                asset: 0,
                revision: 0,
            },
            first_variant: 0,
            name,
            input,
            role: self.role,
            color: ColorSpace::Auto,
            alpha: self.alpha,
            alpha_factor: self.alpha_factor,
            normal_scale: self.normal_scale,
            wrap: self.wrap,
        }
    }
}

// Interpretation follows the role and automatic glTF color policy. All uses in
// this table share one effective compiler policy. Filter/UV remain binding-local.
#[derive(Hash, Eq, PartialEq)]
struct Identity {
    image: usize,
    role: u8,
    alpha_mode: u8,
    cutoff: u32,
    alpha_factor: u32,
    normal_scale: u32,
    wrap: [u8; 2],
}

pub(super) fn collect(
    discovered: &[GltfDiscoveredMaterial],
    limits: Limits,
    mut binding_event: impl FnMut(u32, &[(&str, &str)]) -> Outcome<()>,
) -> Outcome<(Vec<Material>, Vec<Job>)> {
    if discovered.len() > limits.max_materials as usize {
        return Err(fail(Fault::Limit, "material count exceeds manifest limit"));
    }
    let mut materials = reserve(discovered.len())?;
    let mut jobs = Vec::new();
    let mut known = HashMap::new();
    for (material_index, material) in discovered.iter().enumerate() {
        if material
            .material
            .name
            .as_ref()
            .is_some_and(|name| name.len() > limits.max_label_bytes as usize)
        {
            return Err(fail(Fault::Limit, "material label exceeds manifest limit"));
        }
        let mut bindings = MaterialBindings::default();
        let paired = orm_pair(&material.textures);
        for binding in &material.textures {
            let job = Job::for_use(binding, &material.material, paired);
            let identity = job.identity();
            let index = if let Some(index) = known.get(&identity) {
                *index
            } else {
                let next = u32::try_from(jobs.len()).map_err(|err| fail(Fault::Limit, err))?;
                if next >= limits.max_textures {
                    return Err(fail(
                        Fault::Limit,
                        "logical texture count exceeds manifest limit",
                    ));
                }
                jobs.try_reserve(1).map_err(|err| fail(Fault::Limit, err))?;
                known
                    .try_reserve(1)
                    .map_err(|err| fail(Fault::Limit, err))?;
                jobs.push(job);
                known.insert(identity, next);
                next
            };
            let slot = match binding.role {
                GltfTextureRole::BaseColor => &mut bindings.base_color,
                GltfTextureRole::MetallicRoughness => &mut bindings.metallic_roughness,
                GltfTextureRole::Normal => &mut bindings.normal,
                GltfTextureRole::Occlusion => &mut bindings.occlusion,
                GltfTextureRole::Emissive => &mut bindings.emissive,
            };
            let sampler = sampler(binding.sampler);
            let value = TextureBinding {
                texture: index,
                tex_coord: binding.tex_coord,
                sampler,
            };
            if slot.replace(value).is_some() {
                return Err(fail(
                    Fault::Source,
                    "source material has a duplicate texture slot",
                ));
            }
            binding_event(
                index,
                &[
                    ("texture", &index.to_string()),
                    ("material", &material_index.to_string()),
                    ("image", &binding.image_index.to_string()),
                    ("source_texture", &binding.texture_index.to_string()),
                    ("slot", &format!("{:?}", binding.role)),
                    ("role", &format!("{:?}", job.role)),
                    ("uv", &binding.tex_coord.to_string()),
                    ("sampler", &format!("{sampler:?}")),
                    ("alpha", &format!("{:?}", job.alpha)),
                    ("alpha_factor", &job.alpha_factor.to_string()),
                    ("normal_scale", &job.normal_scale.to_string()),
                ],
            )?;
        }
        let source_index = material
            .source_index
            .map(u32::try_from)
            .transpose()
            .map_err(|err| fail(Fault::Limit, err))?;
        materials.push(Material {
            source_index,
            factors: material.material.clone(),
            bindings,
        });
    }
    Ok((materials, jobs))
}

fn orm_pair(uses: &[GltfTextureUse]) -> bool {
    let mr = uses
        .iter()
        .find(|use_| use_.role == GltfTextureRole::MetallicRoughness);
    let ao = uses
        .iter()
        .find(|use_| use_.role == GltfTextureRole::Occlusion);
    mr.zip(ao).is_some_and(|(mr, ao)| {
        mr.image_index == ao.image_index
            && mr.tex_coord == ao.tex_coord
            && sampler(mr.sampler) == sampler(ao.sampler)
    })
}

fn wrap(wrap: GltfWrapMode) -> WrapMode {
    match wrap {
        GltfWrapMode::Repeat => WrapMode::Repeat,
        GltfWrapMode::MirroredRepeat => WrapMode::MirroredRepeat,
        GltfWrapMode::ClampToEdge => WrapMode::ClampToEdge,
    }
}

fn sampler(sampler: GltfSampler) -> Sampler {
    Sampler {
        mag_filter: sampler.mag_filter.map(|filter| match filter {
            GltfMagFilter::Nearest => MagFilter::Nearest,
            GltfMagFilter::Linear => MagFilter::Linear,
        }),
        min_filter: sampler.min_filter.map(|filter| match filter {
            GltfMinFilter::Nearest => MinFilter::Nearest,
            GltfMinFilter::Linear => MinFilter::Linear,
            GltfMinFilter::NearestMipmapNearest => MinFilter::NearestMipmapNearest,
            GltfMinFilter::LinearMipmapNearest => MinFilter::LinearMipmapNearest,
            GltfMinFilter::NearestMipmapLinear => MinFilter::NearestMipmapLinear,
            GltfMinFilter::LinearMipmapLinear => MinFilter::LinearMipmapLinear,
        }),
        wrap_s: wrap(sampler.wrap_s),
        wrap_t: wrap(sampler.wrap_t),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_use(role: GltfTextureRole, index: usize) -> GltfTextureUse {
        GltfTextureUse {
            role,
            image_index: 0,
            texture_index: index,
            tex_coord: 0,
            sampler: GltfSampler {
                index: Some(index),
                mag_filter: None,
                min_filter: None,
                wrap_s: GltfWrapMode::Repeat,
                wrap_t: GltfWrapMode::Repeat,
            },
        }
    }

    #[test]
    fn pairs_by_effective_sampler_and_keeps_incompatible_slots_separate() {
        let mr = make_use(GltfTextureRole::MetallicRoughness, 0);
        let mut ao = make_use(GltfTextureRole::Occlusion, 1);
        let material = |mr, ao| GltfDiscoveredMaterial {
            source_index: Some(0),
            material: MaterialDesc::default(),
            textures: vec![mr, ao],
        };
        let (materials, jobs) =
            collect(&[material(mr, ao)], Limits::default(), |_, _| Ok(())).unwrap();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].role, TextureRole::Orm);
        let bindings = materials[0].bindings;
        assert_eq!(bindings.metallic_roughness, bindings.occlusion);
        assert_eq!(bindings.occlusion.unwrap().sampler.min_filter, None);
        ao.sampler.min_filter = Some(GltfMinFilter::Linear);
        let (materials, jobs) =
            collect(&[material(mr, ao)], Limits::default(), |_, _| Ok(())).unwrap();
        assert_eq!(
            jobs.iter().map(|job| job.role).collect::<Vec<_>>(),
            [TextureRole::MetallicRoughness, TextureRole::Occlusion]
        );
        assert_ne!(
            materials[0].bindings.metallic_roughness.unwrap().texture,
            materials[0].bindings.occlusion.unwrap().texture
        );
    }

    #[test]
    fn first_use_identity_preserves_alpha_factors_normal_scale_and_wrap() {
        let base = make_use(GltfTextureRole::BaseColor, 0);
        let mut normal = make_use(GltfTextureRole::Normal, 1);
        let mut material = MaterialDesc::default();
        let first = GltfDiscoveredMaterial {
            source_index: Some(0),
            material: material.clone(),
            textures: vec![base, normal],
        };
        material.base_color.a = 0.8;
        material.alpha_mode = AlphaMode::Mask(0.4);
        material.normal_scale = 0.6;
        let second = GltfDiscoveredMaterial {
            source_index: Some(1),
            material: material.clone(),
            textures: vec![base, normal],
        };
        normal.sampler.wrap_s = GltfWrapMode::MirroredRepeat;
        let third = GltfDiscoveredMaterial {
            source_index: Some(2),
            material,
            textures: vec![base, normal],
        };
        let (materials, jobs) =
            collect(&[first, second, third], Limits::default(), |_, _| Ok(())).unwrap();
        assert_eq!(jobs.len(), 5);
        assert_eq!(jobs[0].alpha, AlphaMode::Opaque);
        assert_eq!(jobs[2].alpha, AlphaMode::Mask(0.4));
        assert_eq!(jobs[2].alpha_factor, 0.8);
        assert_eq!(jobs[3].normal_scale, 0.6);
        assert_eq!(jobs[4].wrap[0], WrapMode::MirroredRepeat);
        assert_eq!(
            materials[1].bindings.base_color,
            materials[2].bindings.base_color
        );
    }
}
