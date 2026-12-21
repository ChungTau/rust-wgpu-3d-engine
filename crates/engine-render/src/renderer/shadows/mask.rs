use super::super::mirrors::{MaterialBindings, MaterialGpu};
use super::super::streaming::TexturePin;
use crate::pipeline::{CookedShaderKey, Group2Key, MaterialLayout};
use crate::{Material, PbrParams, ShaderHandle, StandardParams};

pub(super) const SOURCE: &str = include_str!("mask.wgsl");

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Mask {
    pub(super) layout: MaterialLayout,
    fragment: Fragment,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Fragment {
    Standard,
    Pbr,
    PreviewLoad,
    PreviewAlphaOne,
}

impl Mask {
    pub(super) fn new(gpu: &MaterialGpu) -> Self {
        let cooked = gpu.cooked_shader();
        let fragment = match cooked {
            CookedShaderKey::PreviewDirectLoad | CookedShaderKey::PreviewNormalXyLoad => {
                Fragment::PreviewLoad
            }
            CookedShaderKey::PreviewScalar
            | CookedShaderKey::PreviewScalarLoad
            | CookedShaderKey::PreviewHeightLoad => Fragment::PreviewAlphaOne,
            _ if gpu.shader == ShaderHandle::PBR => Fragment::Pbr,
            _ => Fragment::Standard,
        };
        Self {
            layout: MaterialLayout::for_shader(
                gpu.shader,
                cooked,
                gpu.group2_key != Group2Key::None,
            ),
            fragment,
        }
    }

    pub(super) fn entry(self) -> &'static str {
        match self.fragment {
            Fragment::Standard => "fs_standard",
            Fragment::Pbr => "fs_pbr",
            Fragment::PreviewLoad => "fs_preview_load",
            Fragment::PreviewAlphaOne => "fs_preview_alpha_one",
        }
    }

    pub(super) fn texture_pin(self, gpu: &MaterialGpu) -> Option<&TexturePin> {
        if self.fragment != Fragment::PreviewAlphaOne
            && let MaterialBindings::Streamed(groups) = gpu.bindings()
        {
            return groups.textures[0].as_ref();
        }
        None
    }
}

pub(in crate::renderer) fn has_cutoff(material: &Material) -> bool {
    if !material.shader.is_builtin() || material.render_state.blend.is_blended() {
        return false;
    }
    let offset = if material.shader == ShaderHandle::PBR {
        std::mem::offset_of!(PbrParams, alpha_cutoff)
    } else {
        std::mem::offset_of!(StandardParams, alpha_cutoff)
    };
    material
        .params
        .get(offset..offset + size_of::<f32>())
        .is_some_and(|bytes| bytemuck::pod_read_unaligned::<f32>(bytes) > 0.0)
}

pub(super) fn group(gpu: &MaterialGpu) -> Option<&wgpu::BindGroup> {
    match gpu.bindings() {
        MaterialBindings::Group1(group)
        | MaterialBindings::Owned(group, _)
        | MaterialBindings::Raw(group, _) => Some(group),
        MaterialBindings::Streamed(groups) => Some(&groups.group1),
        MaterialBindings::DeferredUnlit => None,
    }
}
