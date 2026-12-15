//! GPU mirrors of scene resources: one table per resource kind, indexed
//! by slot and checked against the handle generation.

use std::sync::Arc;

use crate::handle::{BufferHandle, MeshHandle, ShaderHandle, TextureHandle};
use crate::material::RenderState;
use crate::pipeline::{Group2Key, TargetKey};
use crate::scene::Scene;
use crate::shader::ShaderInfo;

pub(super) struct MeshMirror {
    pub(super) generation: u32,
    pub(super) revision: u64,
    pub(super) vertex_revision: u64,
    /// Serial of the upload batch that created the buffers, and of the last
    /// one that updated them (0: none).
    pub(super) created_batch: u64,
    pub(super) patched_batch: u64,
    pub(super) vertex: wgpu::Buffer,
    pub(super) index: Option<(wgpu::Buffer, wgpu::IndexFormat)>,
    pub(super) element_count: u32,
    pub(super) mesh_layout: u32,
    pub(super) triangles: u64,
}

pub(super) struct TextureMirror {
    pub(super) generation: u32,
    pub(super) revision: u64,
    pub(super) epoch: u64,
    /// Serial of the upload batch that created the texture.
    pub(super) created_batch: u64,
    pub(super) view: wgpu::TextureView,
    pub(super) sampler: wgpu::Sampler,
}

pub(super) struct BufferMirror {
    pub(super) generation: u32,
    pub(super) revision: u64,
    pub(super) write_revision: u64,
    pub(super) epoch: u64,
    /// Serial of the upload batch that created the buffer, and of the last
    /// one that updated it (0: none).
    pub(super) created_batch: u64,
    pub(super) patched_batch: u64,
    pub(super) buffer: wgpu::Buffer,
}

pub(super) struct ShaderMirror {
    pub(super) generation: u32,
    /// `None` if the shader could not be created (reported once).
    pub(super) module: Option<wgpu::ShaderModule>,
    /// The experimental MSL fragment stage, when the shader has one.
    pub(super) msl_fragment: Option<wgpu::ShaderModule>,
    pub(super) info: Arc<ShaderInfo>,
}

pub(super) enum Group2Bind {
    None,
    Owned(wgpu::BindGroup),
    Raw(Arc<wgpu::BindGroup>),
}

pub(super) struct MaterialGpu {
    pub(super) shader: ShaderHandle,
    pub(super) state: RenderState,
    pub(super) group1: wgpu::BindGroup,
    pub(super) group2: Group2Bind,
    pub(super) group2_key: Group2Key,
    /// `(mesh layout, target, depth only, pipeline index or failure)`,
    /// valid for `pipelines_epoch`.
    pub(super) pipelines: Vec<(u32, TargetKey, bool, Option<u32>)>,
    pub(super) pipelines_epoch: u64,
    /// Whether the depth prepass may draw this material (see
    /// `prepass_eligible`).
    pub(super) prepass: bool,
}

pub(super) struct MaterialMirror {
    pub(super) generation: u32,
    pub(super) revision: u64,
    /// The epochs of the four textures, then of the four storage buffers,
    /// then 1 if the shader has a mirror of the handle's generation (else 0).
    pub(super) deps: [u64; 9],
    pub(super) params: Option<wgpu::Buffer>,
    pub(super) gpu: Option<MaterialGpu>,
}

pub(super) fn lookup<T>(
    table: &[Option<T>],
    index: u32,
    generation: u32,
    gen_of: impl Fn(&T) -> u32,
) -> Option<&T> {
    table
        .get(index as usize)?
        .as_ref()
        .filter(|m| gen_of(m) == generation)
}

pub(super) fn slot<T>(table: &mut Vec<Option<T>>, index: u32) -> &mut Option<T> {
    let i = index as usize;
    if table.len() <= i {
        table.resize_with(i + 1, || None);
    }
    &mut table[i]
}

/// GPU mirrors of scene resources, indexed by slot.
#[derive(Default)]
pub(crate) struct Mirrors {
    pub(super) meshes: Vec<Option<MeshMirror>>,
    pub(super) textures: Vec<Option<TextureMirror>>,
    pub(super) buffers: Vec<Option<BufferMirror>>,
    pub(super) shaders: Vec<Option<ShaderMirror>>,
    pub(super) materials: Vec<Option<MaterialMirror>>,
}

impl Mirrors {
    pub(crate) fn buffer(&self, h: BufferHandle) -> Option<&wgpu::Buffer> {
        lookup(&self.buffers, h.index(), h.generation(), |m| m.generation).map(|m| &m.buffer)
    }

    pub(crate) fn texture_view(&self, h: TextureHandle) -> Option<&wgpu::TextureView> {
        lookup(&self.textures, h.index(), h.generation(), |m| m.generation).map(|m| &m.view)
    }

    pub(crate) fn vertex_buffer(&self, h: MeshHandle) -> Option<&wgpu::Buffer> {
        lookup(&self.meshes, h.index(), h.generation(), |m| m.generation).map(|m| &m.vertex)
    }

    pub(super) fn slots(&self) -> usize {
        self.meshes.len()
            + self.textures.len()
            + self.buffers.len()
            + self.shaders.len()
            + self.materials.len()
    }

    /// Drops mirrors whose scene resource no longer exists.
    pub(super) fn retain_live(&mut self, scene: &Scene) {
        fn prune<T>(
            table: &mut Vec<Option<T>>,
            live: impl Fn(u32) -> Option<u32>,
            gen_of: impl Fn(&T) -> u32,
        ) {
            for (i, entry) in table.iter_mut().enumerate() {
                if let Some(m) = entry {
                    if live(i as u32) != Some(gen_of(m)) {
                        *entry = None;
                    }
                }
            }
            while matches!(table.last(), Some(None)) {
                table.pop();
            }
        }
        prune(
            &mut self.meshes,
            |i| scene.meshes.live_generation(i),
            |m| m.generation,
        );
        prune(
            &mut self.textures,
            |i| scene.textures.live_generation(i),
            |m| m.generation,
        );
        prune(
            &mut self.buffers,
            |i| scene.buffers.live_generation(i),
            |m| m.generation,
        );
        prune(
            &mut self.shaders,
            |i| scene.shaders.live_generation(i),
            |m| m.generation,
        );
        prune(
            &mut self.materials,
            |i| scene.materials.live_generation(i),
            |m| m.generation,
        );
    }
}
