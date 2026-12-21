//! GPU mirrors of scene resources: one table per resource kind, indexed
//! by slot and checked against the handle generation.

use std::collections::BTreeMap;
use std::sync::Arc;

use super::streaming::{CookedSlots, TexturePin};
use crate::handle::{BufferHandle, MeshHandle, ShaderHandle, TextureHandle};
use crate::material::RenderState;
use crate::pipeline::{CookedShaderKey, Group2Key, TargetKey};
use crate::scene::Scene;
use crate::shader::{MATERIAL_BUFFER_SLOTS, ShaderInfo};
use crate::streaming::session::ResidentLease;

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
    pub(super) static_ranges: Option<Arc<super::static_ranges::StaticRanges>>,
}

pub(super) struct PagedMesh {
    pub(super) handle: MeshHandle,
    pub(super) asset_revision: u64,
    pub(super) layout: u32,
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

pub(super) struct BufferPin {
    pub(super) handle: BufferHandle,
    pub(super) lease: ResidentLease,
}

#[derive(Default)]
pub(super) struct MaterialPins {
    pub(super) buffers: [Option<BufferPin>; MATERIAL_BUFFER_SLOTS],
    pub(super) cooked: Option<CookedPins>,
}

pub(super) struct CookedPins {
    pub(super) textures: [Option<TexturePin>; 5],
    pub(super) shader: CookedShaderKey,
    pub(super) epoch: u64,
}

pub(super) struct LeasedGroups {
    // Field order releases both physical bind groups before their stream pins.
    pub(super) group1: wgpu::BindGroup,
    pub(super) group2: Group2Bind,
    pub(super) pins: [Option<BufferPin>; MATERIAL_BUFFER_SLOTS],
    pub(super) textures: [Option<TexturePin>; 5],
    shader: CookedShaderKey,
    cooked_epoch: Option<u64>,
}

pub(super) enum MaterialBindings {
    // Ordinary table-compatible Unlit. No legacy GPU resource exists yet.
    DeferredUnlit,
    Group1(wgpu::BindGroup),
    Owned(wgpu::BindGroup, wgpu::BindGroup),
    Raw(wgpu::BindGroup, Arc<wgpu::BindGroup>),
    Streamed(Box<LeasedGroups>),
}

impl MaterialBindings {
    fn new(group1: wgpu::BindGroup, group2: Group2Bind, pins: MaterialPins) -> Self {
        if pins.cooked.is_some() || pins.buffers.iter().any(Option::is_some) {
            let (textures, shader, cooked_epoch) = pins.cooked.map_or_else(
                || (Default::default(), CookedShaderKey::Public, None),
                |cooked| (cooked.textures, cooked.shader, Some(cooked.epoch)),
            );
            return Self::Streamed(Box::new(LeasedGroups {
                group1,
                group2,
                pins: pins.buffers,
                textures,
                shader,
                cooked_epoch,
            }));
        }
        match group2 {
            Group2Bind::None => Self::Group1(group1),
            Group2Bind::Owned(group2) => Self::Owned(group1, group2),
            Group2Bind::Raw(group2) => Self::Raw(group1, group2),
        }
    }
}

pub(super) struct MaterialGpu {
    pub(super) shader: ShaderHandle,
    pub(super) state: RenderState,
    bindings: MaterialBindings,
    pub(super) group2_key: Group2Key,
    /// `(mesh layout, target, depth only, sorted alpha, pipeline index or failure)`,
    /// valid for `pipelines_epoch`.
    pub(super) pipelines: Vec<(u32, TargetKey, bool, bool, Option<u32>)>,
    pub(super) pipelines_epoch: u64,
    /// Whether the depth prepass may draw this material (see
    /// `prepass_eligible`).
    pub(super) prepass: bool,
}

impl MaterialGpu {
    pub(super) fn new(
        shader: ShaderHandle,
        state: RenderState,
        group1: wgpu::BindGroup,
        (group2, group2_key): (Group2Bind, Group2Key),
        pins: MaterialPins,
        pipelines_epoch: u64,
        prepass: bool,
    ) -> Self {
        debug_assert!(matches!(
            (&group2, &group2_key),
            (Group2Bind::None, Group2Key::None)
                | (
                    Group2Bind::Owned(_),
                    Group2Key::Buffers(_) | Group2Key::Baked(_) | Group2Key::Surface(_)
                )
                | (Group2Bind::Raw(_), Group2Key::Raw(_))
        ));
        Self {
            shader,
            state,
            bindings: MaterialBindings::new(group1, group2, pins),
            group2_key,
            pipelines: Vec::new(),
            pipelines_epoch,
            prepass,
        }
    }

    pub(super) fn deferred_unlit(state: RenderState, pipelines_epoch: u64, prepass: bool) -> Self {
        Self {
            shader: ShaderHandle::UNLIT,
            state,
            bindings: MaterialBindings::DeferredUnlit,
            group2_key: Group2Key::None,
            pipelines: Vec::new(),
            pipelines_epoch,
            prepass,
        }
    }

    pub(super) fn has_deferred_unlit(&self) -> bool {
        matches!(self.bindings, MaterialBindings::DeferredUnlit)
    }

    pub(super) fn bind_legacy_unlit(&mut self, group: wgpu::BindGroup) {
        debug_assert!(self.has_deferred_unlit());
        self.bindings = MaterialBindings::Group1(group);
    }

    pub(super) fn use_public_pbr(&mut self) {
        if matches!(self.group2_key, Group2Key::Baked(_))
            && let MaterialBindings::Owned(group1, _) = &self.bindings
        {
            self.bindings = MaterialBindings::Group1(group1.clone());
            self.group2_key = Group2Key::None;
            self.pipelines.clear();
        }
    }

    pub(super) fn private_group_matches(
        &self,
        candidate: Option<&(Group2Key, wgpu::BindGroup)>,
    ) -> bool {
        match (&self.group2_key, &self.bindings, candidate) {
            (
                old @ (Group2Key::Baked(_) | Group2Key::Surface(_)),
                MaterialBindings::Owned(_, group),
                Some((key, expected)),
            ) => old == key && group == expected,
            (Group2Key::Baked(_) | Group2Key::Surface(_), _, _) => false,
            (_, _, candidate) => candidate.is_none(),
        }
    }

    pub(super) fn restore_under_surface(
        &mut self,
        baked: Option<(crate::scene::baked::BakedMode, &wgpu::BindGroup)>,
    ) {
        if matches!(self.group2_key, Group2Key::Surface(_))
            && let MaterialBindings::Owned(group1, _) = &self.bindings
        {
            let group1 = group1.clone();
            (self.bindings, self.group2_key) = match baked {
                Some((mode, group)) => (
                    MaterialBindings::Owned(group1, group.clone()),
                    Group2Key::Baked(mode),
                ),
                None => (MaterialBindings::Group1(group1), Group2Key::None),
            };
            self.pipelines.clear();
        }
    }

    pub(super) fn cooked_shader(&self) -> CookedShaderKey {
        match &self.bindings {
            MaterialBindings::Streamed(groups) => groups.shader,
            _ => CookedShaderKey::Public,
        }
    }

    pub(super) fn cooked_epoch(&self) -> Option<u64> {
        match &self.bindings {
            MaterialBindings::Streamed(groups) => groups.cooked_epoch,
            _ => None,
        }
    }

    /// A global selection revision can advance for a different material.
    /// Verify every selected identity before advancing this material's stamp.
    pub(super) fn cooked_matches(&self, slots: Option<&CookedSlots<'_>>) -> bool {
        if self.cooked_epoch() == slots.map(|current| current.epoch) {
            return true;
        }
        let (MaterialBindings::Streamed(groups), Some(slots)) = (&self.bindings, slots) else {
            return false;
        };
        groups.cooked_epoch.is_some()
            && groups
                .textures
                .iter()
                .zip(&slots.slots)
                .all(|(old, new)| match (old, new) {
                    (None, None) => true,
                    (Some(old), Some((handle, _, view))) => {
                        old.handle == *handle
                            && old.lease.id() == view.lease.id()
                            && old.epoch == view.epoch
                    }
                    _ => false,
                })
    }

    pub(super) fn refresh_cooked_epoch(&mut self, epoch: u64) {
        if let MaterialBindings::Streamed(groups) = &mut self.bindings {
            debug_assert!(groups.cooked_epoch.is_some());
            groups.cooked_epoch = Some(epoch);
        }
    }

    pub(super) fn bindings(&self) -> &MaterialBindings {
        &self.bindings
    }
}

pub(super) struct MaterialMirror {
    pub(super) generation: u32,
    pub(super) revision: u64,
    pub(super) binding_revision: u64,
    pub(super) params_len: u16,
    /// Whether the shader has a mirror of the handle's generation.
    pub(super) shader_present: bool,
    /// The legacy buffer is absent, or needs the latest scene parameters.
    pub(super) legacy_params_dirty: bool,
    /// The epochs of the four textures, then of the four storage buffers.
    pub(super) deps: [u64; 8],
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
    pub(super) paged_meshes: BTreeMap<u32, PagedMesh>,
    pub(super) textures: Vec<Option<TextureMirror>>,
    pub(super) buffers: Vec<Option<BufferMirror>>,
    pub(super) shaders: Vec<Option<ShaderMirror>>,
    pub(super) materials: Vec<Option<MaterialMirror>>,
    /// At least one compatible Unlit uniform was deferred for this scene.
    pub(super) deferred_unlit_params: bool,
    /// A texture or mesh could not be realised. Retry on the next resource
    /// change: another renderer's discarded batch may restore its CPU data
    /// without bumping the scene revision.
    pub(super) resource_sync_incomplete: bool,
    pub(super) stream_epoch: u64,
    pub(super) instrumentation: SyncInstrumentation,
}

impl Mirrors {
    pub(super) fn clear_stream_materials_with_textures(
        &mut self,
        retain_buffer: impl Fn(&BufferPin) -> bool,
        retain_texture: impl Fn(&TexturePin) -> bool,
    ) {
        for entry in &mut self.materials {
            if entry
                .as_ref()
                .and_then(|material| material.gpu.as_ref())
                .is_some_and(|gpu| match gpu.bindings() {
                    MaterialBindings::Streamed(groups) => {
                        groups.pins.iter().flatten().any(|pin| !retain_buffer(pin))
                            || groups
                                .textures
                                .iter()
                                .flatten()
                                .any(|pin| !retain_texture(pin))
                    }
                    _ => false,
                })
            {
                *entry = None;
            }
        }
    }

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
                if let Some(m) = entry
                    && live(i as u32) != Some(gen_of(m))
                {
                    *entry = None;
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

#[derive(Clone, Copy)]
pub(super) enum ResourceArena {
    Textures,
    Buffers,
    Shaders,
    Meshes,
    Materials,
}

#[cfg(not(test))]
#[derive(Default)]
pub(super) struct SyncInstrumentation;

#[cfg(not(test))]
impl SyncInstrumentation {
    #[inline(always)]
    pub(super) fn scan(&mut self, _: ResourceArena) {}

    #[inline(always)]
    pub(super) fn material_bind_group_created(&self) {}
}

#[cfg(test)]
#[derive(Default)]
pub(super) struct SyncInstrumentation {
    pub(super) scans: [u64; 5],
    pub(super) material_bind_groups_created: std::sync::atomic::AtomicU64,
}

#[cfg(test)]
impl SyncInstrumentation {
    pub(super) fn scan(&mut self, arena: ResourceArena) {
        self.scans[arena as usize] += 1;
    }

    pub(super) fn material_bind_group_created(&self) {
        self.material_bind_groups_created
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use std::mem::size_of;

    use super::*;

    // Layout replicas of the R5 mirrors with the same field types and order.
    #[allow(dead_code)]
    struct R5MaterialGpu {
        shader: ShaderHandle,
        state: RenderState,
        group1: wgpu::BindGroup,
        group2: Group2Bind,
        group2_key: Group2Key,
        pipelines: Vec<(u32, TargetKey, bool, Option<u32>)>,
        pipelines_epoch: u64,
        prepass: bool,
    }

    #[allow(dead_code)]
    struct R5MaterialMirror {
        generation: u32,
        revision: u64,
        binding_revision: u64,
        params_len: usize,
        deps: [u64; 9],
        params: Option<wgpu::Buffer>,
        gpu: Option<R5MaterialGpu>,
    }

    #[test]
    fn material_slot_is_no_larger_than_r5_in_the_same_build() {
        let previous = size_of::<Option<R5MaterialMirror>>();
        let current = size_of::<Option<MaterialMirror>>();
        assert!(
            current <= previous,
            "material slot grew from {previous} to {current} B"
        );
        eprintln!(
            "material slot: R5={previous} B current={current} B, streamed box payload={} B",
            size_of::<LeasedGroups>(),
        );

        let mut r5 = Vec::<Option<R5MaterialMirror>>::new();
        let mut current_table = Vec::<Option<MaterialMirror>>::new();
        for i in 0..10_000 {
            slot(&mut r5, i);
            slot(&mut current_table, i);
            if i == 999 || i == 9999 {
                eprintln!(
                    "{} slots: R5 capacity={} ({} B), current capacity={} ({} B)",
                    i + 1,
                    r5.capacity(),
                    r5.capacity() * previous,
                    current_table.capacity(),
                    current_table.capacity() * current,
                );
            }
        }
    }
}
