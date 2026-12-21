//! Private sorted thin glass, specular antialiasing, and height fog bindings.

mod shader;

use std::collections::{BTreeMap, HashMap, hash_map::Entry};

use bytemuck::{Pod, Zeroable};

use crate::scene::baked::BakedMode;
use crate::{
    BlendMode, GlassRefraction, MaterialHandle, Scene, ShaderHandle, SurfaceEffects, ThinGlass,
    UploadQueue,
};

use super::{Renderer, budget::Collector};
pub(super) use shader::Cache;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum Mode {
    Standard,
    Pbr,
    Baked(BakedMode),
}

impl Mode {
    fn baked(self) -> bool {
        matches!(self, Self::Baked(_))
    }
}

/// Why a requested optional effect uses the ordinary output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SurfaceFallback {
    /// This shader does not implement the requested effect.
    ShaderCoverage,
    /// The material has private application or cooked resource bindings.
    MaterialBindings,
    /// Thin glass needs a depth-tested, sorted straight-alpha pass.
    RequiresSortedDepth,
    /// The visibility renderer or other non-forward path owns the draw.
    UnsupportedDraw,
    /// Device binding limits are insufficient.
    DeviceLimits,
    /// An optional upload could not fit the current frame allowance.
    UploadBudget,
    /// The private module, resource or pipeline failed device validation.
    DeviceSetup,
}

/// Effective state of one surface effect.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SurfaceStatus {
    /// Disabled for this draw.
    Off,
    /// Applied by the private lit shader.
    Applied,
    /// An explicit request uses ordinary shading instead.
    Fallback(SurfaceFallback),
}

/// Effective transmission path for thin glass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum RefractionStatus {
    /// No refracted environment sample is taken.
    Off,
    /// Environment-only refraction. Total internal reflection is per pixel.
    Environment,
    /// Scene-color requires a separate opaque copy with preserved depth.
    /// The renderer uses environment refraction when available.
    SceneColorUnsupported,
    /// An environment was requested but neither local nor global IBL is available.
    EnvironmentUnavailable,
}

/// Latest surface decisions for a synchronized material. Sky and custom
/// shaders retain their own output. Fog covers the eligible Standard and PBR
/// fragments drawn by the engine, including eligible alpha-tested surfaces.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SurfaceEffectsReport {
    /// PBR specular antialiasing.
    pub specular_aa: SurfaceStatus,
    /// Height fog.
    pub height_fog: SurfaceStatus,
    /// Sorted thin glass.
    pub glass: SurfaceStatus,
    /// Refraction decision.
    pub refraction: RefractionStatus,
    /// Whether refraction uses the available environment sources this frame.
    /// Scene-color fallback can use these sources too.
    pub samples_transmission: bool,
    /// Whether local box probes can contribute to this glass material.
    /// Uncovered fragments use global IBL.
    pub local_glass_probes: bool,
}

impl SurfaceEffectsReport {
    fn disable(&mut self, reason: SurfaceFallback) {
        for status in [&mut self.specular_aa, &mut self.height_fog, &mut self.glass] {
            if *status == SurfaceStatus::Applied {
                *status = SurfaceStatus::Fallback(reason);
            }
        }
        if self.refraction != RefractionStatus::SceneColorUnsupported {
            self.refraction = RefractionStatus::Off;
        }
        self.samples_transmission = false;
        self.local_glass_probes = false;
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Params {
    fog_color_density: [f32; 4],
    fog_height_aa: [f32; 4],
    glass_ior_transmit: [f32; 4],
}

impl Params {
    fn new(
        settings: SurfaceEffects,
        glass: Option<ThinGlass>,
        transmit: bool,
        blend: BlendMode,
    ) -> Self {
        let mut result = Self::zeroed();
        if let Some(fog) = settings.height_fog {
            result.fog_color_density = [fog.color.r, fog.color.g, fog.color.b, fog.density];
            result.fog_height_aa[0] = fog.reference_height;
            result.fog_height_aa[1] = fog.falloff;
        }
        if let Some(aa) = settings.specular_aa {
            result.fog_height_aa[2] = aa.strength;
            result.fog_height_aa[3] = aa.max_variance;
        }
        if let Some(glass) = glass {
            result.glass_ior_transmit[0] = glass.index_of_refraction;
            result.glass_ior_transmit[1] = f32::from(u8::from(transmit));
        }
        result.glass_ior_transmit[2] = f32::from(u8::from(blend == BlendMode::Premultiplied));
        result
    }

    fn key(self, baked_epoch: Option<u64>) -> BindingKey {
        BindingKey {
            baked_epoch,
            bits: bytemuck::cast(self),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct BindingKey {
    baked_epoch: Option<u64>,
    bits: [u32; 12],
}

struct Gpu {
    params: wgpu::Buffer,
    group: wgpu::BindGroup,
}

#[derive(Clone, Copy)]
struct Slot {
    report: SurfaceEffectsReport,
    selection: Option<(Mode, BindingKey)>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Stamp {
    revision: u64,
    probes: Option<u64>,
    sorted_depth: bool,
    forward: bool,
}

#[derive(Default)]
pub(super) struct State {
    scene: u64,
    stamp: Option<Stamp>,
    materials: BTreeMap<MaterialHandle, Slot>,
    groups: HashMap<BindingKey, Gpu>,
}

impl State {
    pub(super) fn binding(&self, material: MaterialHandle) -> Option<(Mode, &wgpu::BindGroup)> {
        let (mode, key) = self.materials.get(&material)?.selection?;
        self.groups.get(&key).map(|gpu| (mode, &gpu.group))
    }

    pub(super) fn inventory(&self, collector: &mut Collector) {
        for gpu in self.groups.values() {
            collector.buffer(&gpu.params);
        }
        collector.cpu((self.materials.len() * size_of::<(MaterialHandle, Slot)>()) as u64);
    }
}

impl Renderer {
    /// Returns the latest surface effects report for the material from the
    /// synchronized scene. `None` means the renderer has no evaluated
    /// request for this material.
    pub fn surface_effects_report(&self, material: MaterialHandle) -> Option<SurfaceEffectsReport> {
        self.surface
            .as_deref()?
            .materials
            .get(&material)
            .map(|slot| slot.report)
    }

    pub(super) fn sync_surface(
        &mut self,
        device: &wgpu::Device,
        scene: &Scene,
        uploads: &mut UploadQueue,
        baked_changed: bool,
    ) -> bool {
        let Some(requests) = scene
            .surface_effects
            .as_ref()
            .filter(|requests| requests.active())
        else {
            return self.surface.take().is_some();
        };
        let forward = self.visibility_mode() == crate::visibility::VisibilityMode::Disabled;
        let sorted_depth =
            self.settings.depth_format.is_some() && !self.settings.order_independent_transparency;
        let probes = self
            .baked
            .as_deref()
            .and_then(super::baked::State::resources);
        let state = self.surface.get_or_insert_with(Default::default);
        let stamp = Stamp {
            revision: scene.resource_changes.full,
            probes: probes.map(|p| p.epoch),
            sorted_depth,
            forward,
        };
        if state.scene == scene.id() && state.stamp == Some(stamp) && !baked_changed {
            return false;
        }
        state.scene = scene.id();
        state.stamp = Some(stamp);
        state.materials.clear();
        let mut previous_groups = std::mem::take(&mut state.groups);
        let supports_probes = scene
            .baked_lighting_asset()
            .is_some_and(|asset| !asset.data().probes.is_empty())
            && probes.is_some();
        let caps = device.limits();
        let mut retry = false;
        for (index, generation, entry) in scene.materials.iter() {
            let handle = MaterialHandle::from_raw_parts(index, generation);
            let material = &entry.material;
            let glass = requests.glass.get(&handle).copied();
            if glass.is_none() && requests.lighting == SurfaceEffects::default() {
                continue;
            }
            let supported = matches!(material.shader, ShaderHandle::PBR | ShaderHandle::STANDARD);
            let exclusion = if !supported {
                Some(SurfaceFallback::ShaderCoverage)
            } else if material.raw_bind_group.is_some()
                || !material.buffers.is_empty()
                || scene.cooked_material(handle).is_some()
            {
                Some(SurfaceFallback::MaterialBindings)
            } else if !forward {
                Some(SurfaceFallback::UnsupportedDraw)
            } else {
                None
            };
            let aa_exclusion = exclusion
                .or((material.shader != ShaderHandle::PBR)
                    .then_some(SurfaceFallback::ShaderCoverage));
            let glass_exclusion = aa_exclusion.or((!sorted_depth
                || material.render_state.blend != BlendMode::AlphaBlend
                || !material.render_state.depth_test)
                .then_some(SurfaceFallback::RequiresSortedDepth));
            let applied = |requested, reason| match (requested, reason) {
                (false, _) => SurfaceStatus::Off,
                (true, Some(reason)) => SurfaceStatus::Fallback(reason),
                (true, None) => SurfaceStatus::Applied,
            };
            let mut report = SurfaceEffectsReport {
                specular_aa: applied(requests.lighting.specular_aa.is_some(), aa_exclusion),
                height_fog: applied(
                    requests.lighting.height_fog.is_some(),
                    exclusion.or(matches!(
                        material.render_state.blend,
                        BlendMode::Additive | BlendMode::Programmable
                    )
                    .then_some(SurfaceFallback::UnsupportedDraw)),
                ),
                glass: applied(glass.is_some(), glass_exclusion),
                refraction: if glass.is_some_and(|g| g.refraction == GlassRefraction::SceneColor) {
                    RefractionStatus::SceneColorUnsupported
                } else {
                    RefractionStatus::Off
                },
                samples_transmission: false,
                local_glass_probes: false,
            };
            let glass = glass.filter(|_| report.glass == SurfaceStatus::Applied);
            let use_local = glass.is_some() && supports_probes;
            if let Some(glass) = glass {
                let environment = use_local || scene.environment().is_some();
                report.local_glass_probes = use_local;
                report.samples_transmission =
                    environment && glass.refraction != GlassRefraction::None;
                report.refraction = match glass.refraction {
                    GlassRefraction::None => RefractionStatus::Off,
                    GlassRefraction::Environment if environment => RefractionStatus::Environment,
                    GlassRefraction::Environment => RefractionStatus::EnvironmentUnavailable,
                    GlassRefraction::SceneColor => RefractionStatus::SceneColorUnsupported,
                };
            }
            let mut slot = Slot {
                report,
                selection: None,
            };
            if glass.is_some()
                || report.specular_aa == SurfaceStatus::Applied
                || report.height_fog == SurfaceStatus::Applied
            {
                let baked = self
                    .baked
                    .as_deref()
                    .and_then(|state| state.binding(handle));
                let mode = if let Some((mode, _)) = baked {
                    Mode::Baked(mode)
                } else if use_local {
                    Mode::Baked(BakedMode::Grid)
                } else if material.shader == ShaderHandle::STANDARD {
                    Mode::Standard
                } else {
                    Mode::Pbr
                };
                let baked = probes.filter(|_| mode.baked());
                let settings = SurfaceEffects {
                    specular_aa: requests
                        .lighting
                        .specular_aa
                        .filter(|_| report.specular_aa == SurfaceStatus::Applied),
                    height_fog: requests
                        .lighting
                        .height_fog
                        .filter(|_| report.height_fog == SurfaceStatus::Applied),
                };
                let params = Params::new(
                    settings,
                    glass,
                    report.samples_transmission,
                    material.render_state.blend,
                );
                let key = params.key(baked.map(|gpu| gpu.epoch));
                let result = match state.groups.entry(key) {
                    Entry::Occupied(_) => Ok(()),
                    Entry::Vacant(entry) => {
                        let group = match previous_groups.remove(&key) {
                            Some(gpu) => Ok(gpu),
                            None => {
                                let cache =
                                    self.pipelines.surface.get_or_insert_with(Default::default);
                                build_group(device, uploads, cache, &caps, mode, baked, params)
                            }
                        };
                        group.map(|gpu| {
                            entry.insert(gpu);
                        })
                    }
                };
                match result {
                    Ok(()) => slot.selection = Some((mode, key)),
                    Err(reason) => {
                        retry |= reason == SurfaceFallback::UploadBudget;
                        slot.report.disable(reason);
                    }
                }
                // Modes may share the same resource group; each used mode
                // still needs its distinct reflected shader module.
                if slot.selection.is_some() {
                    let cache = self.pipelines.surface.get_or_insert_with(Default::default);
                    if let Err(error) = cache.prepare(device, mode) {
                        log::debug!("surface effects shader rejected: {error}");
                        slot.report.disable(SurfaceFallback::DeviceSetup);
                        slot.selection = None;
                    }
                }
            }
            state.materials.insert(handle, slot);
        }
        if retry {
            state.stamp = None;
        }
        true
    }

    pub(super) fn clear_surface_gpu(&mut self) {
        if self.surface.take().is_none() {
            return;
        }
        for mirror in &mut self.mirrors.materials {
            if mirror
                .as_ref()
                .and_then(|m| m.gpu.as_ref())
                .is_some_and(|gpu| matches!(gpu.group2_key, crate::pipeline::Group2Key::Surface(_)))
            {
                *mirror = None;
            }
        }
        self.synced_revision = 0;
    }

    pub(super) fn fall_back_surface_pipelines(&mut self) -> bool {
        let Some(state) = self.surface.as_deref_mut() else {
            return false;
        };
        if state.groups.is_empty() {
            return false;
        }
        state.groups.clear();
        for (handle, slot) in &mut state.materials {
            if slot.selection.take().is_some() {
                slot.report.disable(SurfaceFallback::DeviceSetup);
                let gpu = self
                    .mirrors
                    .materials
                    .get_mut(handle.index() as usize)
                    .and_then(Option::as_mut)
                    .filter(|m| m.generation == handle.generation())
                    .and_then(|m| m.gpu.as_mut());
                if let Some(gpu) = gpu {
                    let baked = self
                        .baked
                        .as_deref()
                        .and_then(|state| state.binding(*handle));
                    gpu.restore_under_surface(baked);
                }
            }
        }
        true
    }
}

fn build_group(
    device: &wgpu::Device,
    uploads: &mut UploadQueue,
    cache: &mut Cache,
    limits: &wgpu::Limits,
    mode: Mode,
    baked: Option<&super::baked::Gpu>,
    params: Params,
) -> Result<Gpu, SurfaceFallback> {
    let bytes = size_of::<Params>() as u64;
    if limits.max_bind_groups < 4
        || limits.max_uniform_buffers_per_shader_stage < 4 + u32::from(mode.baked())
        || limits.max_uniform_buffer_binding_size < bytes
        || limits.max_bindings_per_bind_group < 9
    {
        return Err(SurfaceFallback::DeviceLimits);
    }
    if !uploads.can_admit_ordinary(bytes) {
        return Err(SurfaceFallback::UploadBudget);
    }
    let layout = cache.prepare(device, mode).map_err(|error| {
        log::debug!("surface effects shader rejected: {error}");
        SurfaceFallback::DeviceSetup
    })?;
    let (gpu, error) = crate::scope::capture(device, || {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("surface effects"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let mut entries: Vec<_> = baked.into_iter().flat_map(|gpu| gpu.bindings()).collect();
        entries.push(wgpu::BindGroupEntry {
            binding: 4,
            resource: buffer.as_entire_binding(),
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("surface effects"),
            layout,
            entries: &entries,
        });
        Gpu {
            params: buffer,
            group,
        }
    });
    if let Some(error) = error {
        log::debug!("surface effects bind group rejected: {error}");
        return Err(SurfaceFallback::DeviceSetup);
    }
    uploads
        .stage_buffer(&gpu.params, 0, bytemuck::bytes_of(&params))
        .map_err(|_| SurfaceFallback::UploadBudget)?;
    Ok(gpu)
}
