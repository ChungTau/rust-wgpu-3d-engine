//! Exact read-only page and material resolution for visibility.

use crate::material::RenderState;
use crate::pipeline::CookedShaderKey;
use crate::renderer::mirrors::{Group2Bind, MaterialBindings};
use crate::renderer::streaming::{SampledView, TexturePin};
use crate::scene::{Scene, cooked::CookedMaterialKind};
use crate::streaming::codec::{Decode, Sampling};
use crate::streaming::geometry::ResidentCut;
use crate::streaming::session::GeometryCandidate;
use crate::visibility::VisibilityReason;
use crate::{PbrParams, ShaderHandle};

use super::super::table::{MaterialSample, PageVertexLayout, TablePage, TextureSample};
use super::{MAX_PAGES, Renderer};

pub(super) fn page<'a>(
    cut: &'a ResidentCut,
    meta: &TablePage,
) -> Result<&'a GeometryCandidate, VisibilityReason> {
    if meta.layout != PageVertexLayout::Standard
        || meta.range.stride != 48
        || meta.topology != engine_core::PrimitiveTopology::TriangleList
    {
        return Err(VisibilityReason::Layout);
    }
    let (first, pages) = cut.draw_pages(meta.mesh).ok_or(VisibilityReason::Stale)?;
    let index = (meta.cut_page as usize)
        .checked_sub(first)
        .ok_or(VisibilityReason::Stale)?;
    let physical = pages.get(index).ok_or(VisibilityReason::Stale)?;
    let candidate = &physical.candidate;
    let lease = candidate.lease();
    let intent = candidate.intent();
    let target = intent.target();
    if physical.node != meta.node
        || !intent.current()
        || lease.id() != meta.allocation
        || lease.key() != meta.key
        || target.slot != meta.mesh.index()
        || target.generation != meta.mesh.generation()
        || target.binding_epoch != meta.binding
        || target.logical_revision != meta.revision
        || intent.epoch() != meta.intent_epoch
        || physical.draw_range(meta.layout.stride()).as_ref().ok() != Some(&meta.range)
    {
        return Err(VisibilityReason::Stale);
    }
    // R10's storage shader still assumes a standalone page with its
    // original vertex/index layout. The caller can fall back to R9/draws.
    if candidate.slab().is_some() {
        return Err(VisibilityReason::Layout);
    }
    let buffer = lease
        .downcast_resource::<wgpu::Buffer>()
        .ok_or(VisibilityReason::Stale)?;
    if buffer.size() != lease.bytes() || !buffer.usage().contains(wgpu::BufferUsages::STORAGE) {
        return Err(VisibilityReason::Layout);
    }
    Ok(candidate)
}

pub(super) fn page_buffers<'a>(
    count: usize,
    pages: &'a [Option<&'a GeometryCandidate>; MAX_PAGES],
) -> Result<[&'a wgpu::Buffer; MAX_PAGES], VisibilityReason> {
    let resolve = |at: usize| {
        pages[at]
            .and_then(|page| page.lease().downcast_resource::<wgpu::Buffer>())
            .ok_or(VisibilityReason::Stale)
    };
    let first = resolve(0)?;
    let mut buffers = [first; MAX_PAGES];
    for (at, slot) in buffers.iter_mut().enumerate().take(count).skip(1) {
        *slot = resolve(at)?;
    }
    Ok(buffers)
}

pub(super) struct Base<'a> {
    pub(super) pin: &'a TexturePin,
    pub(super) sampled: SampledView<'a>,
    pub(super) sampler: &'a wgpu::Sampler,
    texture: TextureSample,
}

pub(super) fn materials<'a>(
    renderer: &'a Renderer,
    scene: &Scene,
    list: &[MaterialSample],
) -> Result<Base<'a>, VisibilityReason> {
    let mut base: Option<Base<'a>> = None;
    for item in list {
        let next = material(renderer, scene, item)?;
        if base
            .as_ref()
            .is_some_and(|prior| !same_texture(prior.texture, next.texture))
        {
            return Err(VisibilityReason::UnsupportedMaterial);
        }
        base = Some(next);
    }
    base.ok_or(VisibilityReason::UnsupportedMaterial)
}

fn material<'a>(
    renderer: &'a Renderer,
    scene: &Scene,
    sample: &MaterialSample,
) -> Result<Base<'a>, VisibilityReason> {
    let Some(texture) = sample.textures[0] else {
        return Err(VisibilityReason::UnsupportedMaterial);
    };
    if sample.shader != ShaderHandle::PBR
        || sample.kind != CookedShaderKey::Public
        || sample.textures[1..].iter().any(Option::is_some)
        || texture.encoding.decode != Decode::Direct
        || texture.encoding.sampling != Sampling::Filtering
        || !texture.encoding.format.is_srgb()
        || !sample.pbr.is_some_and(supported_params)
    {
        return Err(VisibilityReason::UnsupportedMaterial);
    }
    let entry = scene
        .materials
        .get(sample.handle.index(), sample.handle.generation())
        .ok_or(VisibilityReason::Stale)?;
    if entry.revision != sample.revision || entry.binding_revision != sample.binding_revision {
        return Err(VisibilityReason::Stale);
    }
    let pbr = &entry.material;
    if pbr.pbr_params() != sample.pbr
        || pbr.render_state != RenderState::opaque()
        || pbr.raw_bind_group.is_some()
        || !pbr.buffers.is_empty()
        || pbr.textures[1..].iter().any(Option::is_some)
    {
        return Err(VisibilityReason::UnsupportedMaterial);
    }
    let authored = scene
        .cooked_material(sample.handle)
        .ok_or(VisibilityReason::UnsupportedMaterial)?;
    let CookedMaterialKind::Pbr(slots) = authored.kind else {
        return Err(VisibilityReason::UnsupportedMaterial);
    };
    let authored_base = slots[0].ok_or(VisibilityReason::UnsupportedMaterial)?;
    if slots[1..].iter().any(Option::is_some)
        || authored_base.sampler != texture.sampler
        || scene.resolve(authored_base.texture).ok() != Some(texture.handle)
    {
        return Err(VisibilityReason::UnsupportedMaterial);
    }
    let gpu = renderer
        .mirrors
        .materials
        .get(sample.handle.index() as usize)
        .and_then(Option::as_ref)
        .filter(|mirror| {
            mirror.generation == sample.handle.generation()
                && mirror.revision == sample.revision
                && mirror.binding_revision == sample.binding_revision
        })
        .and_then(|mirror| mirror.gpu.as_ref())
        .ok_or(VisibilityReason::Stale)?;
    let MaterialBindings::Streamed(groups) = gpu.bindings() else {
        return Err(VisibilityReason::UnsupportedMaterial);
    };
    let pin = groups.textures[0].as_ref().ok_or(VisibilityReason::Stale)?;
    if groups.textures[1..].iter().any(Option::is_some)
        || groups.pins.iter().any(Option::is_some)
        || !matches!(groups.group2, Group2Bind::None)
        || pin.handle != texture.handle
        || pin.lease.id() != texture.allocation
        || pin.epoch != texture.view_epoch
    {
        return Err(VisibilityReason::Stale);
    }
    let stream = renderer
        .streaming
        .as_deref()
        .ok_or(VisibilityReason::NoSession)?;
    let sampled = stream
        .cluster_sampled(texture.handle)
        .ok_or(VisibilityReason::Stale)?;
    if sampled.epoch != texture.view_epoch
        || sampled.lease.id() != texture.allocation
        || sampled.lease.key() != texture.key
        || sampled.lease.revision() != texture.revision
        || sampled.encoding != texture.encoding
        || sampled.base != texture.base
        || sampled.dimensions != texture.dimensions
    {
        return Err(VisibilityReason::Stale);
    }
    let sampler = renderer
        .pipelines
        .cooked
        .as_deref()
        .and_then(|cache| cache.checked_sampler(texture.sampler))
        .ok_or(VisibilityReason::Stale)?;
    Ok(Base {
        pin,
        sampled,
        sampler,
        texture,
    })
}

fn supported_params(pbr: PbrParams) -> bool {
    pbr.flags == 0
        && pbr.alpha_cutoff == 0.0
        && pbr
            .base_color
            .into_iter()
            .chain(pbr.emissive)
            .chain([
                pbr.metallic,
                pbr.roughness,
                pbr.normal_scale,
                pbr.occlusion_strength,
            ])
            .all(f32::is_finite)
}

fn same_texture(a: TextureSample, b: TextureSample) -> bool {
    a.handle == b.handle
        && a.allocation == b.allocation
        && a.key == b.key
        && a.revision == b.revision
        && a.view_epoch == b.view_epoch
        && a.sampler == b.sampler
        && a.encoding == b.encoding
        && a.base == b.base
        && a.dimensions == b.dimensions
}
