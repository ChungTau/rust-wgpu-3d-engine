use super::*;
use crate::NodeHandle;
use crate::renderer::mirrors::MaterialBindings;
use crate::renderer::streaming::geometry::DrawMesh;
use crate::scene::{PlacementSample, cooked::CookedMaterialKind};
use crate::streaming::geometry::CutPage;

pub(super) fn resident(
    input: &TableInput<'_>,
    cost: TableCost,
    charge: TableCharge,
) -> Result<ClusterTable, ClusterReason> {
    if input.batches.len() != cost.batches
        || input.cut.draw_page_count() != cost.page_map
        || input.draws.len() != cost.draws
    {
        return Err(ClusterReason::StaleInput);
    }
    let mut table = ClusterTable {
        batches: vector(cost.batches)?,
        materials: vector(cost.materials)?,
        placements: vector(cost.placements)?,
        pages: vector(cost.pages)?,
        runs: vector(cost.runs)?,
        slots: vector(cost.resident_slots as usize)?,
        feedback: None,
        _charge: charge,
    };
    table.batches.resize_with(cost.batches, || None);
    let mut page_map = vector(cost.page_map)?;
    page_map.resize(cost.page_map, usize::MAX);
    walk(
        input.draws,
        input.batches,
        input.eligible,
        |at, batch, draws| {
            let mesh = input
                .mirrors
                .paged_meshes
                .get(&batch.mesh)
                .ok_or(ClusterReason::StaleInput)?;
            let (first, pages) = input
                .cut
                .draw_pages(mesh.handle)
                .ok_or(ClusterReason::StaleInput)?;
            let page_end = first.checked_add(pages.len()).ok_or(ClusterReason::Limit)?;
            let page_indices = page_map
                .get_mut(first..page_end)
                .ok_or(ClusterReason::StaleInput)?;
            if page_indices
                .first()
                .is_none_or(|mapped| *mapped == usize::MAX)
            {
                if !matches!(
                    DrawMesh::resolve(input.mirrors, Some(input.cut), batch.mesh),
                    Some(DrawMesh::Paged(_))
                ) {
                    return Err(ClusterReason::StaleInput);
                }
                for ((local, source), mapped) in
                    pages.iter().enumerate().zip(page_indices.iter_mut())
                {
                    *mapped = table.pages.len();
                    push(
                        &mut table.pages,
                        cost.pages,
                        page(
                            input,
                            mesh.handle,
                            mesh.asset_revision,
                            first + local,
                            source,
                        )?,
                    )?;
                }
            }
            let material_id = index(table.materials.len())?;
            let material = material(input, batch)?;
            let material_handle = material.handle;
            push(&mut table.materials, cost.materials, material)?;
            let run_start = index(table.runs.len())?;
            let slot_start = index(table.slots.len())?;
            let mut absolute_instance = batch.first_instance;
            for draw_index in draws {
                let draw = &input.draws[draw_index];
                if draw.blended || draw.immediates {
                    return Err(ClusterReason::IncompatibleFrame);
                }
                let generation = input
                    .scene
                    .nodes
                    .live_generation(draw.node)
                    .ok_or(ClusterReason::StaleInput)?;
                let node_handle = NodeHandle::from_raw_parts(draw.node, generation);
                let node = input
                    .scene
                    .node(node_handle)
                    .ok_or(ClusterReason::StaleInput)?;
                if !node.visible
                    || node.material != material_handle
                    || node.instance_count() != draw.instances as usize
                    || crate::renderer::lod::node_mesh(input.levels, draw.node, node)
                        .is_none_or(|(selected, _)| selected != mesh.handle)
                {
                    return Err(ClusterReason::StaleInput);
                }
                for ordinal in 0..draw.instances {
                    let PlacementSample {
                        key,
                        population_revision,
                        model,
                        tint,
                    } = input
                        .scene
                        .placement(node_handle, ordinal)
                        .ok_or(ClusterReason::StaleInput)?;
                    let placement = index(table.placements.len())?;
                    push(
                        &mut table.placements,
                        cost.placements,
                        TablePlacement {
                            key: key.ok_or(ClusterReason::StaleInput)?,
                            population_revision: population_revision
                                .ok_or(ClusterReason::StaleInput)?,
                            draw: index(draw_index)?,
                            ordinal,
                            absolute_instance,
                            material: material_id,
                            model,
                            tint,
                            cull: input.stamp.settings.frustum_culling && node.cull,
                        },
                    )?;
                    for (&mapped, source) in page_indices.iter().zip(pages) {
                        let run = index(table.runs.len())?;
                        let start = index(table.slots.len())?;
                        for &meshlet in source.meshlets.iter() {
                            if meshlet
                                .first_index
                                .checked_add(meshlet.index_count)
                                .is_none_or(|end| end > table.pages[mapped].range.index_count)
                            {
                                return Err(ClusterReason::StaleInput);
                            }
                            push(
                                &mut table.slots,
                                cost.resident_slots as usize,
                                ResidentSlot { run, meshlet },
                            )?;
                        }
                        let end = index(table.slots.len())?;
                        push(
                            &mut table.runs,
                            cost.runs,
                            TableRun {
                                placement,
                                page: index(mapped)?,
                                slots: start..end,
                            },
                        )?;
                    }
                    absolute_instance = absolute_instance
                        .checked_add(1)
                        .ok_or(ClusterReason::Limit)?;
                }
            }
            table.batches[at] = Some(BatchRange {
                slots: slot_start..index(table.slots.len())?,
                runs: run_start..index(table.runs.len())?,
                material: material_id,
            });
            Ok(())
        },
    )?;
    if table.slots.len() != cost.resident_slots as usize
        || table.placements.len() != cost.placements
    {
        return Err(ClusterReason::StaleInput);
    }
    Ok(table)
}

fn page(
    input: &TableInput<'_>,
    mesh: MeshHandle,
    asset_revision: u64,
    cut_page: usize,
    source: &CutPage,
) -> Result<TablePage, ClusterReason> {
    let entry = input
        .scene
        .meshes
        .get(mesh.index(), mesh.generation())
        .ok_or(ClusterReason::StaleInput)?;
    let info = &entry.info;
    if info.topology != PrimitiveTopology::TriangleList {
        return Err(ClusterReason::IncompatibleFrame);
    }
    let layout = PageVertexLayout::resolve(&info.layout).ok_or(ClusterReason::IncompatibleFrame)?;
    let intent = source.candidate.intent();
    let target = intent.target();
    let allocation = source.candidate.lease().id();
    if target.scene_id != input.stamp.scene
        || target.device_generation != input.stamp.frame.device_generation
        || target.slot != mesh.index()
        || target.generation != mesh.generation()
        || target.logical_revision != asset_revision
    {
        return Err(ClusterReason::StaleInput);
    }
    Ok(TablePage {
        cut_page: index(cut_page)?,
        mesh,
        binding: target.binding_epoch,
        revision: target.logical_revision,
        key: intent.key(),
        intent_epoch: intent.epoch(),
        allocation,
        node: source.node,
        range: source
            .draw_range(layout.stride())
            .map_err(|_| ClusterReason::StaleInput)?,
        topology: info.topology,
        layout,
        mesh_bounds: info.bounds,
        mesh_uv: input.scene.cooked_uv_spans(mesh),
    })
}

fn material(input: &TableInput<'_>, batch: &Batch) -> Result<MaterialSample, ClusterReason> {
    let mirror = input
        .mirrors
        .materials
        .get(batch.material as usize)
        .and_then(Option::as_ref)
        .ok_or(ClusterReason::StaleInput)?;
    let gpu = mirror.gpu.as_ref().ok_or(ClusterReason::StaleInput)?;
    let handle = MaterialHandle::from_raw_parts(batch.material, mirror.generation);
    let source = input
        .scene
        .materials
        .get(handle.index(), handle.generation())
        .ok_or(ClusterReason::StaleInput)?;
    if source.revision != mirror.revision
        || source.binding_revision != mirror.binding_revision
        || source.material.shader != gpu.shader
        || !gpu.state.color_write
        || !matches!(
            gpu.shader,
            ShaderHandle::STANDARD | ShaderHandle::UNLIT | ShaderHandle::PBR
        )
    {
        return Err(ClusterReason::StaleInput);
    }

    let mut textures = [None; 5];
    if let MaterialBindings::Streamed(groups) = gpu.bindings() {
        let authored = input
            .scene
            .cooked_material(handle)
            .map(|binding| match binding.kind {
                CookedMaterialKind::Pbr(pbr) => pbr,
                CookedMaterialKind::Preview(preview) => [Some(preview), None, None, None, None],
            })
            .unwrap_or_default();
        for ((selected, pin), authored) in textures.iter_mut().zip(&groups.textures).zip(authored) {
            let Some(pin) = pin else { continue };
            let authored = authored.ok_or(ClusterReason::StaleInput)?;
            let texture = input
                .scene
                .resolve(authored.texture)
                .map_err(|_| ClusterReason::StaleInput)?;
            let sampled = (input.sampled)(texture).ok_or(ClusterReason::StaleInput)?;
            if texture != pin.handle
                || sampled.lease.id() != pin.lease.id()
                || sampled.epoch != pin.epoch
                || sampled.lease.key() != pin.lease.key()
                || sampled.lease.revision() != pin.lease.revision()
            {
                return Err(ClusterReason::StaleInput);
            }
            *selected = Some(TextureSample {
                handle: texture,
                sampler: authored.sampler,
                key: sampled.lease.key(),
                allocation: sampled.lease.id(),
                view_epoch: sampled.epoch,
                revision: sampled.lease.revision(),
                encoding: sampled.encoding,
                base: sampled.base,
                dimensions: sampled.dimensions,
            });
        }
    }
    Ok(MaterialSample {
        handle,
        pipeline: batch.pipeline,
        revision: mirror.revision,
        binding_revision: mirror.binding_revision,
        shader: gpu.shader,
        kind: gpu.cooked_shader(),
        pbr: source.material.pbr_params(),
        textures,
    })
}

fn index(at: usize) -> Result<u32, ClusterReason> {
    u32::try_from(at).map_err(|_| ClusterReason::Limit)
}

fn push<T>(values: &mut Vec<T>, limit: usize, value: T) -> Result<(), ClusterReason> {
    if values.len() >= limit {
        return Err(ClusterReason::Limit);
    }
    values.push(value);
    Ok(())
}
