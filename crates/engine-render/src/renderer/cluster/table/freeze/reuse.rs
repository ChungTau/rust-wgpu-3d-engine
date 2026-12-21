use super::*;

pub(in crate::renderer::cluster) fn matches_resident(
    input: &TableInput<'_>,
    table: &ClusterTable,
    direct_batches: u32,
    kind: impl Fn(&Batch) -> Option<bool>,
) -> bool {
    if table.feedback.is_some() || validate_input(input, table.batches.len()).is_err() {
        return false;
    }

    let mut cursor = Cursor::default();
    let mut direct = 0;
    let walked = walk(input.draws, input.batches, |at, batch, draws| {
        match (kind(batch), table.batches[at].as_ref()) {
            (Some(true), Some(range)) => cursor.batch(input, table, batch, draws, range),
            (Some(false), None) => {
                direct += 1;
                Ok(())
            }
            (None, None) => Ok(()),
            _ => Err(ClusterReason::StaleInput),
        }
    });
    walked.is_ok()
        && direct == direct_batches
        && cursor.materials as usize == table.materials.len()
        && cursor.placements as usize == table.placements.len()
        && cursor.pages as usize == table.pages.len()
        && cursor.runs as usize == table.runs.len()
        && cursor.slots as usize == table.slots.len()
}

#[derive(Default)]
struct Cursor {
    materials: u32,
    placements: u32,
    pages: u32,
    runs: u32,
    slots: u32,
}

impl Cursor {
    fn batch(
        &mut self,
        input: &TableInput<'_>,
        table: &ClusterTable,
        batch: &Batch,
        draws: Range<usize>,
        range: &BatchRange,
    ) -> Result<(), ClusterReason> {
        let stale = ClusterReason::StaleInput;
        let mesh = input.mirrors.paged_meshes.get(&batch.mesh).ok_or(stale)?;
        let (first_page, pages) = input.cut.draw_pages(mesh.handle).ok_or(stale)?;
        let live_material = material(input, batch)?;
        if range.material != self.materials
            || table.materials.get(range.material as usize) != Some(&live_material)
            || range.runs.start != self.runs
            || range.slots.start != self.slots
        {
            return Err(stale);
        }
        self.materials += 1;

        // The first placement's runs identify the pages in cut order.
        let first_run = self.runs as usize;
        let first_placement = table
            .runs
            .get(first_run..first_run + pages.len())
            .ok_or(stale)?;
        for (local, (run, source)) in first_placement.iter().zip(pages).enumerate() {
            if run.page > self.pages
                || table.pages.get(run.page as usize)
                    != Some(&page(
                        input,
                        mesh.handle,
                        mesh.asset_revision,
                        first_page + local,
                        source,
                    )?)
            {
                return Err(stale);
            }
            if run.page == self.pages {
                self.pages += 1;
            }
        }
        placements(
            input,
            batch,
            draws,
            mesh.handle,
            (live_material.handle, range.material),
            |live| {
                let stored = table
                    .placements
                    .get(self.placements as usize)
                    .ok_or(stale)?;
                if !matches_placement(stored, &live) {
                    return Err(stale);
                }
                // The same immutable cut supplies the original meshlets. Only
                // compare the run boundaries and page/placement mapping here.
                for (source, first) in pages.iter().zip(first_placement) {
                    let run = table.runs.get(self.runs as usize).ok_or(stale)?;
                    let end = self.slots + index(source.meshlets.len())?;
                    if run.placement != self.placements
                        || run.page != first.page
                        || run.slots != (self.slots..end)
                    {
                        return Err(stale);
                    }
                    self.runs += 1;
                    self.slots = end;
                }
                self.placements += 1;
                Ok(())
            },
        )?;
        if range.runs.end != self.runs || range.slots.end != self.slots {
            return Err(stale);
        }
        Ok(())
    }
}

fn matches_placement(stored: &TablePlacement, live: &TablePlacement) -> bool {
    stored.key == live.key
        && stored.population_revision == live.population_revision
        && stored.draw == live.draw
        && stored.ordinal == live.ordinal
        && stored.absolute_instance == live.absolute_instance
        && stored.material == live.material
        && stored.cull == live.cull
        && stored.model.to_cols_array().map(f32::to_bits)
            == live.model.to_cols_array().map(f32::to_bits)
        && bytemuck::bytes_of(&stored.tint) == bytemuck::bytes_of(&live.tint)
}
