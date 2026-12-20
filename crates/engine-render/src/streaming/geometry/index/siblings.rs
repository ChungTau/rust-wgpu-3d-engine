use engine_core::Aabb;

use super::super::super::Pack;
use super::super::super::manifest::wire::reserve;
use super::super::proof::{WitnessData, check_correspondence, inherited_error, little_float};
use super::super::{Error, GeometryPage, GeometryWitness, standalone, sum_bytes};
use super::{GeometryIndex, Siblings};

impl GeometryIndex {
    /// Read and validate every referenced page and complete authored sibling group.
    ///
    /// Unreferenced geometry entries in the same asset revision are rejected.
    pub fn verify(&self, pack: &Pack) -> Result<(), Error> {
        let index_key = self.index_entry.key;
        let source = self.pages[0].key.source;
        if pack.source_id() != source || standalone(pack, index_key)? != self.index_entry {
            return Err(Error::Directory(index_key));
        }
        for entry in pack.entries().iter().filter(|entry| {
            let key = entry.key;
            key.asset == index_key.asset
                && key.revision == index_key.revision
                && key.kind == index_key.kind
        }) {
            if entry.key != index_key
                && self
                    .pages
                    .get(entry.key.part.saturating_sub(1) as usize)
                    .is_none_or(|page| page.key.key != entry.key)
            {
                return Err(Error::Directory(entry.key));
            }
        }
        if self.authored.is_none() {
            for page in &self.pages {
                GeometryPage::read(pack, self, page.key.key.part)?;
            }
            return Ok(());
        }
        for (id, node) in self.nodes().iter().enumerate() {
            if node.children.is_empty() {
                continue;
            }
            let siblings = Siblings::new(self.nodes(), id as u32)?;
            let mut witnesses = reserve(siblings.len())?;
            for part in siblings.parts() {
                let mut page = GeometryPage::read(pack, self, part)?;
                let witness = page.take_witness();
                if witness.retained_bytes() > self.page_input(part)?.shape.witness_bytes()? {
                    return Err(Error::Limit("geometry witness retention"));
                }
                witnesses.push(witness);
            }
            let mut refs = reserve(siblings.len())?;
            refs.extend(siblings.parts().zip(&witnesses));
            self.validate_siblings(id as u32, &refs)?;
        }
        Ok(())
    }

    pub(crate) fn sibling_capture_bytes(&self, parent: u32) -> Result<u64, Error> {
        Siblings::new(self.nodes(), parent)?.scratch_bytes()
    }

    pub(crate) fn validate_siblings(
        &self,
        parent: u32,
        witnesses: &[(u32, &GeometryWitness)],
    ) -> Result<(), Error> {
        let siblings = Siblings::new(self.nodes(), parent)?;
        if witnesses.len() != siblings.len() {
            return Err(Error::Invalid("incomplete geometry sibling group"));
        }
        let mut ordered = reserve(witnesses.len())?;
        for &(part, witness) in witnesses {
            let input = self.page_input(part)?;
            let data = witness
                .data
                .as_ref()
                .ok_or(Error::Invalid("missing geometry witness"))?;
            if data.key != input.part.key || data.entry != input.entry {
                return Err(Error::Directory(input.part.key.key));
            }
            ordered.push((part, data));
        }
        ordered.sort_unstable_by_key(|(part, _)| *part);
        let mut proofs = ordered.iter().copied();
        let mut parent_bounds = Aabb::EMPTY;
        let mut parent_error = 0.0f32;
        for expected in siblings.parent.clone() {
            let data = next_proof(&mut proofs, expected)?;
            parent_bounds = parent_bounds.union(&data.bounds);
            parent_error = parent_error.max(data.error);
        }
        self.verify_node_summary(parent, parent_bounds, parent_error)?;
        for child in self.nodes()[parent as usize].children.clone() {
            let mut bounds = Aabb::EMPTY;
            let mut error = 0.0f32;
            for expected in self.nodes()[child as usize].parts.clone() {
                let data = next_proof(&mut proofs, expected)?;
                bounds = bounds.union(&data.bounds);
                error = error.max(data.error);
            }
            self.verify_node_summary(child, bounds, error)?;
        }
        let (parents, children) = ordered.split_at(siblings.parent.len());
        Self::verify_triangles(parents, children)
    }

    fn verify_node_summary(&self, id: u32, bounds: Aabb, error: f32) -> Result<(), Error> {
        let authored = self
            .authored
            .as_ref()
            .ok_or(Error::Invalid("missing geometry sibling metadata"))?;
        if bounds != authored.nodes[id as usize].local_bounds
            || error != self.nodes()[id as usize].error
        {
            return Err(Error::Invalid("geometry sibling bounds or error summary"));
        }
        Ok(())
    }

    fn verify_triangles(
        parents: &[(u32, &WitnessData)],
        children: &[(u32, &WitnessData)],
    ) -> Result<(), Error> {
        let mut child_triangles = children.iter().flat_map(|(_, data)| data.triangles());
        for (parent, mark) in parents.iter().flat_map(|(_, data)| data.triangles()) {
            let count = mark.children();
            let mut mapped = [parent; 3];
            let mut descendant = 0.0f32;
            for slot in &mut mapped[..count] {
                let (child, child_mark) = child_triangles
                    .next()
                    .ok_or(Error::Invalid("incomplete authored fan"))?;
                if child_mark.chart != mark.chart {
                    return Err(Error::Invalid("authored geometry changed triangle chart"));
                }
                *slot = child;
                descendant = descendant.max(child_mark.error);
            }
            let local = check_correspondence(parent, mark.chart, &mapped[..count], little_float)?;
            if inherited_error(local, descendant)? > mark.error {
                return Err(Error::Invalid("understated authored geometry error"));
            }
        }
        if child_triangles.next().is_some() {
            return Err(Error::Invalid("unreferenced authored child triangle"));
        }
        Ok(())
    }

    pub(super) fn validate_group_sizes(&self, limit: u64) -> Result<(), Error> {
        for (node, row) in self.nodes().iter().enumerate() {
            if row.children.is_empty() {
                continue;
            }
            let siblings = Siblings::new(self.nodes(), node as u32)?;
            let scratch = self.sibling_capture_bytes(node as u32)?;
            let mut group = sum_bytes([scratch, scratch])?;
            for part in siblings.parts() {
                group = sum_bytes([group, self.page_input(part)?.shape.witness_bytes()?])?;
            }
            if group > limit {
                return Err(Error::Limit("geometry sibling proof bytes"));
            }
        }
        Ok(())
    }
}

fn next_proof<'a>(
    proofs: &mut impl Iterator<Item = (u32, &'a WitnessData)>,
    expected: u32,
) -> Result<&'a WitnessData, Error> {
    let (part, data) = proofs
        .next()
        .ok_or(Error::Invalid("incomplete geometry witness set"))?;
    if part != expected {
        return Err(Error::Invalid("duplicate or foreign geometry witness part"));
    }
    Ok(data)
}
