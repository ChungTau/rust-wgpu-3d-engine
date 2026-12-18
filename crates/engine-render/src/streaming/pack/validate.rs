use std::mem::size_of;

use super::format::Header;
use super::{reserve, Entry, PackError, PackLimits};

pub(super) fn index(
    entries: &[Entry],
    dependencies: &[u32],
    header: &Header,
    limits: &PackLimits,
) -> Result<(), PackError> {
    if entries.windows(2).any(|pair| pair[0].key >= pair[1].key) {
        return Err(PackError::Invalid("key order or duplicate key"));
    }

    let mut total_decoded = 0u64;
    let mut dependency_cursor = 0u32;
    for (index, entry) in entries.iter().enumerate() {
        if entry.offset % 4 != 0
            || entry.offset < header.data_start()
            || entry
                .offset
                .checked_add(entry.stored)
                .is_none_or(|end| end > header.file_bytes)
        {
            return Err(PackError::Invalid("page range or alignment"));
        }
        if entry.stored == 0 || entry.decoded != entry.stored {
            return Err(PackError::Invalid("page length"));
        }
        if entry.stored > limits.max_page_bytes || usize::try_from(entry.stored).is_err() {
            return Err(PackError::Limit("page bytes"));
        }
        total_decoded = total_decoded
            .checked_add(entry.decoded)
            .filter(|&total| total <= limits.max_decoded_bytes)
            .ok_or(PackError::Limit("cumulative decoded bytes"))?;

        if entry.dep_first != dependency_cursor {
            return Err(PackError::Invalid("dependency span"));
        }
        dependency_cursor = dependency_cursor
            .checked_add(entry.dep_len)
            .filter(|&end| end <= header.dependencies)
            .ok_or(PackError::Invalid("dependency span"))?;
        let parent = entry.parent();
        if parent.is_some_and(|parent| parent >= header.entries || parent as usize == index) {
            return Err(PackError::Invalid("parent index"));
        }
        let deps = entry.dependencies(dependencies);
        if deps.windows(2).any(|pair| pair[0] >= pair[1])
            || deps
                .iter()
                .any(|&dep| dep >= header.entries || dep as usize == index || Some(dep) == parent)
        {
            return Err(PackError::Invalid("dependency indexes"));
        }
    }
    if dependency_cursor != header.dependencies {
        return Err(PackError::Invalid("unreferenced dependency indexes"));
    }

    non_overlapping(entries)?;
    acyclic(entries, dependencies, limits.max_dependency_depth)
}

fn non_overlapping(entries: &[Entry]) -> Result<(), PackError> {
    let mut by_offset = reserve(entries.len())?;
    by_offset.extend(0..entries.len() as u32);
    by_offset.sort_unstable_by_key(|&index| entries[index as usize].offset);
    for pair in by_offset.windows(2) {
        let first = &entries[pair[0] as usize];
        let second = &entries[pair[1] as usize];
        if first.offset + first.stored > second.offset {
            return Err(PackError::Invalid("overlapping pages"));
        }
    }
    Ok(())
}

struct Visit {
    entry: u32,
    next_edge: u32,
    depth: u32,
}

const ACTIVE: u32 = u32::MAX;

fn acyclic(entries: &[Entry], dependencies: &[u32], depth_limit: u32) -> Result<(), PackError> {
    let max_stack = entries.len().min(depth_limit as usize);
    let mut depth = reserve(entries.len())?;
    depth.resize(entries.len(), 0u32);
    let mut stack = reserve::<Visit>(max_stack)?;

    for start in 0..entries.len() as u32 {
        if depth[start as usize] != 0 {
            continue;
        }
        start_visit(&mut stack, &mut depth, start, max_stack)?;
        while let Some(visit) = stack.last_mut() {
            let entry = &entries[visit.entry as usize];
            let edge = if visit.next_edge < entry.dep_len {
                Some(dependencies[(entry.dep_first + visit.next_edge) as usize])
            } else if visit.next_edge == entry.dep_len {
                entry.parent()
            } else {
                None
            };
            match edge {
                Some(edge) => match depth[edge as usize] {
                    0 => start_visit(&mut stack, &mut depth, edge, max_stack)?,
                    ACTIVE => return Err(PackError::Invalid("dependency cycle")),
                    child_depth => {
                        let required = child_depth
                            .checked_add(1)
                            .filter(|&depth| depth <= depth_limit && depth < ACTIVE)
                            .ok_or(PackError::Limit("dependency depth"))?;
                        visit.depth = visit.depth.max(required);
                        visit.next_edge += 1;
                    }
                },
                None => {
                    depth[visit.entry as usize] = visit.depth;
                    stack.pop();
                }
            }
        }
    }
    Ok(())
}

fn start_visit(
    stack: &mut Vec<Visit>,
    depth: &mut [u32],
    entry: u32,
    max_stack: usize,
) -> Result<(), PackError> {
    if stack.len() == max_stack {
        return Err(PackError::Limit("dependency depth"));
    }
    depth[entry as usize] = ACTIVE;
    stack.push(Visit {
        entry,
        next_edge: 0,
        depth: 1,
    });
    Ok(())
}

pub(super) fn peak_bytes(entries: u64, depth_limit: u32) -> u64 {
    // The offset ordering and depth vectors both use one u32 per page.
    // Ordering scratch has been dropped before graph validation starts.
    entries * size_of::<u32>() as u64 + entries.min(depth_limit as u64) * size_of::<Visit>() as u64
}
