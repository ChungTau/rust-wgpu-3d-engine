//! Private visibility programs assembled from checked forward PBR sections.

use std::fmt::Write;

use crate::shader::PBR_WGSL;

const FRAME_END: &str = "// The directional light's shadow map";
const CORE: &str = include_str!("slot.wgsl");
const IDENTIFY: &str = include_str!("identify.wgsl");
const RESOLVE: &str = include_str!("resolve.wgsl");

fn between(start: &str, end: &str) -> Option<&'static str> {
    let (prefix, suffix) = PBR_WGSL.split_once(start)?;
    if prefix.contains(end) || suffix.contains(start) {
        return None;
    }
    let range_end = prefix.len() + start.len() + suffix.find(end)?;
    PBR_WGSL.get(prefix.len()..range_end)
}

fn assemble(body: &str, pages: u32, visibility: bool) -> Option<String> {
    if !(1..=3).contains(&pages) {
        return None;
    }
    let mut source = String::new();
    for section in [
        between("// ---- begin engine interface", FRAME_END)?,
        between("fn normal_matrix(", "struct LightSample")?,
        between("fn linear_to_srgb(", "// ---- end engine interface")?,
        between("const PI:", "@group(1) @binding(0)")?,
        between("fn distribution_ggx(", "fn shading_normal(")?,
        CORE,
    ] {
        source.push_str(section);
        source.push('\n');
    }
    for index in 0..pages {
        writeln!(
            source,
            "@group(1) @binding({}) var<storage, read> page_{index}: array<u32>;",
            index + 1
        )
        .ok()?;
    }
    source.push_str("fn page_len(page: u32) -> u32 { switch page {\n");
    for index in 0..pages {
        writeln!(
            source,
            "case {index}u: {{ return arrayLength(&page_{index}); }}"
        )
        .ok()?;
    }
    source.push_str("default: { return 0u; } } }\n");
    source.push_str("fn page_word(page: u32, at: u32) -> u32 { switch page {\n");
    for index in 0..pages {
        writeln!(source, "case {index}u: {{ return page_{index}[at]; }}").ok()?;
    }
    source.push_str("default: { return 0u; } } }\n");
    // During ID recording, each bind group exposes only the run's physical page.
    source.push_str(if visibility {
        "fn bound_page(index: u32) -> u32 { return 0u; }\n"
    } else {
        "fn bound_page(index: u32) -> u32 { return index; }\n"
    });
    source.push_str(body);
    Some(source)
}

pub(super) fn identify() -> Option<String> {
    assemble(IDENTIFY, 1, true)
}

pub(super) fn resolve(pages: u32) -> Option<String> {
    assemble(RESOLVE, pages, false)
}
