// 176 bytes per exact ordered placement × page × meshlet slot.
struct VisibilitySlot {
    model: mat4x4f,
    tint: vec4f,
    material: PbrParams,
    // Distinct page index, first index, index count, offset of index slab in words.
    indices: vec4u,
    // Page vertex/index counts, meshlet first vertex/vertex count.
    span: vec4u,
}

@group(1) @binding(0) var<storage, read> slots: array<VisibilitySlot>;

const INVALID_WORD: u32 = 0xffffffffu;

fn vertex_word(slot: VisibilitySlot, corner: u32) -> u32 {
    let page = bound_page(slot.indices.x);
    let size = page_len(page);
    let first = slot.indices.y;
    let count = slot.indices.z;
    let slab = slot.indices.w;
    if first > slot.span.y || count > slot.span.y - first || corner < first
        || corner - first >= count || slab > size || slot.span.y > size - slab {
        return INVALID_WORD;
    }
    let vertex = page_word(page, slab + corner);
    if vertex >= slot.span.x || vertex < slot.span.z || vertex - slot.span.z >= slot.span.w
        || vertex >= slab / 12u {
        return INVALID_WORD;
    }
    return vertex * 12u;
}

fn word_float(page: u32, at: u32) -> f32 {
    return bitcast<f32>(page_word(page, at));
}

fn word_vec3(page: u32, at: u32) -> vec3f {
    return vec3f(word_float(page, at), word_float(page, at + 1u), word_float(page, at + 2u));
}

fn valid_float(value: f32) -> bool {
    return abs(value) <= 3.402823e38;
}
