struct IdentifyOut {
    @invariant @builtin(position) position: vec4f,
    @location(0) @interpolate(flat) id: vec2u,
}

@vertex
fn identify_vertex(@builtin(vertex_index) corner: u32, @location(0) slot_id: u32) -> IdentifyOut {
    var result: IdentifyOut;
    result.position = vec4f(0.0, 0.0, 2.0, 1.0);
    result.id = vec2u(0u);
    if slot_id >= arrayLength(&slots) {
        return result;
    }
    let slot = slots[slot_id];
    let vertex = vertex_word(slot, corner);
    if vertex == INVALID_WORD {
        return result;
    }
    let position = word_vec3(0u, vertex);
    let world = slot.model * vec4f(position, 1.0);
    result.position = frame.view_proj * world;
    result.id = vec2u(slot_id + 1u, (corner - slot.indices.y) / 3u);
    return result;
}

@fragment
fn identify_fragment(in: IdentifyOut) -> @location(0) vec2u {
    return in.id;
}
