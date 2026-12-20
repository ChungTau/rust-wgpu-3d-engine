@group(1) @binding(4) var id_image: texture_2d<u32>;
@group(1) @binding(5) var depth_image: texture_depth_2d;
@group(1) @binding(6) var base_image: texture_2d<f32>;
@group(1) @binding(7) var base_filter: sampler;

struct TriangleVertex {
    clip: vec4f,
    screen: vec2f,
    world: vec3f,
    normal: vec3f,
    uv: vec2f,
    color: vec4f,
}

fn recover_vertex(slot: VisibilitySlot, vertex: u32) -> TriangleVertex {
    let page = slot.indices.x;
    let world = slot.model * vec4f(word_vec3(page, vertex), 1.0);
    let clip = frame.view_proj * world;
    let normalized = clip.xy / clip.w;
    let screen = (normalized * vec2f(0.5, -0.5) + vec2f(0.5)) * frame.viewport.xy;
    let uv = vec2f(word_float(page, vertex + 6u), word_float(page, vertex + 7u));
    let color = vec4f(word_vec3(page, vertex + 8u), word_float(page, vertex + 11u));
    return TriangleVertex(
        clip, screen, world.xyz,
        normal_matrix(slot.model) * word_vec3(page, vertex + 3u),
        uv, color * slot.tint,
    );
}

fn blend2(weights: vec3f, a: vec2f, b: vec2f, c: vec2f) -> vec2f {
    return weights.x * a + weights.y * b + weights.z * c;
}

fn blend3(weights: vec3f, a: vec3f, b: vec3f, c: vec3f) -> vec3f {
    return weights.x * a + weights.y * b + weights.z * c;
}

fn blend4(weights: vec3f, a: vec4f, b: vec4f, c: vec4f) -> vec4f {
    return weights.x * a + weights.y * b + weights.z * c;
}

fn resolved_shade(material: PbrParams, world: vec3f, normal: vec3f, vertex_color: vec4f, texel: vec4f) -> vec4f {
    let base = material.base_color * texel * vertex_color;
    let metallic = clamp(material.metallic, 0.0, 1.0);
    let roughness = clamp(material.roughness, 0.045, 1.0);
    let n = safe_normalize(normal);
    let v = safe_normalize(frame.camera_position.xyz - world);
    let n_dot_v = max(dot(n, v), 1e-4);
    let a = roughness * roughness;
    let f0 = mix(vec3f(0.04), base.rgb, metallic);
    let diffuse_color = base.rgb * (1.0 - metallic);
    var direct = vec3f(0.0);
    let n_dot_l = max(dot(n, frame.light_direction.xyz), 0.0);
    if n_dot_l > 0.0 {
        direct = direct_light_facing(
            n, v, frame.light_direction.xyz, frame.light_color.rgb, diffuse_color, f0, a,
            n_dot_v, n_dot_l,
        );
    }
    let ambient = frame.ambient.rgb * (diffuse_color + environment_brdf(f0, roughness, n_dot_v));
    return encode_output(vec4f(direct + ambient + material.emissive.rgb, base.a));
}

@vertex
fn resolve_vertex(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4f {
    return vec4f(
        f32((vertex & 1u) * 4u) - 1.0,
        f32((vertex >> 1u) * 4u) - 1.0,
        0.0, 1.0,
    );
}

@fragment
fn resolve_fragment(@builtin(position) pixel: vec4f) -> @location(0) vec4f {
    let coordinate = vec2i(pixel.xy);
    let id = textureLoad(id_image, coordinate, 0).xy;
    if id.x == 0u {
        discard;
    }
    let fault = vec4f(1.0, 0.0, 1.0, 1.0);
    let slot_id = id.x - 1u;
    if slot_id >= arrayLength(&slots) {
        return fault;
    }
    let slot = slots[slot_id];
    if id.y >= slot.indices.z / 3u || slot.indices.y > slot.span.y
        || slot.indices.z > slot.span.y - slot.indices.y {
        return fault;
    }
    let first = slot.indices.y + 3u * id.y;
    let ia = vertex_word(slot, first);
    let ib = vertex_word(slot, first + 1u);
    let ic = vertex_word(slot, first + 2u);
    if ia == INVALID_WORD || ib == INVALID_WORD || ic == INVALID_WORD {
        return fault;
    }
    let a = recover_vertex(slot, ia);
    let b = recover_vertex(slot, ib);
    let c = recover_vertex(slot, ic);
    let edge_b = b.screen - a.screen;
    let edge_c = c.screen - a.screen;
    let p = pixel.xy - a.screen;
    let det = edge_b.x * edge_c.y - edge_b.y * edge_c.x;
    if !valid_float(det) || abs(det) < 1e-6 {
        return fault;
    }
    let bx = edge_c.y / det;
    let by = -edge_c.x / det;
    let cx = -edge_b.y / det;
    let cy = edge_b.x / det;
    let lambda_b = bx * p.x + by * p.y;
    let lambda_c = cx * p.x + cy * p.y;
    let lambda = vec3f(1.0 - lambda_b - lambda_c, lambda_b, lambda_c);
    let winv = 1.0 / vec3f(a.clip.w, b.clip.w, c.clip.w);
    let perspective = lambda * winv;
    let q = dot(lambda, winv);
    if !valid_float(q) || q <= 1e-12 {
        return fault;
    }
    let depth = textureLoad(depth_image, coordinate, 0);
    let expected_depth = dot(perspective, vec3f(a.clip.z, b.clip.z, c.clip.z));
    if !(depth >= 0.0 && depth <= 1.0) || !(abs(depth - expected_depth) <= 0.0002) {
        return fault;
    }
    let weighted = perspective / q;
    let world = blend3(weighted, a.world, b.world, c.world);
    let normal = blend3(weighted, a.normal, b.normal, c.normal);
    let color = blend4(weighted, a.color, b.color, c.color);
    let uv = blend2(weighted, a.uv, b.uv, c.uv);
    let dx = vec3f(-bx - cx, bx, cx) * winv;
    let dy = vec3f(-by - cy, by, cy) * winv;
    let duv_x = (blend2(dx, a.uv, b.uv, c.uv) - uv * (dx.x + dx.y + dx.z)) / q;
    let duv_y = (blend2(dy, a.uv, b.uv, c.uv) - uv * (dy.x + dy.y + dy.z)) / q;
    let texel = textureSampleGrad(base_image, base_filter, uv, duv_x, duv_y);
    return resolved_shade(slot.material, world, normal, color, texel);
}
