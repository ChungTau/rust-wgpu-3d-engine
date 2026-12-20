struct Params {
    vp: mat4x4f,
    view: mat4x4f,
    projection: mat4x4f,
    // Slot count, resident count, distinct request count, feedback word count.
    counts: vec4u,
    // Word offsets of rows, projections, first bit reference and end.
    offsets: vec4u,
    // Width, height, perspective flag, unused.
    extent: vec4u,
    // Near plane, LOD bias, unused, unused.
    quality: vec4f,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read_write> args: array<u32>;
@group(0) @binding(3) var<storage, read_write> feedback: array<atomic<u32>>;

fn float3(offset: u32) -> vec3f {
    return bitcast<vec3f>(vec3u(input[offset], input[offset + 1u], input[offset + 2u]));
}

fn float4(offset: u32) -> vec4f {
    return bitcast<vec4f>(vec4u(input[offset], input[offset + 1u], input[offset + 2u], input[offset + 3u]));
}

fn model_at(offset: u32) -> mat4x4f {
    return mat4x4f(float4(offset), float4(offset + 4u), float4(offset + 8u), float4(offset + 12u));
}

fn abs_matrix(m: mat4x4f) -> mat4x4f {
    return mat4x4f(abs(m[0]), abs(m[1]), abs(m[2]), abs(m[3]));
}

fn finite4(x: vec4f) -> bool {
    return all(abs(x) <= vec4f(3.402823e38));
}

fn finite3(x: vec3f) -> bool {
    return all(abs(x) <= vec3f(3.402823e38));
}

fn ordinary_affine(m: mat4x4f) -> bool {
    return all(vec4f(m[0].w, m[1].w, m[2].w, m[3].w) == vec4f(0.0, 0.0, 0.0, 1.0));
}

fn box_corner(low: vec3f, high: vec3f, corner: u32) -> vec4f {
    return vec4f(select(low, high, vec3u(corner & 1u, corner & 2u, corner & 4u) != vec3u(0u)), 1.0);
}

fn visible(low: vec3f, high: vec3f, model: mat4x4f, enabled: bool) -> bool {
    if !enabled || !ordinary_affine(model) || !finite3(low) || !finite3(high) || any(low > high) {
        return true;
    }
    let magnitude = abs_matrix(params.vp) * (abs_matrix(model) * vec4f(max(abs(low), abs(high)), 1.0));
    if !finite4(magnitude) {
        return true;
    }
    // The bound grows with the operands before cancellation, in clip space.
    let epsilon = max(vec4f(1.0), magnitude) * 0.00000762939453125;
    var outside = 63u;
    for (var i = 0u; i < 8u; i++) {
        let p = params.vp * (model * box_corner(low, high, i));
        if !finite4(p) || abs(p.w) <= epsilon.w || abs(p.z) <= epsilon.z {
            return true;
        }
        var planes = 0u;
        planes |= select(0u, 1u, p.x + p.w < -(epsilon.x + epsilon.w));
        planes |= select(0u, 2u, p.w - p.x < -(epsilon.x + epsilon.w));
        planes |= select(0u, 4u, p.y + p.w < -(epsilon.y + epsilon.w));
        planes |= select(0u, 8u, p.w - p.y < -(epsilon.y + epsilon.w));
        planes |= select(0u, 16u, p.z < -epsilon.z);
        planes |= select(0u, 32u, p.w - p.z < -(epsilon.z + epsilon.w));
        outside &= planes;
        if outside == 0u {
            return true;
        }
    }
    return outside == 0u;
}

fn geometry_wanted(low: vec3f, high: vec3f, model: mat4x4f, record: u32) -> bool {
    if !ordinary_affine(model) || !ordinary_affine(params.view) {
        return true;
    }
    let source_error = bitcast<f32>(input[record]);
    let geometric_error = select(length(high - low), source_error, source_error > 0.0);
    if !(geometric_error > 0.0) {
        return true;
    }
    let view_model = params.view * model;
    let column0 = abs(view_model[0].xyz);
    let column1 = abs(view_model[1].xyz);
    let column2 = abs(view_model[2].xyz);
    let norm1 = max(dot(column0, vec3f(1.0)), max(dot(column1, vec3f(1.0)), dot(column2, vec3f(1.0))));
    let rows = column0 + column1 + column2;
    let norm_inf = max(rows.x, max(rows.y, rows.z));
    let viewport = vec2f(params.extent.xy) * vec2f(abs(params.projection[0].x), abs(params.projection[1].y));
    var pixels = geometric_error * sqrt(norm1) * sqrt(norm_inf) * max(viewport.x, viewport.y) * params.quality.y * 0.5;
    if params.extent.z != 0u {
        var nearest = 3.402823e38;
        var lateral = vec2f(0.0);
        for (var i = 0u; i < 8u; i++) {
            let p = view_model * box_corner(low, high, i);
            if !finite4(p) {
                return true;
            }
            nearest = min(nearest, -p.z);
            lateral = max(lateral, abs(p.xy));
        }
        if !(nearest > max(params.quality.x, 0.0)) {
            return true;
        }
        pixels = pixels / nearest * length(vec3f(1.0, lateral / nearest));
    }
    let threshold = select(2.0, 1.0, input[record + 1u] != 0u);
    return !(pixels < threshold * 0.999);
}

fn mip_wanted(low: vec3f, high: vec3f, model: mat4x4f, record: u32) -> bool {
    if !ordinary_affine(model) {
        return true;
    }
    var lo = vec2f(3.402823e38);
    var hi = -lo;
    for (var i = 0u; i < 8u; i++) {
        let p = params.vp * (model * box_corner(low, high, i));
        if !finite4(p) || !(p.w > 0.000001) || p.z <= 0.0 {
            return true;
        }
        let ndc = p.xy / p.w;
        lo = min(lo, ndc);
        hi = max(hi, ndc);
    }
    let uv = abs(bitcast<vec2f>(vec2u(input[record + 2u], input[record + 3u])));
    let texels = vec2f(vec2u(input[record], input[record + 1u])) * uv;
    let pixels = max(vec2f(1.0), (hi - lo) * vec2f(params.extent.xy) * 0.5);
    // UV axis spans need not align with screen axes. Use the larger span.
    let ratios = texels / max(pixels.x, pixels.y);
    let source_base = min(input[record + 4u], 32u);
    return !(min(ratios.x, ratios.y) >= exp2(f32(source_base)) * 1.001);
}

fn mark_overflow(enabled: bool) {
    if enabled {
        atomicStore(&feedback[0], 1u);
    }
}

@compute @workgroup_size(64)
fn cull(@builtin(global_invocation_id) invocation: vec3u) {
    let slot = invocation.x;
    if slot >= params.counts.x || slot >= arrayLength(&args) / 5u {
        return;
    }
    let output = slot * 5u;
    args[output] = 0u;
    args[output + 1u] = 0u;
    args[output + 2u] = 0u;
    args[output + 3u] = 0u;
    args[output + 4u] = 0u;
    let reporting = params.counts.z != 0u
        && params.counts.w >= 4u && params.counts.w <= arrayLength(&feedback);
    if params.offsets.x > params.offsets.y || params.offsets.y > params.offsets.z
        || params.offsets.z > params.offsets.w || params.offsets.w > arrayLength(&input)
        || slot >= (params.offsets.y - params.offsets.x) / 12u {
        mark_overflow(reporting);
        return;
    }
    let row = params.offsets.x + slot * 12u;
    let placement = input[row + 3u];
    if placement >= params.offsets.x / 16u {
        mark_overflow(reporting);
        return;
    }
    let model = model_at(placement * 16u);
    let low = float3(row);
    let high = float3(row + 4u);
    let flags = input[row + 7u];
    let retained = visible(low, high, model, (flags & 1u) != 0u);

    if slot < params.counts.y {
        // Rejecting a resident leaves the same checked first/count fields,
        // with instance_count zero. Non-draw rows remain five zero words.
        args[output] = input[row + 9u];
        args[output + 1u] = select(0u, 1u, retained);
        args[output + 2u] = input[row + 8u];
        if reporting {
            atomicAdd(&feedback[1], 1u);
            if retained {
                atomicAdd(&feedback[2], 1u);
            }
        }
        return;
    }
    if !reporting || !retained {
        return;
    }
    let projection = slot - params.counts.y;
    let first = input[row + 10u];
    let count = input[row + 11u];
    let refs = params.offsets.w - params.offsets.z;
    if projection >= (params.offsets.z - params.offsets.y) / 8u
        || first > refs || count > refs - first || count > params.counts.z {
        mark_overflow(reporting);
        return;
    }
    let record = params.offsets.y + projection * 8u;
    var wanted = false;
    switch flags & 6u {
        case 2u: { wanted = geometry_wanted(low, high, model, record); }
        case 4u: { wanted = mip_wanted(low, high, model, record); }
        default: { mark_overflow(reporting); }
    }
    if !wanted {
        return;
    }
    for (var offset = 0u; offset < count; offset++) {
        let bit = input[params.offsets.z + first + offset];
        let word = 4u + bit / 32u;
        if bit >= params.counts.z || word >= params.counts.w {
            mark_overflow(reporting);
        } else {
            atomicOr(&feedback[word], 1u << (bit % 32u));
        }
    }
}
