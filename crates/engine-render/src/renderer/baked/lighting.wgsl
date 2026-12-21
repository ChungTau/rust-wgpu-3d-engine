const BAKED_CELLS: u32 = 64u;
const BAKED_PROBES: u32 = 32u;

struct BakedProbe {
    minimum: vec4<f32>, // xyz lower corner, w fade distance
    maximum: vec4<f32>, // xyz upper corner, w native top mip
    center: vec4<f32>,  // xyz capture center, w native roughness mip range
    rank: vec4<i32>,    // x priority, ties retain ascending stable ID order
};

struct BakedLighting {
    grid_origin: vec4<f32>,
    grid_spacing: vec4<f32>,
    grid_dimensions: vec4<u32>, // xyz dimensions, w probe count
    cells_and_layers: vec4<u32>, // xy cell presence bitsets, zw time layers
    time: vec4<f32>, // x interpolation factor
    cells: array<vec4<f32>, 576>,
    probes: array<BakedProbe, BAKED_PROBES>,
};

@group(2) @binding(0) var<uniform> baked_lighting: BakedLighting;
@group(2) @binding(1) var baked_atlas: texture_2d_array<f32>;
@group(2) @binding(2) var baked_cubes: texture_cube_array<f32>;
@group(2) @binding(3) var baked_sampler: sampler;

fn baked_diffuse(uv1: vec2<f32>, point: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    if BAKED_USE_ATLAS {
        let layers = baked_lighting.cells_and_layers.zw;
        let c0 = textureSampleLevel(baked_atlas, baked_sampler, uv1, i32(layers.x), 0.0).rgb;
        let time = baked_lighting.time.x;
        if layers.x == layers.y || time == 0.0 {
            return c0;
        }
        let c1 = textureSampleLevel(baked_atlas, baked_sampler, uv1, i32(layers.y), 0.0).rgb;
        return mix(c0, c1, time);
    }
    let global = environment_irradiance(n);
    let coord = (point - baked_lighting.grid_origin.xyz) / baked_lighting.grid_spacing.xyz;
    let dims = vec3<i32>(baked_lighting.grid_dimensions.xyz);
    // Edges interpolate to global IBL. Bounds are checked before conversion.
    if any(dims == vec3<i32>(0)) || any(coord <= vec3<f32>(-1.0))
        || any(coord >= vec3<f32>(dims)) {
        return global;
    }
    let base = floor(coord);
    let frac = coord - base;
    let basis = array<f32, 9>(
        0.282095, 0.488603 * n.y, 0.488603 * n.z, 0.488603 * n.x,
        1.092548 * n.x * n.y, 1.092548 * n.y * n.z, 0.315392 * (3.0 * n.z * n.z - 1.0),
        1.092548 * n.x * n.z, 0.546274 * (n.x * n.x - n.y * n.y),
    );
    var coverage = 0.0;
    var irradiance = vec3<f32>(0.0);
    for (var corner = 0u; corner < 8u; corner++) {
        let offset = vec3<u32>(corner & 1u, (corner >> 1u) & 1u, corner >> 2u);
        let cell = vec3<i32>(base) + vec3<i32>(offset);
        if any(cell < vec3<i32>(0)) || any(cell >= dims) {
            continue;
        }
        let index = u32((cell.z * dims.y + cell.y) * dims.x + cell.x);
        if (baked_lighting.cells_and_layers[index >> 5u] & (1u << (index & 31u))) == 0u {
            continue;
        }
        let w = vec3<f32>(1.0) - abs(vec3<f32>(offset) - frac);
        let weight = w.x * w.y * w.z;
        var value = vec3<f32>(0.0);
        for (var coefficient = 0u; coefficient < 9u; coefficient++) {
            value += baked_lighting.cells[index * 9u + coefficient].rgb * basis[coefficient];
        }
        irradiance += value * weight;
        coverage += weight;
    }
    return max(irradiance, vec3<f32>(0.0)) + global * clamp(1.0 - coverage, 0.0, 1.0);
}

struct BakedProbeCandidate {
    index: u32,
    weight: f32,
    direction: vec3<f32>,
};

fn baked_probe_at(index: u32, point: vec3<f32>, ray: vec3<f32>) -> BakedProbeCandidate {
    let probe = baked_lighting.probes[index];
    let room = min(point - probe.minimum.xyz, probe.maximum.xyz - point);
    let edge = min(room.x, min(room.y, room.z));
    if edge < 0.0 {
        return BakedProbeCandidate(index, 0.0, ray);
    }
    let fade = probe.minimum.w;
    var weight = 1.0;
    if fade > 0.0 {
        weight = clamp(edge / fade, 0.0, 1.0);
    }
    if weight <= 0.0 {
        return BakedProbeCandidate(index, 0.0, ray);
    }
    let wall = select(probe.minimum.xyz, probe.maximum.xyz, ray > vec3<f32>(0.0));
    var distance = 1e37;
    for (var axis = 0u; axis < 3u; axis++) {
        if ray[axis] != 0.0 {
            distance = min(distance, (wall[axis] - point[axis]) / ray[axis]);
        }
    }
    let delta = (point - probe.center.xyz) + ray * distance;
    let scale = max(abs(delta.x), max(abs(delta.y), abs(delta.z)));
    if scale <= 0.0 {
        return BakedProbeCandidate(index, 0.0, ray);
    }
    return BakedProbeCandidate(index, weight, normalize(delta / scale));
}

fn baked_preferred(candidate: BakedProbeCandidate, current: BakedProbeCandidate) -> bool {
    if current.weight == 0.0 {
        return true;
    }
    let rank = baked_lighting.probes[candidate.index].rank.x;
    let other = baked_lighting.probes[current.index].rank.x;
    return rank > other || (rank == other && candidate.weight > current.weight);
}

fn baked_sample_probe(candidate: BakedProbeCandidate, roughness: f32) -> vec3<f32> {
    let probe = baked_lighting.probes[candidate.index];
    let level = probe.maximum.w + probe.center.w * roughness;
    let layers = 3u * candidate.index + baked_lighting.cells_and_layers.zw;
    let first = textureSampleLevel(baked_cubes, baked_sampler, candidate.direction, i32(layers.x), level).rgb;
    let time = baked_lighting.time.x;
    if layers.x == layers.y || time == 0.0 {
        return first;
    }
    let second = textureSampleLevel(baked_cubes, baked_sampler, candidate.direction, i32(layers.y), level).rgb;
    return mix(first, second, time);
}

fn baked_radiance(point: vec3<f32>, direction: vec3<f32>, roughness: f32) -> vec3<f32> {
    var first = BakedProbeCandidate(0u, 0.0, direction);
    var second = first;
    for (var index = 0u; index < baked_lighting.grid_dimensions.w; index++) {
        let candidate = baked_probe_at(index, point, direction);
        if candidate.weight <= 0.0 {
            continue;
        }
        if baked_preferred(candidate, first) {
            second = first;
            first = candidate;
        } else if baked_preferred(candidate, second) {
            second = candidate;
        }
    }
    let total = first.weight + second.weight;
    var local = vec3<f32>(0.0);
    if first.weight > 0.0 {
        local += baked_sample_probe(first, roughness) * first.weight;
    }
    if second.weight > 0.0 {
        local += baked_sample_probe(second, roughness) * second.weight;
    }
    return local / max(total, 1.0) + environment_radiance(direction, roughness) * max(0.0, 1.0 - total);
}
