@group(0) @binding(1) var occlusion: texture_2d<f32>;
@group(0) @binding(2) var depth_map: DEPTH_TEXTURE;

fn raw_coordinate(pixel: f32, full_extent: f32) -> f32 {
    let center = pixel + 0.5;
    // A one-pixel final footprint shifts its center half a pixel inward.
    // Interpolate over its actual 1.5-pixel interval to the preceding center.
    if (u32(full_extent) & 1u) != 0u && center > full_extent - 2.0 {
        return floor(full_extent * 0.5) - (full_extent - 0.5 - center) / 1.5;
    }
    return center * 0.5 - 0.5;
}

@fragment
fn fs_upsample(v: FullscreenVertex) -> @location(0) vec4<f32> {
    let p = vec2<i32>(v.position.xy);
    let depth = textureLoad(depth_map, p, 0);
    if depth >= 1.0 {
        return vec4<f32>(1.0, -1.0, 0.0, 0.0);
    }
    let center = -view_position(p, depth).z;
    if !(center >= 0.0 && center <= 65504.0) {
        return vec4<f32>(1.0, -1.0, 0.0, 0.0);
    }

    // Bilinear footprints in the half-sized grid. Clamping only the lookup
    // keeps the last, possibly partial, footprint available to the border.
    let coord = vec2<f32>(
        raw_coordinate(f32(p.x), ao.size.x),
        raw_coordinate(f32(p.y), ao.size.y),
    );
    let first = vec2<i32>(floor(coord));
    let f = fract(coord);
    let last = vec2<i32>(textureDimensions(occlusion)) - 1;
    let tolerance = min(0.03 * center + 0.001, max(0.005, 0.25 * ao.settings.x));
    var sum = 0.0;
    var total = 0.0;
    for (var y = 0; y < 2; y++) {
        for (var x = 0; x < 2; x++) {
            let q = clamp(first + vec2<i32>(x, y), vec2<i32>(0), last);
            let texel = textureLoad(occlusion, q, 0);
            let delta = abs(texel.y - center);
            if texel.y >= 0.0 && delta < tolerance {
                let wx = select(1.0 - f.x, f.x, x == 1);
                let wy = select(1.0 - f.y, f.y, y == 1);
                let weight = wx * wy * (1.0 - delta / tolerance);
                sum += weight * texel.x;
                total += weight;
            }
        }
    }
    // A disoccluded full-resolution surface may have no matching half
    // sample. Preserve its depth and leave its ambient contribution alone.
    let visibility = select(1.0, sum / max(total, 1e-6), total > 1e-6);
    return vec4<f32>(visibility, center, 0.0, 0.0);
}
