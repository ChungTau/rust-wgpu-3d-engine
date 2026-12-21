struct Span {
    first: vec4<u32>,
    last: vec4<u32>,
}

struct Bounds {
    shape: vec4<u32>, // tiles x/y, texels per cell, selected lights
    lights: array<Span, 256>,
}

@group(0) @binding(0) var<uniform> bounds: Bounds;
@group(0) @binding(1) var masks: texture_storage_2d<rgba32uint, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) at: vec3<u32>) {
    if any(at.xy >= textureDimensions(masks)) {
        return;
    }
    let cell = vec3<u32>(at.x / bounds.shape.z, at.y % bounds.shape.y, at.y / bounds.shape.y);
    let first_light = 128u * (at.x % bounds.shape.z);
    let end = min(first_light + 128u, bounds.shape.w);
    var bits = vec4<u32>(0u);
    for (var i = first_light; i < end; i += 1u) {
        let span = bounds.lights[i];
        if all(span.first.xyz <= cell) && all(cell <= span.last.xyz) {
            let bit = i - first_light;
            bits[bit / 32u] |= 1u << (bit % 32u);
        }
    }
    textureStore(masks, at.xy, bits);
}
