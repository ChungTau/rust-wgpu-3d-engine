// A single triangle, turned by an angle and tinted by a colour that the painter writes each frame.

struct Params {
    tint: vec4<f32>,
    // x: angle in radians, y: width / height of the target.
    motion: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> params: Params;

struct Varyings {
    @builtin(position) position: vec4<f32>,
    @location(0) colour: vec3<f32>,
}

@vertex
fn vertex_main(@builtin(vertex_index) index: u32) -> Varyings {
    var corners = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 0.6),
        vec2<f32>(-0.52, -0.3),
        vec2<f32>(0.52, -0.3),
    );
    var colours = array<vec3<f32>, 3>(
        vec3<f32>(0.95, 0.35, 0.25),
        vec3<f32>(0.25, 0.85, 0.45),
        vec3<f32>(0.30, 0.45, 0.95),
    );
    let corner = corners[index];
    let c = cos(params.motion.x);
    let s = sin(params.motion.x);
    let turned = vec2<f32>(corner.x * c - corner.y * s, corner.x * s + corner.y * c);
    // Keep the triangle's proportions whatever the aspect ratio.
    let aspect = max(params.motion.y, 0.0001);
    let fitted = vec2<f32>(turned.x / max(aspect, 1.0), turned.y * min(aspect, 1.0));
    var out: Varyings;
    out.position = vec4<f32>(fitted, 0.0, 1.0);
    out.colour = colours[index];
    return out;
}

@fragment
fn fragment_main(input: Varyings) -> @location(0) vec4<f32> {
    return vec4<f32>(input.colour, 1.0) * params.tint;
}
