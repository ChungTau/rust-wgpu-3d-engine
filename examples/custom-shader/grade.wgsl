// Post-processing pass of the custom-shader example: colour grading and a
// vignette, drawn with `FullscreenPass` (which prepends `vs_fullscreen`
// and `FullscreenVertex`). The example prepends
// `const ENCODE_SRGB: bool = ...;`, true when the output format is not
// sRGB (the scene colour is linear `Rgba16Float`).

@group(0) @binding(0) var scene_color: texture_2d<f32>;
@group(0) @binding(1) var scene_sampler: sampler;

fn to_srgb(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = x * 12.92;
    let high = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(high, low, x <= vec3<f32>(0.0031308));
}

@fragment
fn fs_main(v: FullscreenVertex) -> @location(0) vec4<f32> {
    var c = textureSample(scene_color, scene_sampler, v.uv).rgb;

    // Grade: more saturation, cool shadows, warm highlights.
    let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    c = max(mix(vec3<f32>(luma), c, 1.3), vec3<f32>(0.0));
    let warm = smoothstep(0.05, 0.6, luma);
    c = c * mix(vec3<f32>(0.85, 0.95, 1.15), vec3<f32>(1.12, 1.0, 0.86), warm);

    // Vignette.
    let d = distance(v.uv, vec2<f32>(0.5));
    c = c * mix(0.25, 1.0, smoothstep(0.85, 0.3, d));

    if ENCODE_SRGB {
        c = to_srgb(c);
    }
    return vec4<f32>(c, 1.0);
}
