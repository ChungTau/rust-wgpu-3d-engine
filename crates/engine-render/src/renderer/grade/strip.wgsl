@group(0) @binding(4) var color_lut: texture_2d<f32>;

fn grade_slice(rg: vec2<f32>, slice: f32, edge: f32) -> vec3<f32> {
    let center = rg + vec2<f32>(slice * edge + 0.5, 0.5);
    let coord = center / vec2<f32>(edge * edge, edge);
    return textureSampleLevel(color_lut, bloom_sampler, coord, 0.0).rgb;
}

fn color_grade(linear_rgb: vec3<f32>) -> vec3<f32> {
    let edge = f32(textureDimensions(color_lut).y);
    let scaled = clamp(linear_rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * (edge - 1.0);
    let lower = floor(scaled.b);
    let upper = min(lower + 1.0, edge - 1.0);
    return mix(grade_slice(scaled.rg, lower, edge), grade_slice(scaled.rg, upper, edge), scaled.b - lower);
}
