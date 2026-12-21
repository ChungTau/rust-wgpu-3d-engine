@group(0) @binding(0) var<uniform> light_view_proj: mat4x4<f32>;

struct MaskVertex {
    @location(0) position: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(11) model_0: vec4<f32>,
    @location(12) model_1: vec4<f32>,
    @location(13) model_2: vec4<f32>,
    @location(14) model_3: vec4<f32>,
    @location(15) tint: vec4<f32>,
};

struct MaskVaryings {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) alpha: f32,
};

@vertex
fn vs_main(input: MaskVertex) -> MaskVaryings {
    let model = mat4x4<f32>(input.model_0, input.model_1, input.model_2, input.model_3);
    return MaskVaryings(
        light_view_proj * (model * vec4<f32>(input.position, 1.0)),
        input.uv,
        input.color.a * input.tint.a,
    );
}

// The shadow pass binds the same uniform as the forward shader. Only the
// base color and cutoff fields of each material block are used here.
struct StandardMask {
    base_color: vec4<f32>,
    alpha_cutoff: f32,
};

struct PbrMask {
    base_color: vec4<f32>,
    emissive: vec4<f32>,
    metallic: f32,
    roughness: f32,
    normal_scale: f32,
    occlusion_strength: f32,
    alpha_cutoff: f32,
};

@group(1) @binding(0) var<uniform> standard: StandardMask;
@group(1) @binding(0) var<uniform> pbr: PbrMask;
@group(1) @binding(1) var base_texture: texture_2d<f32>;
@group(1) @binding(2) var base_sampler: sampler;

fn discard_below_cutoff(base_alpha: f32, texel_alpha: f32, tint_alpha: f32, cutoff: f32) {
    if cutoff > 0.0 && base_alpha * texel_alpha * tint_alpha < cutoff {
        discard;
    }
}

@fragment
fn fs_standard(input: MaskVaryings) {
    let alpha = textureSample(base_texture, base_sampler, input.uv).a;
    discard_below_cutoff(standard.base_color.a, alpha, input.alpha, standard.alpha_cutoff);
}

@fragment
fn fs_pbr(input: MaskVaryings) {
    let alpha = textureSample(base_texture, base_sampler, input.uv).a;
    discard_below_cutoff(pbr.base_color.a, alpha, input.alpha, pbr.alpha_cutoff);
}

@fragment
fn fs_preview_load(input: MaskVaryings) {
    let size = vec2<i32>(textureDimensions(base_texture, 0));
    let at = min(
        vec2<i32>(clamp(input.uv, vec2<f32>(0.0), vec2<f32>(1.0)) * vec2<f32>(size)),
        size - vec2<i32>(1),
    );
    let alpha = textureLoad(base_texture, at, 0).a;
    discard_below_cutoff(standard.base_color.a, alpha, input.alpha, standard.alpha_cutoff);
}

// Scalar and height preview decoders set the sampled alpha to one.
@fragment
fn fs_preview_alpha_one(input: MaskVaryings) {
    discard_below_cutoff(standard.base_color.a, 1.0, input.alpha, standard.alpha_cutoff);
}
