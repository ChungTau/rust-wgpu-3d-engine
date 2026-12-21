// The engine interface is prepended from the built-in Unlit shader.
// The array stride is 32 bytes, matching Rust's StandardParams.
struct StandardParams {
    base_color: vec4<f32>,
    alpha_cutoff: f32,
};

@group(1) @binding(0) var<storage, read> materials: array<StandardParams>;
@group(1) @binding(1) var base_texture: texture_2d<f32>;
@group(1) @binding(2) var base_sampler: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
};

struct VertexOutput {
    @invariant @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) @interpolate(flat) material_index: u32,
};

@vertex
fn vs_main(vertex: VertexInput, instance: InstanceInput, @builtin(instance_index) index: u32) -> VertexOutput {
    let model = instance_model(instance);
    var out: VertexOutput;
    out.clip_position = frame.view_proj * (model * vec4<f32>(vertex.position, 1.0));
    out.uv = vertex.uv;
    out.color = vertex.color * instance.tint;
    out.material_index = index;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let material = materials[in.material_index];
    let texel = textureSample(base_texture, base_sampler, in.uv);
    let color = material.base_color * texel * in.color;
    if material.alpha_cutoff > 0.0 && color.a < material.alpha_cutoff {
        discard;
    }
    return encode_output(color);
}
