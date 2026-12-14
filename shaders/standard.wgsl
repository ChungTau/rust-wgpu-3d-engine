// Built-in "standard" shader: Lambert diffuse lighting from one
// directional light plus ambient light.
//
//   colour = base_color x texture(uv0) x vertex colour x instance tint
//   lit    = colour.rgb x (ambient + light_color x max(dot(N, L), 0))
//
// Back faces of double-sided materials are lit with the flipped normal.
// Fragments with alpha below `alpha_cutoff` are discarded when the cutoff
// is greater than zero.
//
// ---------------------------------------------------------------------------
// Engine shader interface (shared by every material shader)
// ---------------------------------------------------------------------------
//
// Bind groups:
//   @group(0) @binding(0)  FrameGlobals uniform (engine owned, every pass)
//   @group(1) @binding(0)  material parameter block (uniform, <= 256 bytes;
//                          the bytes of `Material::params`)
//   @group(1) @binding(1+2i) texture_2d<f32> i (i = 0..3; a 1x1 white
//                          texture when the material slot is empty)
//   @group(1) @binding(2+2i) sampler i (filtering)
//   @group(2) @binding(i)  application storage buffer i
//                          (var<storage, read>), or an application-provided
//                          bind group. Unused by this shader.
//
// Vertex buffers:
//   slot 0: mesh vertices, @location(0..=10). Standard locations:
//           0 position (vec3), 1 normal (vec3), 2 uv0 (vec2),
//           3 colour0 (vec4, linear), 4 tangent (vec4).
//           Inputs the mesh does not provide read constant defaults:
//           normal (0, 0, 1), colour (1, 1, 1, 1), everything else 0.
//   slot 1: per-instance data, step mode Instance:
//           @location(11..=14) world-from-object matrix columns,
//           @location(15) tint (linear RGBA).
//
// Entry points: `vs_main` (vertex) and `fs_main` (fragment).
//
// Colour output: all maths is linear. `encode_output` applies the sRGB
// transfer function when the render target is not an sRGB format, so sRGB
// and non-sRGB targets display the same colours.

// ---- begin engine interface (keep identical in every built-in shader) ----

struct FrameGlobals {
    // Clip-from-world.
    view_proj: mat4x4<f32>,
    // View-from-world.
    view: mat4x4<f32>,
    // World-from-clip.
    inv_view_proj: mat4x4<f32>,
    // xyz = camera position in world space, w = 1.
    camera_position: vec4<f32>,
    // x = width, y = height (pixels), z = 1 / width, w = 1 / height.
    viewport: vec4<f32>,
    // rgb = ambient colour x intensity (linear).
    ambient: vec4<f32>,
    // xyz = unit vector from surfaces towards the directional light.
    light_direction: vec4<f32>,
    // rgb = directional light colour x intensity (linear).
    light_color: vec4<f32>,
    // x = time in seconds (wraps every hour), y = 1 when the shader must
    // encode sRGB itself (non-sRGB target), z = frame counter, w = 0.
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: FrameGlobals;

struct InstanceInput {
    @location(11) model_0: vec4<f32>,
    @location(12) model_1: vec4<f32>,
    @location(13) model_2: vec4<f32>,
    @location(14) model_3: vec4<f32>,
    @location(15) tint: vec4<f32>,
};

// The instance's world-from-object matrix.
fn instance_model(instance: InstanceInput) -> mat4x4<f32> {
    return mat4x4<f32>(instance.model_0, instance.model_1, instance.model_2, instance.model_3);
}

// Normal matrix (cofactor of the upper 3x3), correct for non-uniform scale
// and mirroring. Normalise the transformed normal afterwards.
fn normal_matrix(model: mat4x4<f32>) -> mat3x3<f32> {
    let a = model[0].xyz;
    let b = model[1].xyz;
    let c = model[2].xyz;
    let det_sign = select(1.0, -1.0, dot(a, cross(b, c)) < 0.0);
    return mat3x3<f32>(cross(b, c), cross(c, a), cross(a, b)) * det_sign;
}

// Normalises `n`, falling back to +Z for degenerate vectors.
fn safe_normalize(n: vec3<f32>) -> vec3<f32> {
    let len = length(n);
    return select(vec3<f32>(0.0, 0.0, 1.0), n / len, len > 1e-8);
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = x * 12.92;
    let high = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(high, low, x <= vec3<f32>(0.0031308));
}

// Converts a linear colour to what the render target expects: unchanged for
// sRGB targets (the hardware encodes), sRGB-encoded otherwise.
fn encode_output(color: vec4<f32>) -> vec4<f32> {
    if frame.params.y > 0.5 {
        return vec4<f32>(linear_to_srgb(color.rgb), color.a);
    }
    return color;
}

// ---- end engine interface ----

// ---- material ----

struct StandardParams {
    // Linear RGBA base colour.
    base_color: vec4<f32>,
    // Alpha-test threshold; 0 disables the test.
    alpha_cutoff: f32,
};

@group(1) @binding(0) var<uniform> material: StandardParams;
@group(1) @binding(1) var base_texture: texture_2d<f32>;
@group(1) @binding(2) var base_sampler: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
};

@vertex
fn vs_main(vertex: VertexInput, instance: InstanceInput) -> VertexOutput {
    let model = instance_model(instance);
    let world = model * vec4<f32>(vertex.position, 1.0);
    var out: VertexOutput;
    out.clip_position = frame.view_proj * world;
    out.world_normal = normal_matrix(model) * vertex.normal;
    out.uv = vertex.uv;
    out.color = vertex.color * instance.tint;
    return out;
}

@fragment
fn fs_main(in: VertexOutput, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let texel = textureSample(base_texture, base_sampler, in.uv);
    let base = material.base_color * texel * in.color;
    if material.alpha_cutoff > 0.0 && base.a < material.alpha_cutoff {
        discard;
    }
    var n = safe_normalize(in.world_normal);
    if !front_facing {
        n = -n;
    }
    let n_dot_l = max(dot(n, frame.light_direction.xyz), 0.0);
    let light = frame.ambient.rgb + frame.light_color.rgb * n_dot_l;
    return encode_output(vec4<f32>(base.rgb * light, base.a));
}
