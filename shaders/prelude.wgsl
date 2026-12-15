// Shader prelude for custom materials.
//
// Prepend this file to a custom WGSL shader (it is exported by the renderer
// as `SHADER_PRELUDE`) to get the engine's frame globals, the per-instance
// vertex input and a few helpers. Everything below mirrors the built-in
// shaders exactly; see `standard.wgsl` for the full interface description.
//
// Bind groups:
//   @group(0) @binding(0)  FrameGlobals uniform (engine owned, every pass)
//   @group(1) @binding(0)  material parameter block (uniform, <= 256 bytes)
//   @group(1) @binding(1+2i) texture_2d<f32> i (i = 0..3, white if unset)
//   @group(1) @binding(2+2i) sampler i
//   @group(2) @binding(i)  application storage buffer i (read-only), or an
//                          application-provided bind group
//
// Vertex inputs:
//   @location(0..=10)  mesh attributes (standard: 0 position, 1 normal,
//                      2 uv0, 3 colour0, 4 tangent)
//   @location(11..=14) instance model matrix columns (vec4<f32> x 4)
//   @location(15)      instance tint (vec4<f32>, linear RGBA)
//
// Entry points: the vertex stage is `vs_main` and the fragment stage
// `fs_main` (or the only entry point of that stage).

// ---- begin engine interface (keep identical in every built-in shader) ----

// Most local lights a frame shades with.
const MAX_LOCAL_LIGHTS: u32 = 16u;

// A point or spot light (all in world space, colours linear).
struct LocalLight {
    // xyz = position, w = range (0 = unbounded).
    position_range: vec4<f32>,
    // rgb = colour x intensity, w = spot cone scale (0 for point lights).
    color_cone_scale: vec4<f32>,
    // xyz = spot direction, w = spot cone offset (1 for point lights).
    direction_cone_offset: vec4<f32>,
};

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
    // x = number of valid entries in `local_lights`.
    local_light_count: vec4<u32>,
    // The frame's point and spot lights, nearest to the camera first.
    local_lights: array<LocalLight, MAX_LOCAL_LIGHTS>,
    // Clip-from-world matrix of the directional light's shadow map.
    shadow_view_proj: mat4x4<f32>,
    // x = 1 when the directional light casts shadows, y = 1 / shadow map
    // size, z = normal offset (world units), w = depth bias.
    shadow_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: FrameGlobals;

// The directional light's shadow map (a 1x1 placeholder without shadows).
@group(3) @binding(0) var shadow_map: texture_depth_2d;
@group(3) @binding(1) var shadow_sampler: sampler_comparison;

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

// The light from one local light reaching a surface point.
struct LightSample {
    // Unit vector from the surface towards the light.
    direction: vec3<f32>,
    // Colour x intensity x distance falloff x cone factor (multiply by
    // N.L for Lambert shading).
    radiance: vec3<f32>,
};

// How much of the directional light reaches `world_position` (0 = fully
// shadowed, 1 = lit): a 3x3 percentage-closer filter of the shadow map,
// looked up from the point moved along `normal` (unit length, facing the
// viewer) by the normal bias. 1 without shadows and outside the map.
fn directional_shadow(world_position: vec3<f32>, normal: vec3<f32>) -> f32 {
    if frame.shadow_params.x == 0.0 {
        return 1.0;
    }
    let offset = world_position + normal * frame.shadow_params.z;
    let clip = frame.shadow_view_proj * vec4<f32>(offset, 1.0);
    let ndc = clip.xyz / clip.w;
    let uv = ndc.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z > 1.0 {
        return 1.0;
    }
    let depth = ndc.z - frame.shadow_params.w;
    let texel = frame.shadow_params.y;
    var lit = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let at = uv + vec2<f32>(f32(x), f32(y)) * texel;
            lit += textureSampleCompareLevel(shadow_map, shadow_sampler, at, depth);
        }
    }
    return lit / 9.0;
}

// Number of local lights to loop over.
fn local_light_count() -> u32 {
    return min(frame.local_light_count.x, MAX_LOCAL_LIGHTS);
}

// Local light `i` as seen from `world_position`: inverse-square falloff
// (clamped at 1 cm), the range window clamp(1 - (d / range)^4, 0, 1)^2 and
// the spot cone clamp(cos * scale + offset, 0, 1)^2.
fn local_light_sample(i: u32, world_position: vec3<f32>) -> LightSample {
    let light = frame.local_lights[i];
    let to_light = light.position_range.xyz - world_position;
    let distance = length(to_light);
    let direction = select(vec3<f32>(0.0, 0.0, 1.0), to_light / distance, distance > 1e-8);
    let range = light.position_range.w;
    var window = 1.0;
    if range > 0.0 {
        let x = distance / range;
        let w = clamp(1.0 - x * x * x * x, 0.0, 1.0);
        window = w * w;
    }
    let d = max(distance, 0.01);
    let cone = clamp(
        dot(light.direction_cone_offset.xyz, -direction) * light.color_cone_scale.w
            + light.direction_cone_offset.w,
        0.0,
        1.0,
    );
    var out: LightSample;
    out.direction = direction;
    out.radiance = light.color_cone_scale.rgb * (window / (d * d)) * (cone * cone);
    return out;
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
