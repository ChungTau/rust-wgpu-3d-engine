/// WGSL sources shipped with the package.
public enum ShaderSource {
    /// The prelude for custom material shaders: the engine's frame globals
    /// (`@group(0) @binding(0)`), the per-instance vertex inputs (locations 11...15) and the
    /// helpers `instance_model`, `normal_matrix`, `safe_normalize`, `linear_to_srgb` and
    /// `encode_output` that the built-in shaders use.
    ///
    /// The engine does not prepend anything to a custom shader; start the source with this
    /// string: `try engine.makeShader(wgsl: ShaderSource.prelude + mySource)`.
    ///
    /// This is a verbatim copy of `shaders/prelude.wgsl` of the repository; a test compares the
    /// two.
    public static let prelude: String = #"""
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
"""#
}
