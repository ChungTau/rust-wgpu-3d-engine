// Built-in "standard" shader: Lambert diffuse lighting from one
// directional light, up to MAX_LOCAL_LIGHTS point and spot lights, ambient
// light and the environment's diffuse light.
//
//   colour = base_color x texture(uv0) x vertex colour x instance tint
//   lit    = colour.rgb x ((ambient + environment irradiance(N)) x occlusion
//                          + light_color x max(dot(N, L), 0)
//                          + sum of local radiance x max(dot(N, L_i), 0))
//
// `occlusion` is the screen-space ambient occlusion (1 without it).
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

// Most local lights a frame shades with.
const MAX_LOCAL_LIGHTS: u32 = 16u;
const MAX_SHADOW_CASCADES: u32 = 4u;
const MAX_LOCAL_SHADOW_LAYERS: u32 = 16u;
// Most lights of tiled lighting.
const MAX_TILED_LIGHTS: u32 = 256u;
// Unused: the size of the screen tiles light culling used before the light
// grid. Kept so that shaders naming it still compile.
const LIGHT_TILE_SIZE: u32 = 16u;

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
    // encode sRGB itself (non-sRGB target), z = frame counter, w = 1 when
    // the screen-space ambient occlusion map is bound.
    params: vec4<f32>,
    // x = number of valid entries in `local_lights`; y = number of entries
    // in `tiled_lights` when the frame has more than MAX_LOCAL_LIGHTS
    // (tiled lighting), else 0; z = cells per side of the light grid (0 when
    // the frame does not cull with it); w = 128-light texels per grid cell.
    local_light_count: vec4<u32>,
    // The frame's point and spot lights, nearest to the camera first.
    local_lights: array<LocalLight, MAX_LOCAL_LIGHTS>,
    // Clip-from-world matrix of each shadow cascade.
    shadow_view_proj: array<mat4x4<f32>, MAX_SHADOW_CASCADES>,
    // View depth at which each cascade ends.
    shadow_splits: vec4<f32>,
    // x = number of cascades (0 without shadows), y = 1 / shadow map size,
    // z = fraction of each cascade blended into the next, w = 0.
    shadow_params: vec4<f32>,
    // Normal offset of each cascade's lookup (world units).
    shadow_normal_bias: vec4<f32>,
    // Depth bias of each cascade (shadow-map depth units).
    shadow_depth_bias: vec4<f32>,
    // x = 1 when an environment lights the scene, y = its intensity, z = the
    // specular cube's roughness-1 mip level, w = 0.
    environment: vec4<f32>,
    // The environment's diffuse light as spherical harmonics (rgb), before
    // the intensity.
    environment_sh: array<vec4<f32>, 9>,
    // Per local light (same order as `local_lights`): x = its first layer
    // in `local_shadow_map`, or -1 without shadows; y = 1 for six cube faces
    // (+X, -X, +Y, -Y, +Z, -Z), 0 for one layer along the spot direction;
    // z = the size of a texel at distance 1 (world units); w = 0.
    local_shadow: array<vec4<f32>, MAX_LOCAL_LIGHTS>,
    // Clip-from-world of each layer of `local_shadow_map`.
    local_shadow_view_proj: array<mat4x4<f32>, MAX_LOCAL_SHADOW_LAYERS>,
    // x = 1 / layer size, y = depth bias, z = normal bias (both in texels),
    // w = number of layers in use.
    local_shadow_params: vec4<f32>,
    // The light grid's rows u, v and slab: the cell coordinate of a world
    // position p along each is dot(row.xyz, p) + row.w.
    light_grid: array<vec4<f32>, 3>,
};

@group(0) @binding(0) var<uniform> frame: FrameGlobals;

// The directional light's shadow map, one layer per cascade (a 1x1
// placeholder without shadows).
@group(3) @binding(0) var shadow_map: texture_depth_2d_array;
@group(3) @binding(1) var shadow_sampler: sampler_comparison;
// The environment's GGX-prefiltered radiance (mip = roughness x
// frame.environment.z), the split-sum BRDF table and their sampler; black
// and 1x1 placeholders without an environment.
@group(3) @binding(2) var environment_specular: texture_cube<f32>;
@group(3) @binding(3) var environment_brdf_lut: texture_2d<f32>;
@group(3) @binding(4) var environment_sampler: sampler;
// The local lights' shadow map (a 1x1 placeholder without local shadows),
// read with `shadow_sampler`.
@group(3) @binding(5) var local_shadow_map: texture_depth_2d_array;
// Screen-space ambient occlusion per pixel: r = visibility of ambient
// light, g = view depth of the surface it was computed for (-1 for none). A
// placeholder when `frame.params.w` is 0.
@group(3) @binding(6) var ambient_occlusion_map: texture_2d<f32>;
// The light grid: one bit per local light (light i: word i / 32, bit
// i % 32 of the light's 128-light texel i / 128) for each column and each
// slab of the world that the light's range can reach. With n =
// `frame.local_light_count.z` cells per side and t = `.w` texels per
// cell, row v < n holds column (u, v) at texels u * t ..; row n holds the
// slabs. A placeholder in frames without the grid (`.z` is 0); use
// `light_cell` and `light_word`.
@group(3) @binding(7) var light_tiles: texture_2d<u32>;

// The lights of tiled lighting, nearest first; the first ones are
// `frame.local_lights`, in the same order.
struct TiledLights {
    lights: array<LocalLight, MAX_TILED_LIGHTS>,
};

@group(3) @binding(8) var<uniform> tiled_lights: TiledLights;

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
    let len2 = dot(n, n);
    let unit = n * inverseSqrt(max(len2, 1e-16));
    return select(vec3<f32>(0.0, 0.0, 1.0), unit, len2 > 1e-16);
}

// The light from one local light reaching a surface point.
struct LightSample {
    // Unit vector from the surface towards the light.
    direction: vec3<f32>,
    // Colour x intensity x distance falloff x cone factor (multiply by
    // N.L for Lambert shading).
    radiance: vec3<f32>,
};

// 3x3 percentage-closer filter of cascade `c` at `world_position` moved
// along `normal` by the cascade's normal bias; 1 outside the cascade.
fn shadow_cascade(c: u32, world_position: vec3<f32>, normal: vec3<f32>) -> f32 {
    let offset = world_position + normal * frame.shadow_normal_bias[c];
    let clip = frame.shadow_view_proj[c] * vec4<f32>(offset, 1.0);
    let ndc = clip.xyz / clip.w;
    let uv = ndc.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z > 1.0 {
        return 1.0;
    }
    let depth = ndc.z - frame.shadow_depth_bias[c];
    let texel = frame.shadow_params.y;
    var lit = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let at = uv + vec2<f32>(f32(x), f32(y)) * texel;
            lit += textureSampleCompareLevel(shadow_map, shadow_sampler, at, i32(c), depth);
        }
    }
    return lit / 9.0;
}

// How much of the directional light reaches `world_position` (0 = fully
// shadowed, 1 = lit), from the cascade covering its view depth, blended
// into the next cascade near the boundary. `normal` is the unit geometric
// normal facing the viewer. 1 without shadows and beyond the last cascade.
fn directional_shadow(world_position: vec3<f32>, normal: vec3<f32>) -> f32 {
    let count = min(u32(frame.shadow_params.x), MAX_SHADOW_CASCADES);
    let depth = -(frame.view * vec4<f32>(world_position, 1.0)).z;
    var start = 0.0;
    for (var c = 0u; c < count; c++) {
        let end = frame.shadow_splits[c];
        if depth <= end {
            let lit = shadow_cascade(c, world_position, normal);
            let band = frame.shadow_params.z * (end - start);
            if c + 1u < count && band > 0.0 && depth > end - band {
                let t = (depth - (end - band)) / band;
                return mix(lit, shadow_cascade(c + 1u, world_position, normal), t);
            }
            return lit;
        }
        start = end;
    }
    return 1.0;
}

// Whether an environment lights the scene.
fn environment_enabled() -> bool {
    return frame.environment.x != 0.0;
}

// The environment's light reflected by a white Lambert surface with unit
// normal `n`, times the intensity: add `diffuse colour x this` to the
// ambient term. 0 without an environment.
fn environment_irradiance(n: vec3<f32>) -> vec3<f32> {
    if !environment_enabled() {
        return vec3<f32>(0.0);
    }
    let sh = frame.environment_sh;
    let e = sh[0].rgb * 0.282095
        + sh[1].rgb * (0.488603 * n.y)
        + sh[2].rgb * (0.488603 * n.z)
        + sh[3].rgb * (0.488603 * n.x)
        + sh[4].rgb * (1.092548 * n.x * n.y)
        + sh[5].rgb * (1.092548 * n.y * n.z)
        + sh[6].rgb * (0.315392 * (3.0 * n.z * n.z - 1.0))
        + sh[7].rgb * (1.092548 * n.x * n.z)
        + sh[8].rgb * (0.546274 * (n.x * n.x - n.y * n.y));
    return max(e, vec3<f32>(0.0)) * frame.environment.y;
}

// The environment's radiance around direction `r`, filtered by the GGX lobe
// of perceptual `roughness`, times the intensity. 0 without an environment.
fn environment_radiance(r: vec3<f32>, roughness: f32) -> vec3<f32> {
    if !environment_enabled() {
        return vec3<f32>(0.0);
    }
    let lod = clamp(roughness, 0.0, 1.0) * frame.environment.z;
    return textureSampleLevel(environment_specular, environment_sampler, r, lod).rgb
        * frame.environment.y;
}

// Scale and bias (x, y) of the split-sum environment BRDF: the specular
// reflection of environment_radiance(reflect(-v, n), roughness) is
// radiance x (F0 x scale + bias).
fn environment_split_sum(n_dot_v: f32, roughness: f32) -> vec2<f32> {
    let uv = vec2<f32>(clamp(n_dot_v, 0.0, 1.0), clamp(roughness, 0.0, 1.0));
    return textureSampleLevel(environment_brdf_lut, environment_sampler, uv, 0.0).rg;
}

// Number of local lights to loop over.
fn local_light_count() -> u32 {
    return min(frame.local_light_count.x, MAX_LOCAL_LIGHTS);
}

// Local light `i` as seen from `world_position` (see `light_sample`).
fn local_light_sample(i: u32, world_position: vec3<f32>) -> LightSample {
    return light_sample(frame.local_lights[i], world_position);
}

// Cell `row` (one of `frame.light_grid`) of `world_position`, clamped to
// the grid's `size` cells.
fn light_grid_cell(row: vec4<f32>, world_position: vec3<f32>, size: u32) -> u32 {
    let x = clamp(dot(row.xyz, world_position) + row.w, 0.0, f32(size - 1u));
    return min(u32(x), size - 1u);
}

// Where the lights that may reach `world_position` are listed, for
// `light_word`: x = its grid column (u | v << 16), y = its slab; x =
// 0xffffffff in frames without the light grid (every light is listed).
fn light_cell(world_position: vec3<f32>) -> vec2<u32> {
    let size = frame.local_light_count.z;
    if size == 0u {
        return vec2<u32>(0xffffffffu, 0u);
    }
    let u = light_grid_cell(frame.light_grid[0], world_position, size);
    let v = light_grid_cell(frame.light_grid[1], world_position, size);
    let slab = light_grid_cell(frame.light_grid[2], world_position, size);
    return vec2<u32>(u | (v << 16u), slab);
}

// Built-in forward shaders additionally know the private view-cluster layout.
fn fragment_light_cell(frag_position: vec4<f32>, world_position: vec3<f32>) -> vec2<u32> {
    let tiles = frame.light_grid[0];
    if tiles.x >= 0.0 {
        return light_cell(world_position);
    }
    // For the supported perspective projection, fragment w is 1 / view depth.
    if frag_position.w <= 0.0 || !(frag_position.w < 1e20) {
        return vec2<u32>(0xffffffffu, 0u);
    }
    let tile = vec2<u32>(clamp(frag_position.xy / tiles.w, vec2<f32>(0.0), tiles.yz - 1.0));
    let depth = frame.light_grid[1];
    let slice = u32(clamp(-log2(frag_position.w) * depth.x + depth.y, 0.0, depth.z - 1.0));
    return vec2<u32>(tile.x, slice * u32(tiles.z) + tile.y);
}

// Deprecated: lists every light (as `light_cell` without the grid), so
// shaders written for the former screen tiles draw the same pixels without
// culling. Use `light_cell(world_position)`.
fn light_tile(frag_position: vec4<f32>) -> vec2<u32> {
    return vec2<u32>(0xffffffffu, 0u);
}

// Number of 32-bit words of light bits to loop over.
fn light_words() -> u32 {
    let tiled = frame.local_light_count.y;
    if tiled > 0u {
        return (min(tiled, MAX_TILED_LIGHTS) + 31u) / 32u;
    }
    return 1u;
}

// Word `w` of the bits of every light: lights 32 w .. 32 w + 31 of those
// `shaded_light` reads.
fn every_light_word(w: u32) -> u32 {
    var count = local_light_count();
    if frame.local_light_count.y > 0u {
        count = min(frame.local_light_count.y, MAX_TILED_LIGHTS);
    }
    let first = w * 32u;
    if first >= count {
        return 0u;
    }
    return select((1u << min(count - first, 31u)) - 1u, 0xffffffffu, count - first >= 32u);
}

// Words 4 t .. 4 t + 3 of the light bits at `cell` (from `light_cell`).
fn light_texel(cell: vec2<u32>, t: u32) -> vec4<u32> {
    if cell.x == 0xffffffffu {
        let w = t * 4u;
        return vec4<u32>(
            every_light_word(w),
            every_light_word(w + 1u),
            every_light_word(w + 2u),
            every_light_word(w + 3u),
        );
    }
    let texels = frame.local_light_count.w;
    if frame.light_grid[0].x < 0.0 {
        return textureLoad(light_tiles, vec2<u32>(cell.x * texels + t, cell.y), 0);
    }
    let column = textureLoad(light_tiles, vec2<u32>((cell.x & 0xffffu) * texels + t, cell.x >> 16u), 0);
    let slab = textureLoad(light_tiles, vec2<u32>(cell.y * texels + t, frame.local_light_count.z), 0);
    return column & slab;
}

// Word `w` of the light bits at `cell` (from `light_cell`): bit b is light
// w * 32 + b (`shaded_light`). Without the light grid, the bits of every
// light.
fn light_word(cell: vec2<u32>, w: u32) -> u32 {
    return light_texel(cell, w / 4u)[w % 4u];
}

// Light `i` of the light bits.
fn shaded_light(i: u32) -> LocalLight {
    if frame.local_light_count.y > 0u {
        return tiled_lights.lights[i];
    }
    return frame.local_lights[i];
}

// `light` as seen from `world_position`: inverse-square falloff (clamped at
// 1 cm), the range window clamp(1 - (d / range)^4, 0, 1)^2 and the spot
// cone clamp(cos * scale + offset, 0, 1)^2. Nothing beyond the range.
fn light_sample(light: LocalLight, world_position: vec3<f32>) -> LightSample {
    let to_light = light.position_range.xyz - world_position;
    let dist2 = dot(to_light, to_light);
    let direction = select(
        vec3<f32>(0.0, 0.0, 1.0),
        to_light * inverseSqrt(max(dist2, 1e-16)),
        dist2 > 1e-16,
    );
    let distance = sqrt(dist2);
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

// How much of local light `i` reaches `world_position` (0 = fully
// shadowed, 1 = lit): a 3x3 percentage-closer filter of the light's layer
// (its cube face for point lights) at the point moved along `normal` (the
// unit geometric normal facing the viewer) and towards the light by the
// biases. 1 for lights without shadows and outside the layer.
fn local_light_shadow(i: u32, world_position: vec3<f32>, normal: vec3<f32>) -> f32 {
    if i >= MAX_LOCAL_LIGHTS {
        return 1.0;
    }
    let info = frame.local_shadow[i];
    if info.x < 0.0 {
        return 1.0;
    }
    let from_light = world_position - frame.local_lights[i].position_range.xyz;
    let distance = length(from_light);
    if distance < 1e-6 {
        return 1.0;
    }
    // World size of one texel at this distance.
    let texel_world = distance * info.z;
    let params = frame.local_shadow_params;
    let offset = world_position + normal * (params.z * texel_world)
        - from_light * (params.y * texel_world / distance);
    var layer = u32(info.x);
    if info.y > 0.5 {
        let v = offset - frame.local_lights[i].position_range.xyz;
        let a = abs(v);
        if a.x >= a.y && a.x >= a.z {
            layer += select(1u, 0u, v.x > 0.0);
        } else if a.y >= a.z {
            layer += select(3u, 2u, v.y > 0.0);
        } else {
            layer += select(5u, 4u, v.z > 0.0);
        }
    }
    layer = min(layer, MAX_LOCAL_SHADOW_LAYERS - 1u);
    let clip = frame.local_shadow_view_proj[layer] * vec4<f32>(offset, 1.0);
    if clip.w <= 0.0 {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let uv = ndc.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z > 1.0 {
        return 1.0;
    }
    var lit = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let at = uv + vec2<f32>(f32(x), f32(y)) * params.x;
            lit += textureSampleCompareLevel(local_shadow_map, shadow_sampler, at, i32(layer), ndc.z);
        }
    }
    return lit / 9.0;
}

// Visibility of ambient and environment light at a fragment, from the
// screen-space ambient occlusion: 1 (unoccluded) without it, and for a
// fragment in front of the surface the occlusion was computed for (blended,
// cut-out or custom surfaces, which the depth prepass does not draw).
// `frag_position` is the fragment's @builtin(position).
fn screen_ambient_occlusion(frag_position: vec4<f32>, world_position: vec3<f32>) -> f32 {
    if frame.params.w < 0.5 {
        return 1.0;
    }
    let texel = textureLoad(ambient_occlusion_map, vec2<i32>(frag_position.xy), 0);
    let depth = -(frame.view * vec4<f32>(world_position, 1.0)).z;
    if abs(texel.g - depth) > 0.03 * depth + 0.001 {
        return 1.0;
    }
    return texel.r;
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
    // Invariant, so the depth prepass and the main pass compute the same depth.
    @invariant @builtin(position) clip_position: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) world_position: vec3<f32>,
};

@vertex
fn vs_main(vertex: VertexInput, instance: InstanceInput) -> VertexOutput {
    let model = instance_model(instance);
    let world = model * vec4<f32>(vertex.position, 1.0);
    var out: VertexOutput;
    out.clip_position = frame.view_proj * world;
    out.world_position = world.xyz;
    out.world_normal = normal_matrix(model) * vertex.normal;
    out.uv = vertex.uv;
    out.color = vertex.color * instance.tint;
    return out;
}

// Whether `shade` may read the lights from `frame.local_lights` and skip
// the shadow lookups: with at most MAX_LOCAL_LIGHTS lights
// (`local_light_count.y` is 0) the light bits index `frame.local_lights`,
// and without local light shadows (no shadow layer in use,
// `local_shadow_params.w` is 0) `local_light_shadow` returns 1 for every
// light. `shade` then loops over every light (without the light grid,
// `local_light_count.z` is 0) or over the bits of the fragment's grid cell
// (one word), in index order, with the same maths as the general loop.
// The values come from the frame uniform, so the branches are uniform
// across a draw.
fn plain_local_lights() -> bool {
    return frame.local_light_count.y == 0u && frame.local_shadow_params.w == 0.0;
}

// Whether `shade` may skip `light` at `world_position` before any of its
// maths: the light has a range (> 0; 0 is unbounded) and the fragment is
// beyond it, grown by 0.1% so that rounding in `light_sample` (whose
// distance / range is then still > 1) cannot matter. There the range window
// clamp(1 - (d / range)^4, 0, 1)^2 is exactly 0, so the light's radiance is
// exactly 0, and so is everything `shade` would add for it (the diffuse,
// specular and shadowed terms all multiply the radiance by finite
// factors): skipping it changes no pixel. Written as one comparison of
// min(d^2 - reach^2, range) with 0, which is the cheapest form measured.
// The result can differ between neighbouring fragments: a SIMD group
// straddling a range's edge still runs the light for all of them.
fn beyond_light_range(light: LocalLight, world_position: vec3<f32>) -> bool {
    let to_light = light.position_range.xyz - world_position;
    let reach = light.position_range.w * 1.001;
    return min(dot(to_light, to_light) - reach * reach, light.position_range.w) > 0.0;
}

// The fragment's linear colour (straight alpha).
fn shade(in: VertexOutput, front_facing: bool) -> vec4<f32> {
    let texel = textureSample(base_texture, base_sampler, in.uv);
    let base = material.base_color * texel * in.color;
    if material.alpha_cutoff > 0.0 && base.a < material.alpha_cutoff {
        discard;
    }
    var n = safe_normalize(in.world_normal);
    if !front_facing {
        n = -n;
    }
    var lit = max(dot(n, frame.light_direction.xyz), 0.0);
    if lit > 0.0 {
        lit *= directional_shadow(in.world_position, n);
    }
    let ambient = (frame.ambient.rgb + environment_irradiance(n))
        * screen_ambient_occlusion(in.clip_position, in.world_position);
    var light = ambient + frame.light_color.rgb * lit;
    if plain_local_lights() {
        if frame.local_light_count.z == 0u {
            for (var i = 0u; i < local_light_count(); i++) {
                let local = frame.local_lights[i];
                if beyond_light_range(local, in.world_position) {
                    continue;
                }
                let sample = light_sample(local, in.world_position);
                light += sample.radiance * max(dot(n, sample.direction), 0.0);
            }
        } else {
            // The lights of the fragment's grid cell, in index order.
            var bits = light_texel(fragment_light_cell(in.clip_position, in.world_position), 0u).x;
            while bits != 0u {
                let i = countTrailingZeros(bits);
                bits &= bits - 1u;
                let local = frame.local_lights[i];
                if beyond_light_range(local, in.world_position) {
                    continue;
                }
                let sample = light_sample(local, in.world_position);
                light += sample.radiance * max(dot(n, sample.direction), 0.0);
            }
        }
    } else {
        let cell = fragment_light_cell(in.clip_position, in.world_position);
        let shadows = frame.local_shadow_params.w != 0.0;
        let words = light_words();
        for (var t = 0u; t * 4u < words; t++) {
            let texel = light_texel(cell, t);
            for (var c = 0u; c < min(words - t * 4u, 4u); c++) {
                var bits = texel[c];
                while bits != 0u {
                    let i = (t * 4u + c) * 32u + countTrailingZeros(bits);
                    bits &= bits - 1u;
                    let local = shaded_light(i);
                    if beyond_light_range(local, in.world_position) {
                        continue;
                    }
                    let sample = light_sample(local, in.world_position);
                    var lit = max(dot(n, sample.direction), 0.0);
                    if shadows && lit > 0.0 {
                        lit *= local_light_shadow(i, in.world_position, n);
                    }
                    light += sample.radiance * lit;
                }
            }
        }
    }
    return vec4<f32>(base.rgb * light, base.a);
}

@fragment
fn fs_main(in: VertexOutput, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    return encode_output(shade(in, front_facing));
}

// Order-independent transparency (`RenderSettings::order_independent_transparency`):
// what a blended fragment adds to the main pass's weighted sums, colour
// premultiplied by alpha (target 1, summed) and alpha (target 2, which
// keeps the product of 1 - alpha). The weight falls with view depth, so
// nearer surfaces count more where layers overlap.
struct OitOutput {
    @location(1) accum: vec4<f32>,
    @location(2) reveal: f32,
};

fn oit_output(premultiplied: vec4<f32>, frag_position: vec4<f32>) -> OitOutput {
    let ndc = vec4<f32>(
        frag_position.x * frame.viewport.z * 2.0 - 1.0,
        1.0 - frag_position.y * frame.viewport.w * 2.0,
        frag_position.z,
        1.0,
    );
    let world = frame.inv_view_proj * ndc;
    let z = abs((frame.view * vec4<f32>(world.xyz / world.w, 1.0)).z);
    let a = premultiplied.a;
    let w = a * clamp(10.0 / (1e-5 + pow(z / 5.0, 2.0) + pow(z / 200.0, 6.0)), 1e-2, 3e2);
    var out: OitOutput;
    out.accum = vec4<f32>(premultiplied.rgb, a) * w;
    out.reveal = a;
    return out;
}

@fragment
fn fs_oit(in: VertexOutput, @builtin(front_facing) front_facing: bool) -> OitOutput {
    let c = shade(in, front_facing);
    return oit_output(vec4<f32>(c.rgb * c.a, c.a), in.clip_position);
}

// For materials whose colour is premultiplied by alpha already.
@fragment
fn fs_oit_premultiplied(in: VertexOutput, @builtin(front_facing) front_facing: bool) -> OitOutput {
    return oit_output(shade(in, front_facing), in.clip_position);
}
