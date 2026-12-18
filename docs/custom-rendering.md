# Custom rendering

The engine ships three materials (unlit, Lambert-lit and metallic-roughness PBR). Anything else is application code built on generic plumbing, with no special support in the engine:

| Mechanism | What it gives you |
|---|---|
| Custom WGSL materials | Your own vertex and fragment shaders, drawn by the engine's draw list. |
| Custom vertex attributes | Per-vertex data of any layout, uploaded and bound for you. |
| Application storage buffers | Read-only tables in `@group(2)`, written from the CPU or by compute. |
| Raw bind groups | A complete `@group(2)` you build yourself. |
| MSL fragment stages (experimental, Metal) | Programmable blending: a fragment function that reads the colour already in the target. |
| Frame hooks | Your own commands in the frame's encoder, before and after the main pass, through the restricted `engine_render::ext` API (raw wgpu only with `unsafe`). |
| `FullscreenPass` | Post-processing with a fullscreen triangle. |
| `ComputeTask` | Compute dispatches. |

The interface the shaders must follow is the [bind-group and vertex-buffer contract](architecture.md#bind-group-and-vertex-buffer-contract). All snippets are from, or checked against, the `custom-shader` example (see the [walkthrough](#walkthrough-the-custom-shader-example)).

## Custom WGSL materials

### The prelude

`engine_render::shader::SHADER_PRELUDE` is WGSL source (`shaders/prelude.wgsl`) that you prepend to your shader. It declares the engine side of the contract identically to the built-in shaders:

```wgsl
struct FrameGlobals {
    view_proj: mat4x4<f32>,        // clip-from-world
    view: mat4x4<f32>,             // view-from-world
    inv_view_proj: mat4x4<f32>,    // world-from-clip
    camera_position: vec4<f32>,    // xyz = world position, w = 1
    viewport: vec4<f32>,           // x = width, y = height (pixels), z = 1/width, w = 1/height
    ambient: vec4<f32>,            // rgb = ambient colour x intensity (linear)
    light_direction: vec4<f32>,    // xyz = unit vector from surfaces towards the directional light
    light_color: vec4<f32>,        // rgb = directional light colour x intensity (linear)
    params: vec4<f32>,             // x = time (s, wraps every hour), y = 1 if the shader must
                                   // sRGB-encode its output, z = frame counter, w = 1 with
                                   // the ambient occlusion map bound
    local_light_count: vec4<u32>,  // x = number of valid local lights; y = number of
                                   // tiled lights with more than 16 (else 0); z = light
                                   // grid cells per side (0 without the grid); w = its
                                   // 128-light texels per cell
    local_lights: array<LocalLight, MAX_LOCAL_LIGHTS>, // point and spot lights, nearest first
    shadow_view_proj: array<mat4x4<f32>, MAX_SHADOW_CASCADES>, // clip-from-world per cascade
    shadow_splits: vec4<f32>,      // view depth at which each cascade ends
    shadow_params: vec4<f32>,      // x = cascade count (0 without shadows), y = 1/map size,
                                   // z = fraction of each cascade blended into the next
    shadow_normal_bias: vec4<f32>, // per cascade, world units
    shadow_depth_bias: vec4<f32>,  // per cascade, shadow-map depth units
    environment: vec4<f32>,        // x = 1 with an environment, y = intensity,
                                   // z = the specular cube's roughness-1 mip level
    environment_sh: array<vec4<f32>, 9>, // diffuse light as spherical harmonics (rgb),
                                   // before the intensity
    local_shadow: array<vec4<f32>, MAX_LOCAL_LIGHTS>, // per local light: x = first layer
                                   // (-1 without shadows), y = 1 for six cube faces,
                                   // z = texel size at distance 1
    local_shadow_view_proj: array<mat4x4<f32>, MAX_LOCAL_SHADOW_LAYERS>, // per layer
    local_shadow_params: vec4<f32>, // x = 1/layer size, y = depth bias, z = normal bias
                                   // (texels), w = layers in use
    light_grid: array<vec4<f32>, 3>, // light grid rows u, v, slab: a world position's cell
                                   // coordinate along each is dot(row.xyz, p) + row.w
};
@group(0) @binding(0) var<uniform> frame: FrameGlobals;

// The directional light's shadow map, one layer per cascade; a 1x1
// placeholder without shadows.
@group(3) @binding(0) var shadow_map: texture_depth_2d_array;
@group(3) @binding(1) var shadow_sampler: sampler_comparison;
// The environment's GGX-prefiltered radiance, the split-sum BRDF table and
// their sampler; black and 1x1 placeholders without an environment.
@group(3) @binding(2) var environment_specular: texture_cube<f32>;
@group(3) @binding(3) var environment_brdf_lut: texture_2d<f32>;
@group(3) @binding(4) var environment_sampler: sampler;
// The local lights' shadow map, read with `shadow_sampler`; a 1x1
// placeholder without local shadows.
@group(3) @binding(5) var local_shadow_map: texture_depth_2d_array;
// Screen-space ambient occlusion per pixel (r = visibility, g = view depth of
// the surface it belongs to); a 1x1 placeholder without it.
@group(3) @binding(6) var ambient_occlusion_map: texture_2d<f32>;
// The light grid: per world column and per slab, one bit per local light
// whose range can reach it; a 1x1 placeholder in frames without the grid
// (frame.local_light_count.z is 0). Read it through `light_cell` and
// `light_word`.
@group(3) @binding(7) var light_tiles: texture_2d<u32>;
// The tiled lights (up to MAX_TILED_LIGHTS, 256), nearest first; the first
// ones are `frame.local_lights`.
@group(3) @binding(8) var<uniform> tiled_lights: TiledLights;

struct InstanceInput {             // vertex buffer 1, step mode instance
    @location(11) model_0: vec4<f32>,
    @location(12) model_1: vec4<f32>,
    @location(13) model_2: vec4<f32>,
    @location(14) model_3: vec4<f32>,
    @location(15) tint: vec4<f32>, // linear RGBA
};
```

and these helper functions:

| Function | Purpose |
|---|---|
| `instance_model(instance) -> mat4x4<f32>` | The instance's world-from-object matrix. |
| `normal_matrix(model) -> mat3x3<f32>` | Cofactor matrix; correct for non-uniform scale and mirroring. Normalise the result. |
| `safe_normalize(n) -> vec3<f32>` | Normalises, falling back to +Z for degenerate vectors. |
| `linear_to_srgb(c) -> vec3<f32>` | sRGB transfer function. |
| `encode_output(color) -> vec4<f32>` | Leaves the colour unchanged for sRGB targets (the hardware encodes) and sRGB-encodes it otherwise. Call it on the final colour. |
| `local_light_count() -> u32` | Number of local lights to loop over (at most `MAX_LOCAL_LIGHTS`, 16). |
| `light_cell(world_position) -> vec2<u32>`, `light_words() -> u32`, `light_word(cell, w) -> u32`, `shaded_light(i) -> LocalLight`, `light_sample(light, world_position) -> LightSample` | The built-in shaders' light loop, which takes the [light grid](rust-api.md#light-culling) and [tiled lighting](rust-api.md#tiled-lighting) into account: for `w` below `light_words()`, each set bit `b` of `light_word(light_cell(world_position), w)` is light `i = w * 32 + b`, in ascending order; shade it with `light_sample(shaded_light(i), world_position)` and `local_light_shadow(i, ..)`. The bits are those of the lights that can reach the point's grid cell, or, in frames without the grid, of every light (the `local_light_count()` lights of `frame.local_lights`, or the tiled lights). `light_texel(cell, t)` returns words `4t` to `4t + 3` at once. `light_tile(frag_position)`, the former screen-tile lookup, still compiles and lists every light: replace it with `light_cell(world_position)` to cull. When `frame.local_light_count.y` is 0 (16 lights or fewer) and `frame.local_shadow_params.w` is 0 (no local shadow layers), the built-in shaders read the lights from `frame.local_lights` without `local_light_shadow`, in a counted loop over `local_light_count()` without the grid and a bit scan of one word with it: the same lights in the same order, and on mobile GPUs a much cheaper fragment. The values are uniform, so the branches are too. In every loop they skip a ranged light before `light_sample` where `world_position` is beyond its range grown by 0.1% (its radiance is exactly 0 there). |
| `local_light_sample(i, world_position) -> LightSample` | Local light `i` seen from a surface point: `direction` (unit, towards the light) and `radiance` (colour × intensity × distance falloff × range window × spot cone). Multiply `radiance` by `max(dot(N, direction), 0)` for Lambert shading. |
| `directional_shadow(world_position, normal) -> f32` | How much of the directional light reaches a surface point, from 0 (in shadow) to 1 (lit): a 3×3 percentage-closer filter of the cascade covering the point's view depth (blended with the next cascade near its end), looked up from the point moved along `normal` (unit, the geometric normal facing the viewer) by that cascade's normal bias. Always 1 without shadows and beyond the last cascade. Multiply the directional light by it. |
| `shadow_cascade(c, world_position, normal) -> f32` | The same lookup in cascade `c` only; 1 outside its layer. |
| `local_light_shadow(i, world_position, normal) -> f32` | How much of local light `i` reaches a surface point, from 0 to 1: a 3×3 percentage-closer filter of the light's layer (the cube face facing the point, for point lights), looked up from the point moved along `normal` and towards the light by the biases. Always 1 for lights without shadows. Multiply `local_light_sample(i, ..).radiance` by it. |
| `screen_ambient_occlusion(frag_position, world_position) -> f32` | Visibility of ambient light at a fragment from the [screen-space ambient occlusion](rust-api.md#ambient-occlusion), 0 to 1: pass the fragment's `@builtin(position)` and world position. 1 without it, and for a fragment that is not the surface the occlusion was computed for (custom-shader surfaces are not in the depth prepass, so a custom surface drawn over a built-in one reads that one's occlusion only if it lies at the same depth). Multiply the ambient and environment terms by it. |
| `environment_enabled() -> bool` | Whether an [environment](rust-api.md#environment-lighting-and-skybox) lights the scene. |
| `environment_irradiance(n) -> vec3<f32>` | The environment's light reflected by a white Lambert surface with unit normal `n` (from its spherical harmonics, times the intensity): add `diffuse colour × this` to the ambient term. 0 without an environment. |
| `environment_radiance(r, roughness) -> vec3<f32>` | The environment's radiance around direction `r`, filtered by the GGX lobe of perceptual `roughness` (0..1), times the intensity. 0 without an environment. |
| `environment_split_sum(n_dot_v, roughness) -> vec2<f32>` | Scale and bias of the split-sum BRDF: the specular reflection of `environment_radiance(reflect(-v, n), roughness)` is that radiance × (F0 × x + y). |

`LocalLight` holds `position_range` (xyz, range), `color_cone_scale` (rgb × intensity, spot scale) and `direction_cone_offset` (spot direction, spot offset); `local_light_sample` turns them into light, so a shader rarely reads them directly. A Lambert loop over every light:

```wgsl
var light = frame.ambient.rgb + frame.light_color.rgb * max(dot(n, frame.light_direction.xyz), 0.0);
for (var i = 0u; i < local_light_count(); i++) {
    let s = local_light_sample(i, world_position);
    light += s.radiance * max(dot(n, s.direction), 0.0);
}
```

Because the prelude declares `frame` and `InstanceInput`, your shader must not declare them again. A shader that declares its own, shorter copy of `FrameGlobals` (for example the 288-byte block of earlier versions, without the local lights) still validates and runs.

### A minimal material

A pulsing, lit tint driven by a parameter block and the frame time:

```rust
use bytemuck::{Pod, Zeroable};
use engine_render::prelude::*;
use engine_render::shader::SHADER_PRELUDE;

const PULSE_WGSL: &str = r#"
struct Params {
    tint: vec4<f32>,
    speed: f32,
};
@group(1) @binding(0) var<uniform> params: Params;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
};

@vertex
fn vs_main(vertex: VertexInput, instance: InstanceInput) -> VertexOutput {
    let model = instance_model(instance);
    var out: VertexOutput;
    out.clip_position = frame.view_proj * model * vec4<f32>(vertex.position, 1.0);
    out.world_normal = normal_matrix(model) * vertex.normal;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let n = safe_normalize(in.world_normal);
    let pulse = 0.5 + 0.5 * sin(frame.params.x * params.speed);
    let lit = max(dot(n, frame.light_direction.xyz), 0.0);
    let rgb = params.tint.rgb * (0.25 + 0.75 * lit * pulse);
    return encode_output(vec4<f32>(rgb, params.tint.a));
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PulseParams {
    tint: [f32; 4],
    speed: f32,
    _pad: [f32; 3], // the block must be a multiple of 16 bytes
}

fn add_pulse(scene: &mut Scene) -> Result<(), Box<dyn std::error::Error>> {
    let shader = scene.add_shader("pulse", &format!("{SHADER_PRELUDE}\n{PULSE_WGSL}"))?;
    let params = PulseParams { tint: [0.9, 0.4, 0.2, 1.0], speed: 3.0, _pad: [0.0; 3] };
    let material = scene.add_material(Material::custom(shader).with_params_pod(&params))?;
    let mesh = scene.add_mesh(primitives::uv_sphere(1.0, 32, 16))?;
    scene.add_node(Node::new(mesh, material));
    Ok(())
}
```

The shader is validated and reflected inside `add_shader`, on the calling thread and without a GPU. A returned `ShaderError` carries a formatted diagnostic with a source excerpt. Time only advances when frames are rendered; in on-demand mode an animated shader needs `RenderMode::Continuous` (or a frame request per tick).

### What the engine checks

`add_shader` rejects a shader that:

- is not valid WGSL, or does not pass naga validation with the WebGPU-baseline capabilities plus immediate data (shaders that rely on other optional device features are rejected; see [per-node immediate data](#per-node-immediate-data) for what the device must allow);
- has no unique vertex entry point (named `vs_main`, or the only vertex entry point), or more than one fragment entry point without one named `fs_main`;
- uses a vertex input that is not a scalar or vector, or a location above 15, or an instance input at locations 11..=15 that is not `vec4<f32>`;
- declares anything in `@group(0)` other than the `FrameGlobals` uniform at binding 0, or a larger block than the engine provides;
- declares `@group(1) @binding(0)` as anything but a uniform of at most 256 bytes; odd bindings 1, 3, 5, 7 must be `texture_2d<f32>` and even bindings 2, 4, 6, 8 filtering samplers;
- declares anything in `@group(3)` other than the shadow map (`texture_depth_2d_array`) at binding 0, its `sampler_comparison` at binding 1, the environment's specular cube (`texture_cube<f32>`) at 2, its BRDF table (`texture_2d<f32>`) at 3, their filtering sampler at 4 and the local lights' shadow map (`texture_depth_2d_array`) at 5, as the prelude does;
- uses a bind group above 3. Group 2 is free-form from the engine's point of view.

At render time, `Material::params` must be at least as large as the block the shader declares; otherwise the material's nodes are skipped and the reason is available from `Renderer::take_errors`. `Scene::add_material` checks the CPU-side invariants (a multiple of 16 bytes, at most 256; at most four storage buffers; storage buffers and a raw bind group are mutually exclusive).

Avoid module-scope `var<private>` in shaders: some backends copy it per invocation, and the engine's own source records it as a measured hazard on Metal. Use `const` for lookup tables. `engine_render::shader::contains_private_var(source)` detects it.

### Textures in custom materials

Texture slots work the same as for the built-ins: `Material::custom(shader).with_texture(slot, handle)`, and the shader declares `@group(1) @binding(1 + 2*slot)` as `texture_2d<f32>` and `@group(1) @binding(2 + 2*slot)` as a sampler. Empty slots bind a 1x1 white texture. The sampler comes from the texture's `TextureOptions`.

## Custom vertex attributes

Meshes carry arbitrary attributes. The engine stores, validates and uploads the bytes; it attaches no meaning to them. Locations 0..=4 are the standard attributes, 5..=10 are free, and 11..=15 are reserved for instance data.

```rust
use engine_core::{MeshBuilder, VertexFormat};

let weights: Vec<f32> = vec![0.0, 0.5, 1.0];
let mesh = MeshBuilder::new()
    .positions(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    // id 0, one f32 per vertex, shader location 5
    .custom(0, VertexFormat::Float32, 5, bytemuck::cast_slice(&weights))
    .indices_u16(&[0, 1, 2])
    .build()?;
```

In WGSL the attribute is `@location(5) weight: f32`. `Uint*` and `Sint*` formats are read as `u32`/`i32`, and `Unorm`/`Snorm` formats as floats. Inputs a shader declares but the mesh lacks read constant defaults (normal `(0, 0, 1)`, colour `(1, 1, 1, 1)`, everything else 0), so one shader can serve meshes with different layouts. Pipelines are cached per mesh layout.

## Application storage buffers

A storage buffer is an opaque block of bytes owned by the scene:

```rust
let table = scene.add_buffer(vec![0u8; 256]);
let material = scene.add_material(Material::custom(shader).with_buffer(table))?;
// Later, from the CPU. Offset and length must be multiples of 4.
scene.update_buffer(table, 0, bytemuck::bytes_of(&[1.0f32, 2.0, 3.0, 4.0]))?;
```

- Up to four buffers per material, bound read-only at `@group(2) @binding(i)` in the order added: `@group(2) @binding(0) var<storage, read> table: Table;`.
- Buffers are zero-padded to a multiple of 4 bytes with a minimum of 16.
- Before drawing, every `@group(2)` binding the shader's entry points use is checked: it must be a `var<storage, read>` buffer, the material must bind a buffer there, and the buffer must be at least as large as the declared type (`ShaderInfo::storage_bindings`, with `StorageBinding::min_size` as wgpu computes it; a runtime-sized array counts one element). A material that fails is skipped and reported as `SceneError::InvalidMaterial`, naming the shader, the binding and both sizes; the rest of the frame is drawn. Bindings declared but not used are not checked. Shrinking a buffer with `replace_buffer` below what a material's shader needs skips that material from the next frame.
- `update_buffer` uploads the changed range when the renderer has the preceding revision. A renderer that missed an update uploads the whole buffer. `replace_buffer` can also change the size.
- Several materials may share a buffer.
- Inside hooks, `FrameContext::storage_buffer(handle)` returns the GPU buffer, created with `STORAGE | COPY_DST` usage so that compute passes can write it. Mesh vertex buffers (`vertex_buffer`) and textures (`texture_view`) are reachable the same way.

The `custom-shader` example reads storage buffers in the vertex stage. That has only been run on Metal; the device limits on other backends (the engine requests downlevel limits by default, `LimitsPolicy::Downlevel`) have not been tested for it.

## Per-node immediate data

Immediate data is a small block of bytes set for one draw call, without a buffer or a bind group: wgpu's `Features::IMMEDIATES`, which Metal implements with `setVertexBytes`/`setFragmentBytes`. It suits a few values that differ from node to node and change often, such as an index, a colour or animation parameters, where a storage buffer would need an update and an index.

Enable it when the device is created, then declare one `var<immediate>` block in the shader:

```rust
use engine_render::{GpuConfig, ImmediateData};

let gpu = GpuConfig {
    immediate_size: 32, // bytes; 0 (the default) leaves immediate data off
    ..GpuConfig::default()
};
let mut engine = Engine::new_headless(&gpu, EngineConfig::default())?;
```

```wgsl
struct Immediates {
    color: vec4<f32>,
    offset: vec4<f32>,
};
var<immediate> imm: Immediates;

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return imm.color;
}
```

```rust
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Immediates {
    color: [f32; 4],
    offset: [f32; 4],
}

let data = ImmediateData::from_pod(&Immediates { color: [1.0, 0.0, 0.0, 1.0], offset: [0.0; 4] })?;
let node = scene.add_node(Node::new(mesh, material).with_immediates(data));
// Later; equal data is no change. `None` clears it.
scene.set_node_immediates(node, Some(ImmediateData::new(vec![0u8; 16])?))?;
```

- `GpuConfig::immediate_size` must be 0 or a multiple of 4 up to 256 (`shader::MAX_IMMEDIATE_SIZE`). Device creation fails with `GpuError::RequestDevice` if the adapter does not support that much. `GpuCapabilities::max_immediate_size` reports what the device allows.
- `ImmediateData` is 4 to 256 bytes, a multiple of 4. It fills the shader's block from its start; bytes it does not cover read as zero, and a node without data reads zeros everywhere.
- naga does not allow arrays in the immediate address space; use scalars, vectors, matrices and structs of them. `ShaderInfo::immediate_size` is the block's size.
- A shader whose block is larger than the device allows (including any block on a device created without `immediate_size`) is reported once as `ShaderError::Interface` naming `GpuConfig::immediate_size`, and nodes using it are skipped.
- A node whose data is longer than its shader's block is skipped and counted in `RenderStats::nodes_skipped`.
- Nodes with immediate data are never merged with other nodes into one instanced draw; a node's own instances still draw in one call, all with the node's data. `RenderStats::immediate_writes` counts the writes; a draw that needs the same bytes as the previous one writes nothing.
- On iOS, set `HostConfiguration(immediateSize:)` in Swift (`W3DHostConfig.immediate_size` in C), and `Engine.setImmediates(_:of:)` (`w3d_node_set_immediates`) per node.

Immediate data has been run on Metal (macOS, the iOS simulator and an iPhone). Other backends that wgpu supports it on have not been tested with the engine.

### Choosing between immediate data, tints, storage buffers and materials

Immediate data costs one draw call per node. When many nodes share a mesh and material, the ways that keep them in one instanced draw are cheaper:

- **Up to 16 bytes per node (a colour, four scalars):** use the node tint (`Node::tint`, `@location(15)` in the instance input). Nodes with the same mesh and material still merge.
- **More per node, thousands of nodes:** put the data in a storage buffer and index it with `@builtin(instance_index)` from one instanced node.
- **More than 16 bytes per node, up to a few thousand nodes, or nodes that draw separately anyway** (different meshes or materials): immediate data, with no buffer or indexing to manage.
- **Avoid one material per node** for per-node values, especially values that change every frame.

Measured with a scratch benchmark of N small quads sharing one mesh, each with its own colour (1280x1280 offscreen target, 4x MSAA, median of 200 frames after 20 warm-up frames, each frame waiting for the GPU, so the time includes the scene changes, encoding and GPU work). On an iPhone 18 Pro (iOS 27.2.1, release build):

| N | Colours | Tint (1 draw) | Storage buffer (1 draw) | Immediate data (N draws) | Material per node (N draws) |
|---|---|---|---|---|---|
| 100 | changed every frame | 0.22 ms | 0.24 ms | 0.23 ms | 0.52 ms |
| 1 000 | unchanged | 0.24 ms | 0.22 ms | 0.37 ms | 0.61 ms |
| 1 000 | changed every frame | 0.22 ms | 0.22 ms | 0.38 ms | 4.27 ms |
| 4 000 | changed every frame | 0.30 ms | 0.27 ms | 0.94 ms | 16.0 ms |
| 10 000 | unchanged | 0.44 ms | 0.34 ms | 1.80 ms | 5.07 ms |
| 10 000 | changed every frame | 0.48 ms | 0.45 ms | 2.00 ms | 42.3 ms |

An Apple M5 Pro Mac (macOS 27.3) showed the same ordering (10 000 nodes changed every frame: 0.43, 0.38, 2.52 and 53.7 ms). These are synthetic scenes without lighting or large meshes, short runs without thermal monitoring; measure your own scene before relying on the numbers.

## Experimental: MSL fragment stages and programmable blending

Fixed-function blending only combines the new colour with the target's colour by the few formulas of `BlendMode`. Apple GPUs can do more: a Metal fragment function may read the colour attachment it is about to overwrite (`[[color(0)]]`, "framebuffer fetch") and compute any blend itself. WGSL cannot express that, so the engine lets a material shader replace its fragment stage with Metal Shading Language, passed to Metal unchecked through wgpu's passthrough shaders.

**This is experimental and unsafe.** Nothing checks the MSL; it runs as native GPU code. The contract, stated the same way in the Rust API (`ValidatedShader::with_msl_fragment`), the C header and Swift:

- *MSL that does not compile is not a breach of it.* It is reported later (`ShaderError::Device` from `Renderer::take_errors`, `w3d_engine_poll_error`, `Engine.drainErrors()`), without Metal's diagnostic, and the materials that use the shader are skipped.
- *The caller guarantees the rest:* that the `fs_main` entry point and its `[[stage_in]]` members match the WGSL vertex outputs and the engine's resource slots (below), that every resource access stays within what is bound to that slot, and that the source is trusted, as trusted as native GPU code the application runs itself. Breaking this can produce garbage, GPU errors, device loss, or reads and writes of memory outside the bound resources.

The API is outside the semver guarantees and needs the `experimental-metal` feature of `engine-render` or `engine-ios` ([experimental features](getting-started.md#experimental-features)); the C ABI and the Swift package have it by default, and report whether the build can run it with `w3d_library_capabilities()` (`W3D_CAPABILITY_MSL_FRAGMENT`, Swift `EngineHost.capabilities.contains(.mslFragment)`).

```rust
use engine_render::{BlendMode, GpuConfig, Material};

let gpu = GpuConfig {
    passthrough_shaders: true, // wgpu::Features::PASSTHROUGH_SHADERS
    ..GpuConfig::default()
};
let mut engine = Engine::new_headless(&gpu, EngineConfig::default())?;
// SAFETY: `DIFFERENCE_MSL` matches `DIFFERENCE_WGSL` and the slot table below.
let shader = unsafe {
    engine.scene_mut().add_shader_with_msl_fragment("difference", DIFFERENCE_WGSL, DIFFERENCE_MSL)
}?;
let material = engine.scene_mut().add_material(
    Material::custom(shader)
        .with_params_pod(&[0.25f32, 0.5, 0.75, 1.0])
        .with_blend(BlendMode::Programmable),
)?;
```

The WGSL provides the vertex stage and the interface. It is validated and reflected as usual (bind groups, parameter size, vertex inputs, `var<immediate>`); a fragment entry point in it, if any, is ignored. Its vertex outputs at `@location(N)` reach the MSL as `[[user(locN)]]`:

```wgsl
struct VertexOutput {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) tint: vec4<f32>,
};
```

```metal
#include <metal_stdlib>
using namespace metal;

struct Params { float4 color; };
struct FragmentInput { float4 tint [[user(loc0), flat]]; };

fragment float4 fs_main(FragmentInput in [[stage_in]],
                        float4 dst [[color(0)]],
                        constant Params& params [[buffer(1)]]) {
    return float4(abs(params.color.rgb * in.tint.rgb - dst.rgb), 1.0); // difference blend
}
```

The fragment function must be called `fs_main` (`shader::MSL_FRAGMENT_ENTRY`). Its resources follow wgpu's Metal slot assignment for the engine's pipeline layout:

| Resource | MSL slot |
|---|---|
| Immediate data, if the WGSL declares `var<immediate>` | `buffer(0)` |
| Frame globals (`@group(0) @binding(0)`) | `buffer(0)`, or `buffer(1)` with immediate data |
| Material parameters (`@group(1) @binding(0)`) | `buffer(1)`, or `buffer(2)` with immediate data |
| Material texture *i* and its sampler (`@group(1)`, bindings `1 + 2i` and `2 + 2i`) | `texture(i)`, `sampler(i)` |
| Storage buffer *i* (`@group(2) @binding(i)`) | the next buffer slots in order, followed by wgpu's buffer-sizes buffer |

Raw bind groups (`@group(2)` built by the application) take the buffer, texture and sampler slots after group 1's in binding order, each kind counted separately, counting only the bindings visible to the fragment stage. The directional shadow map, the environment's two textures, the local lights' shadow map and the two samplers (`@group(3)`, bound for every material) take the next texture and sampler slots after those, in binding order (so the local shadow map's texture slot follows the BRDF table's).

- `BlendMode::Programmable` turns fixed-function blending off. The material is drawn like the other blended modes: after opaque draws, back to front, without depth writes. With the default 4x MSAA the colour read is per sample.
- With `RenderSettings::order_independent_transparency` the main pass has two more colour attachments, 1 and 2, holding the transparency sums ([rust-api.md](rust-api.md#order-independent-transparency-experimental-apple-gpus)). An MSL fragment stage must not write them; programmable materials are drawn after the sums are composited, so `[[color(0)]]` already holds the transparent surfaces.
- `GpuCapabilities::msl_fragment_shaders` tells whether the device has passthrough shaders on Metal. Without them a shader with an MSL fragment stage is reported once as `ShaderError::Interface` naming `GpuConfig::passthrough_shaders`, and its materials are skipped. Other backends are not supported.
- MSL that does not compile is reported as `ShaderError::Device` without Metal's diagnostic text (wgpu does not pass it on); its materials are skipped and the device stays usable. Compile the MSL with `xcrun metal` to see the compiler's messages.
- The iOS simulator cannot read render targets in a fragment function (Metal rejects the pipeline: "reading from a rendertarget is not supported"). The C ABI and Swift therefore refuse such a shader there up front: `w3d_shader_create_with_msl_fragment` returns `W3D_STATUS_UNSUPPORTED` and `Engine.makeShader(wgsl:mslFragment:name:)` throws `.unsupported`, before the WGSL is validated and with nothing registered, as they do off Apple platforms and without the feature. Through the Rust API (`SceneClient::create_shader_with_msl_fragment`) the shader is registered, and the rejected pipeline is reported as a render error and its materials skipped. Programmable blending runs on Macs with Apple GPUs and on iPhones.
- On iOS the host enables passthrough shaders whenever Metal offers them, in builds with `experimental-metal`, so nothing needs configuring: register the shader with `Engine.makeShader(wgsl:mslFragment:name:)` in Swift (`w3d_shader_create_with_msl_fragment` in C) and use `BlendMode.programmable` (`W3D_BLEND_MODE_PROGRAMMABLE`).

### Cost

Measured with a scratch benchmark in plain wgpu (not through the engine): N layers covering a 1280x1280 `Rgba8Unorm` target, each blending a constant colour with what is behind it. "Programmable" reads `[[color(0)]]` in an MSL fragment function (difference blend); "copy + sample" is the alternative without framebuffer fetch, which copies the target into a texture before each layer and reads it with `textureLoad` (one render pass per layer; with MSAA the multisampled target is stored and loaded in every pass). Both produced identical pixels. Median of 200 frames after 20 warm-up frames, each frame waiting for the GPU, so the time includes the CPU-GPU round trip. On an iPhone 18 Pro (iOS 27.2.1, release build):

| MSAA | Layers | Fixed-function alpha | Programmable | Copy + sample per layer |
|---|---|---|---|---|
| 1x | 1 | 0.22 ms | 0.28 ms | 0.47 ms |
| 1x | 8 | 0.44 ms | 0.45 ms | 0.99 ms |
| 1x | 32 | 1.12 ms | 1.13 ms | 3.48 ms |
| 4x | 1 | 0.21 ms | 0.26 ms | 0.44 ms |
| 4x | 8 | 0.50 ms | 0.50 ms | 2.22 ms |
| 4x | 32 | 1.44 ms | 1.48 ms | 8.17 ms |

An Apple M5 Pro Mac (macOS 27.3) showed the same pattern (32 layers: 0.35, 0.34 and 1.74 ms at 1x; 0.57, 0.62 and 3.27 ms at 4x). Reading the target costs about as much as fixed-function blending, while copying it for every overlapping layer costs several times more, most with MSAA. A full-screen effect that needs the target only once (one copy, then a post-processing pass) was not measured, and the gap there would be much smaller. These are one short run per machine of a synthetic scene with trivial shaders and no thermal monitoring; measure your own scene before relying on the numbers.

The iOS demo draws a lens this way: rings that alternate between a difference blend with a gold colour and an inversion of whatever is behind them. On an iPhone 18 Pro (the lens in front of a box and the ground):

<img src="images/programmable-blending-iphone.png" width="240" alt="A disc of rings over a box and the ground; each ring's colour depends on what is behind it">

## Raw bind groups

When four read-only buffers are not enough (uniform buffers, textures of your own, write access), build `@group(2)` yourself. This is owner code (it uses the `Engine`'s device), not hook code, and `RawBindGroup::new` takes the raw wgpu objects:

```rust
use std::sync::Arc;
use engine_render::{wgpu, RawBindGroup};

fn add_raw_material(engine: &mut Engine, shader: ShaderHandle) -> Result<(), Box<dyn std::error::Error>> {
    let device = engine.device();
    let layout = Arc::new(device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("app group 2"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    }));
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("app uniforms"),
        size: 64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let group = Arc::new(device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("app group 2"),
        layout: &layout,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }],
    }));
    let material = Material::custom(shader).with_raw_bind_group(RawBindGroup::new(layout, group));
    engine.scene_mut().add_material(material)?;
    Ok(())
}
```

The layout is part of the pipeline layout, so the shader's `@group(2)` declarations must match it. Unlike storage buffers, a raw bind group cannot be checked against its shader before drawing (sizes, binding types, device: wgpu does not expose what a bind group holds). If a frame that draws it fails validation, `encode` returns `RenderError::Validation` with no command buffer, and every raw-bind-group material that frame drew is reported (`SceneError::InvalidMaterial`) and skipped until it changes (it is quarantined: wgpu cannot say which draw failed), so the next frame draws the rest.

A raw bind group is the one exception to the scene being CPU-only: it belongs to the device it was created on, and the scene keeps that device's objects alive until the material changes. After a device loss ([resource-lifecycle.md](resource-lifecycle.md#device-loss)) you must build new ones and assign them with `Scene::set_material`; `Engine::device_generation()` counts the recoveries (0 for the first device), so compare it with the generation you built them in. Until you do, the old layout is refused when the material's pipeline is made (`ShaderError::Device`) or, at the latest, when the frame is finished (one frame fails validation as above); the material is reported once and skipped, and the rest is drawn. `RawBindGroup`'s fields are private, so restricted hook code cannot take a wgpu object out of a material through `ctx.scene`. Write to your buffers through the engine's upload path when you run inside a host that gates queue access: hand the hooks an `ext` handle of the buffer (`engine.gpu().adopt_buffer(buffer.clone())`) and stage with `ctx.uploads.stage_buffer`; calling `queue.write_buffer` yourself is only appropriate when you own the queue, as with `Engine` on a desktop. A material uses either `buffers` or a raw bind group, not both.

## Frame hooks

`FrameHooks` run inside the frame's command encoder. Install them with `Engine::set_hooks(Box<dyn FrameHooks>)`, or pass them to `Renderer::encode`.

```rust
pub trait FrameHooks: Any {
    fn intermediate_format(&self) -> Option<wgpu::TextureFormat> { None }
    fn before_main_pass(&mut self, ctx: &mut FrameContext<'_>) {}
    fn after_main_pass(&mut self, ctx: &mut FrameContext<'_>) {}
    // Stages: see "Frame stages" below.
    fn stages(&mut self) -> FrameStages { FrameStages::NONE }
    fn encode_stage(&mut self, stage: FrameStage, ctx: &mut FrameContext<'_>) -> Result<(), String> { Ok(()) }
    fn frame_dropped(&mut self) {}
    fn device_lost(&mut self) {}
}
```

### Restricted by default

**A hook is given no wgpu object.** In wgpu 31 every wgpu object (a view, a bind group, an encoder, not only the device) leads back to its device and that device's queue in safe Rust, so a hook handed any of them could submit, write the queue or poll outside the frame, past a host's admission gate. `FrameContext` therefore hands out the opaque handles of `engine_render::ext` instead:

| Field / method | Type | What for |
|---|---|---|
| `gpu` | `ext::Gpu` | Creates resources: `create_shader` (WGSL, validated on the CPU first), `create_buffer`, `create_texture` (and `Texture::create_view`), `create_sampler`, `create_bind_group_layout`, `create_bind_group`, `create_render_pipeline`, `create_compute_pipeline`; reads `features()`, `limits()` and `generation()`. |
| `encoder` | `ext::Recorder` | Records into the frame's encoder (or a stage's): `render_pass(&ext::RenderPassDesc)`, `compute_pass(label)`, `copy_buffer_to_buffer`, `clear_buffer`, debug groups and markers. The passes set `ext` pipelines, bind groups, vertex and index buffers, viewport, scissor, blend constant and stencil reference, and draw or dispatch. |
| `uploads` | `ext::Staging` | Stages writes: `stage_buffer(buffer, offset, data)`, `stage_texture(&texture, region, bytes_per_row, data)`. It can only add writes: it cannot flush, discard, defer or take what the engine staged. |
| `output_view`, `scene_color` | `ext::TextureViewRef` | The final output and the main pass's colour target. |
| `frame_globals`, `frame_globals_layout` | `ext::BindGroupRef`, `ext::BindGroupLayoutRef` | The frame globals (`@group(0)` of every material), for application pipelines that read them. |
| `storage_buffer(h)`, `vertex_buffer(h)`, `texture_view(h)` | `ext::BufferRef`, `ext::TextureViewRef` | The GPU side of scene buffers, meshes and textures. |
| `output_format`, `width`, `height`, `scene_color_format`, `scene_color_generation`, `scene`, `time_seconds`, `frame_index` | plain data, `&Scene` | As before. `scene_color_generation` identifies the scene colour view: equal values mean the same view (see [Post-processing](#post-processing-with-a-fullscreen-pass)). |

Handles the hook creates are owned (`ext::Buffer`, `ext::Sampler`, `ext::RenderPipeline`, …; cloning one is cheap); engine resources are borrowed references (`ext::BufferRef`, …), made from a `&` of an owned handle with `into()`. `ext::BindEntry::buffer`, `texture_view` and `sampler` build bind group entries. None of them has a safe way to its wgpu object, and none is, or leads to, a device or a queue: a crate with `#![forbid(unsafe_code)]` cannot reach either through them, which compile-fail doctests check.

A hook that draws a full-screen triangle over the output with a uniform it updates every frame, without `unsafe`:

```rust
use engine_render::ext::{self, BindEntry};
use engine_render::{wgpu, FrameContext, FrameHooks, RenderError};

struct Tint {
    colour: [f32; 4],
    generation: Option<u64>,
    resources: Option<(ext::RenderPipeline, ext::Buffer, ext::BindGroup)>,
}

const TINT_WGSL: &str = "
    @group(0) @binding(0) var<uniform> colour: vec4<f32>;
    @vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
        let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
        return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    }
    @fragment fn fs_main() -> @location(0) vec4<f32> { return colour; }";

fn build(gpu: ext::Gpu<'_>, format: wgpu::TextureFormat)
    -> Result<(ext::RenderPipeline, ext::Buffer, ext::BindGroup), RenderError>
{
    let shader = gpu.create_shader("tint", TINT_WGSL)?;
    let pipeline = gpu.create_render_pipeline(&ext::RenderPipelineDesc {
        label: Some("tint"),
        layouts: None, // derived from the shader
        vertex: (&shader, "vs_main"),
        fragment: Some((&shader, "fs_main")),
        vertex_buffers: &[],
        targets: &[Some(wgpu::ColorTargetState {
            format,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        })],
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
    })?;
    let colour = gpu.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tint colour"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let group = gpu.create_bind_group(
        Some("tint"),
        &pipeline.bind_group_layout(0),
        &[BindEntry::buffer(0, &colour)],
    )?;
    Ok((pipeline, colour, group))
}

impl FrameHooks for Tint {
    fn after_main_pass(&mut self, ctx: &mut FrameContext<'_>) {
        // Resources belong to one device: make them again when the generation changes.
        if self.generation != Some(ctx.gpu.generation()) {
            self.generation = Some(ctx.gpu.generation());
            self.resources = build(ctx.gpu, ctx.output_format)
                .inspect_err(|error| eprintln!("tint: {error}"))
                .ok();
        }
        let Some((pipeline, colour, group)) = &self.resources else { return };
        let bytes: Vec<u8> = self.colour.iter().flat_map(|c| c.to_ne_bytes()).collect();
        if ctx.uploads.stage_buffer(colour, 0, &bytes).is_err() {
            return;
        }
        let mut pass = ctx.encoder.render_pass(&ext::RenderPassDesc {
            label: Some("tint"),
            color: &[Some(ext::ColorAttachment {
                view: ctx.output_view,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, 0..1);
    }
}
```

The pipeline is built for `ctx.output_format`; a hook whose output format can change keeps one per format, as `FullscreenPass` does.

**Refused operations.** Every handle carries the generation of the device it was made on, and `ctx.gpu.generation()` is the current one (unique in the process; it changes with every new device). A handle of an earlier device, kept across device loss, is refused instead of reaching wgpu as a device mismatch (which would be a device error, fatal to the Apple host):

- `Gpu::create_bind_group`, `create_render_pipeline` and `create_compute_pipeline` return `RenderError::Extension`; `FullscreenPass` and `ComputeTask` of an earlier device are refused the same way.
- `Staging::stage_buffer` and `stage_texture` return `RenderError::Extension` and stage nothing. So do writes the queue would reject: out of bounds, into a buffer without `COPY_DST`, or into a texture that is not a single-sampled 2D colour texture with `COPY_DST`; a texture region that is empty, outside the mip, or whose origin or size is not a multiple of the format's block (4×4 texels for BC, ETC2 and most ASTC formats), or rows or data too short for it. Buffer offsets and lengths that are not multiples of 4 are `RenderError::Unaligned` (kept for `take_error` like the others).
- A `Recorder` operation records nothing. Inside a pass, the refused operation ends the pass: the `ext::RenderPass` or `ext::ComputePass` records nothing more (`is_recording()` turns false), so no draw runs with half its state. A vertex or index buffer range outside the buffer ends the pass the same way, as do a vertex buffer without `VERTEX` or starting off a multiple of 4, an index buffer without `INDEX` or starting off a multiple of its index size, and a render pass of more than `ext::MAX_COLOR_ATTACHMENTS` colour attachments. An empty range (`n..n`, an empty mesh) is legal, as in wgpu. `copy_buffer_to_buffer` and `clear_buffer` are refused as wgpu would reject them: out of bounds, offsets or sizes off a multiple of 4, a copy onto its own source, a source without `COPY_SRC` or a destination without `COPY_DST`. Not checked: draw ranges against the bound buffers, a vertex slot against `max_vertex_buffers`, and the WebGL-only rule on copies involving index buffers.
- Refusals are kept: `Recorder::take_error` and `Staging::take_error` return the first one since the last call (with a count of the rest). What the hook does not take, the renderer reports through `Renderer::take_errors` (`Engine::take_errors`) after the hook returns, and the frame is still produced.

Invalid descriptors that are not about generations (a usage combination or a format the device does not allow) are still device errors: restricted is not a sandbox. A restricted hook can also panic or spend a lot of GPU time. What it cannot do is reach the engine's device or queue. It can still make a Metal command queue or a wgpu device of its own and wrap that device's objects with the safe `Gpu::adopt_*` (a device mismatch, a device error); the host does not police queues it does not own.

**Not in the restricted API yet:** render bundles, indirect draws, query sets and timestamps, buffer mapping and readback, texture copies, mesh and ray-tracing pipelines, and immediates. Code that needs them takes the trusted tier below.

### Rules

- **Writes go through `ctx.uploads`**, never the queue. They are performed before the frame's command buffers execute.
- **Create GPU objects lazily from `ctx.gpu`** on first use (as the example does), and create them again when `ctx.gpu.generation()` changes. `FullscreenPass::generation`, `ComputeTask::generation` and every handle's `generation()` say which device they belong to. Code that prepares resources for its hooks outside a frame uses `Engine::gpu()` (or `Renderer::gpu()`), whose generation the hooks share until the next device recovery.
- **Hook state is invisible to the scene.** Changing it does not bump the scene revision. In on-demand mode, call `engine.request_frame()` after changing state a hook depends on, or change it through `Engine::hooks_mut`, which requests the frame itself.
- **Installed hooks stay reachable by their type.** `FrameHooks` requires `Any`, so `Engine::hooks::<T>()` and `Engine::hooks_mut::<T>()` return the installed hooks if they are a `T` (otherwise `None`), and `Engine::take_hooks()` removes them and installs `NoHooks`. There is no need to share state through `Rc`/`Cell`:

  ```rust
  struct Toggles {
      enabled: bool,
  }
  impl FrameHooks for Toggles {}

  fn toggle(engine: &mut Engine) {
      engine.set_hooks(Box::new(Toggles { enabled: true }));
      if let Some(hooks) = engine.hooks_mut::<Toggles>() {
          hooks.enabled = false; // also requests a frame
      }
      assert!(engine.hooks::<Toggles>().is_some_and(|h| !h.enabled));
  }
  ```

- **Device loss** drops the renderer's GPU objects but not yours; objects owned by hooks must be recreated by the application (compare generations as above).

### Trusted hooks: raw wgpu with `unsafe`

When the restricted API lacks something, `unsafe { ctx.trusted() }` returns a `TrustedFrame`: the `wgpu::Device`, the frame's `wgpu::CommandEncoder` and `UploadQueue`, the output and scene colour views, the frame globals and their layout, and raw `storage_buffer`, `texture_view` and `vertex_buffer`. An `ext` handle's wgpu object is `unsafe { handle.as_raw() }`, and `ctx.gpu.adopt_buffer(raw)` (also `adopt_texture_view`, `adopt_bind_group`, `adopt_bind_group_layout`) wraps a raw object into a handle of the current generation, so trusted and restricted code can share resources.

```rust
struct Scratch {
    buffer: Option<ext::Buffer>,
}

impl FrameHooks for Scratch {
    fn before_main_pass(&mut self, ctx: &mut FrameContext<'_>) {
        let gpu = ctx.gpu;
        // SAFETY: creates a buffer and encodes into the frame's encoder only; never submits,
        // presents, writes the queue, polls, waits or maps, and keeps no wgpu object past the
        // call (the buffer is kept as an `ext::Buffer`).
        let frame = unsafe { ctx.trusted() };
        let buffer = self.buffer.get_or_insert_with(|| {
            gpu.adopt_buffer(frame.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scratch"),
                size: 256,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }))
        });
        // SAFETY: as above.
        frame.encoder.clear_buffer(unsafe { buffer.as_raw() }, 0, None);
    }
}
```

The contract (the `# Safety` section of `FrameContext::trusted`): with the objects, and with anything reached from them (`as_core`, `get_queue`, `as_hal`), only create and drop resources, encode into the encoder and stage writes in the upload queue; never submit, present, write the queue, poll, wait or map, during the call or later; keep no queue. The device (a clone, as `Renderer` keeps) and resources made on it may be kept past the call, to be used under the same contract in later hook calls only, and never after `FrameHooks::device_lost` or a change of `ctx.gpu.generation()`. **The host cannot check it.** A host's unsafe code (the Apple host's admission gate, its ledger, its `ManuallyDrop` device) relies on it, and work a trusted hook submits by itself is outside every guarantee the host makes ([extension tiers](architecture.md#extension-tiers)). `unsafe` is the opt-in on purpose: it is visible to `grep` and `cargo geiger`, and a crate with `#![forbid(unsafe_code)]` cannot take it. In this repository only the Apple host's `ScenePainter` and `NativeMetalHooks` (and tests of the trusted path) call `trusted()`; the `custom-shader` example needs no `unsafe`.

### Frame stages

`before_main_pass` and `after_main_pass` record into the frame's one command encoder. Some work cannot share an encoder with wgpu's own commands: wgpu forbids raw (`as_hal_mut`) encoding on an encoder that wgpu calls have recorded into (raw encoding is trusted code: it needs the encoder of `unsafe { ctx.trusted() }`). For that, hooks name *stages* (`FrameStage::BeforeMainPass`, `AfterMainPass`, `AfterFrame`) in `stages()`, and `encode_stage` records each into an encoder of its own:

| Stage | Runs | Scene colour |
|---|---|---|
| `BeforeMainPass` | after `before_main_pass`, before the main pass | undefined (the main pass clears it) |
| `AfterMainPass` | after the main pass and its MSAA resolve, before `after_main_pass` | the scene |
| `AfterFrame` | after everything else | the scene; the output holds the frame |

A frame with stages is several command buffers: the work before a stage, the stage, and the work after it, in that order (`AfterFrame` has nothing after it). `Renderer::encode_frame` returns them as `EncodedFrames`, to be submitted in one `queue.submit`; `Engine` and the iOS host do so. `Renderer::encode` still returns one buffer and refuses hooks with stages (`RenderError::Hook`).

If `encode_stage` returns an error the whole frame is dropped (nothing it recorded is submitted) and `encode_frame` returns `RenderError::Hook`. The iOS host then removes the hooks and queues the error. `frame_dropped` tells hooks that the frame they last encoded will never run (the iOS host drops frames it cannot admit), and `device_lost` that their GPU objects are gone.

On iOS, Rust hooks of any kind are installed with `SceneClient::set_frame_hooks(Some(Box::new(hooks)))` and run on the render thread; they must be `Send`.

## Experimental: native Metal passes

On Apple platforms a frame stage can be encoded with Metal directly, for work wgpu does not expose: tile shaders and imageblocks, Metal-only formats or encoder state, or an existing Metal renderer. The engine creates the stage's command buffer and every encoder, hands the encoders to the application, ends them and submits the buffer with the rest of the frame. The application never sees the command buffer, the command queue or the drawable.

**This is experimental and unsafe.** The API is outside the semver guarantees and needs the `experimental-metal` feature of `engine-ios` ([experimental features](getting-started.md#experimental-features)); the C ABI and the Swift package have it by default. Frame stages themselves (above) need no feature.

In Rust (`engine-ios`), implement the `unsafe` trait `NativeMetal` and install it wrapped in `NativeMetalHooks`:

```rust
use engine_ios::{NativeDevice, NativeMetal, NativeMetalHooks, NativePass};
use engine_render::{FrameStage, FrameStages};

struct Overlay { /* pipeline states built in device_ready */ }

// SAFETY: encodes only into the encoders `NativePass` returns, keeps nothing beyond the call,
// never reaches a command buffer, queue or drawable, and never blocks.
unsafe impl NativeMetal for Overlay {
    fn stages(&mut self) -> FrameStages { FrameStages::NONE.with(FrameStage::AfterMainPass) }
    fn device_ready(&mut self, device: &NativeDevice<'_>) { /* build pipelines on device.device */ }
    fn device_lost(&mut self) { /* drop them */ }
    fn encode(&mut self, stage: FrameStage, pass: &mut NativePass<'_>) -> Result<(), String> {
        // pass.info() has the size, time and matrices; pass.scene_color() and pass.output()
        // the textures. let encoder = pass.render(&descriptor).ok_or("no encoder")?; ...
        Ok(())
    }
}

client.set_frame_hooks(Some(Box::new(NativeMetalHooks::new(Overlay { /* ... */ }))));
```

In Swift, conform to `NativeMetalHooks` and call `Engine.setNativeHooks(_:)` (`nil` removes them). In C, fill a `W3DNativeHooks` table and call `w3d_engine_set_native_hooks`; encoders come from `w3d_native_pass_render_encoder`, `w3d_native_pass_compute_encoder` and `w3d_native_pass_blit_encoder`.

```swift
final class Overlay: NativeMetalHooks, @unchecked Sendable {
    private var pipeline: MTLRenderPipelineState?   // render thread only

    func stages() -> NativeStages { .afterFrame }

    func deviceReady(_ info: NativeDeviceInfo) {
        // Compile the MSL and build `pipeline` for info.outputFormat here, never in encode.
    }

    func encode(_ frame: NativeFrameInfo, pass: NativePass) -> Bool {
        guard let pipeline else { return true }
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = frame.output
        descriptor.colorAttachments[0].loadAction = .load
        descriptor.colorAttachments[0].storeAction = .store
        guard let encoder = pass.renderEncoder(descriptor: descriptor) else { return false }
        encoder.setRenderPipelineState(pipeline)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        return true   // the engine ends the encoder
    }
}

try engine.setNativeHooks(Overlay())
```

The calls:

- `stages`, `encode` and `frame_dropped` (`frameDropped`) run on the render thread, never on the main thread, while a frame is encoded.
- `device_ready` (`deviceReady`) gives the `MTLDevice`, the pixel formats of the scene colour and output textures (on the iOS host the output is `BGRA8Unorm_sRGB`: write linear colour and the hardware encodes), and the device's capabilities: the highest Apple GPU family, and whether tile shaders and imageblocks are available (Apple GPU family 4 or later, not the simulator). It is called again when the device or a format changes, after `device_lost` (`deviceLost`) if the device changed. Build pipeline states here.
- `encode` gets the stage, the size, the time and frame index, the camera's view and projection matrices, the scene colour and output textures (valid for that call), and a `NativePass` that hands out render, compute and blit encoders on the stage's command buffer. Asking for an encoder ends the previous one; the engine ends the last. Returning an error (`false`) drops the frame, removes the hooks and queues the error. A stage that fails or panics with an encoder open has it ended by the engine (a panic is caught by the render thread and poisons the host, as for any painter panic); the pass is lent for the stage only, and taken back also on unwind.
- Native stages are trusted code, like hooks that call `trusted()` (`NativeMetal` is an `unsafe trait`, and `NativeMetalHooks` calls `trusted()` for it): the `MTLDevice` they are given can make a command queue of its own, which the host cannot stop, and work submitted that way is outside its guarantees ([extension tiers](architecture.md#extension-tiers)). C and Swift have no restricted hook; an application that installs no native hooks stays restricted.

The contract, which nothing but the last point can check:

- Encode only into the encoders the pass returns; never end them, and keep no encoder, texture or pass beyond the call.
- Never commit, enqueue, present or wait, never add completion or scheduled handlers, and make no command queue of your own. The host proves that every command buffer it committed has finished before it frees a surface, and holds GPU work back while the app is in the background ([resource-lifecycle.md](resource-lifecycle.md#apple-surface-lifecycle)); work outside its command buffers escapes both.
- Do not block: no waiting for the GPU or the main thread.
- After each stage the engine checks that its command buffer was neither enqueued nor committed, and drops the frame and removes the hooks if it was.

Each stage adds command buffers to the frame, which count against the host's in-flight records. On an iPhone 18 Pro the demo's scene commits 8 Metal command buffers per frame, 10 with one `AfterFrame` stage, and 13 with an `AfterMainPass` and an `AfterFrame` stage. The iOS demo draws a ring this way in `AfterFrame` and a tile-shader effect in `AfterMainPass` (`examples/ios-demo/Sources/NativeOverlay.swift`).

### Cost of stages

Measured with a scratch benchmark (not in the repository) on a headless engine: 1206 x 2622, 4x MSAA, five modes interleaved frame by frame, 200 frames each after 30 warm-up rounds, each frame waiting for the GPU (so the time includes the CPU-GPU round trip). Median frame time; on an iPhone 18 Pro (iOS 27.2.1, release build) two runs, both shown:

| Mode | 1 node | 1 000 nodes |
|---|---|---|
| No stages (one command buffer) | 0.368 / 0.458 ms | 0.992 / 0.951 ms |
| `AfterFrame`, no encoder | 0.371 / 0.433 ms | 1.033 / 0.981 ms |
| All three stages, no encoder | 0.377 / 0.449 ms | 1.064 / 0.998 ms |
| All three stages, one load/store render pass each | 0.429 / 0.500 ms | 1.037 / 0.984 ms |
| `AfterMainPass`, full-screen tile kernel (16 x 16 tile average) | 0.837 / 1.025 ms | 1.353 / 1.300 ms |

On an Apple M5 Pro Mac (macOS 27.3, one run) the same modes took 0.200, 0.203, 0.227, 0.246 and 0.363 ms with 1 node, and 0.494, 0.496, 0.512, 0.529 and 0.660 ms with 1 000 nodes. CPU encode and submit together stayed under 0.1 ms in every mode on both machines.

The stages themselves (the extra command buffers) cost a few hundredths of a millisecond, about as much as the difference between two runs. What a stage encodes is what costs: a render pass that loads and stores the full-screen attachment, or the tile kernel's work. These runs used the headless engine, so they do not include the iOS host's per-command-buffer bookkeeping (one observer record and one completion handler per buffer); the host's continuous run with two stages (13 command buffers per frame) held 119.99 fps on the same iPhone, but its time per buffer was not measured. Short runs without thermal monitoring; measure your own scene.

### Tile shaders and imageblocks

Apple GPUs render in tiles held in on-chip memory. A *tile shader* is a compute kernel dispatched inside a render pass (`dispatchThreadsPerTile`): it runs once per tile, between draws, with the tile's pixels in that memory and threadgroup memory shared by the tile's threads. An *imageblock* is that per-pixel tile memory as shaders see it: implicitly the colour attachments, or explicitly a struct of the application's own that exists only in tile memory, never in a texture. Both avoid writing intermediate results to memory and reading them back.

The engine's own passes do not use them, but a native stage can: its render pass is the application's, so it sets the tile size, the imageblock sample length and the threadgroup memory on the descriptor. `NativeMetalCaps::tile_shaders` (`NativeDeviceInfo.tileShaders`, `W3DNativeDeviceInfo.tile_shaders`) tells whether the GPU has them: Apple GPU family 4 or later (every Apple-silicon Mac and every iPhone since the A11), never the simulator or a Mac with an Intel or AMD GPU. Build the pipelines only then, and leave the stage out otherwise.

The iOS demo pixelates a disc of the scene in `AfterMainPass`. A tile kernel reads each 16 x 16 tile of the scene colour from the implicit imageblock, sums it in threadgroup memory and writes the average back:

<img src="images/tile-mosaic-iphone.png" width="320" alt="A scene in which a disc over a box and a ripple surface is drawn in 16-pixel blocks">

```metal
struct Pixel {
    half4 color [[color(0)]];                       // the colour attachment
};

kernel void mosaic(imageblock<Pixel, imageblock_layout_implicit> pixels,
                   constant float4& disc [[buffer(0)]],
                   threadgroup float4* sums [[threadgroup(0)]],
                   ushort2 lid [[thread_position_in_threadgroup]],
                   ushort2 size [[threads_per_threadgroup]],
                   uint2 tile [[threadgroup_position_in_grid]]) {
    float2 center = (float2(tile) + 0.5) * float2(size);
    if (distance(center, disc.xy) > disc.z) { return; } // the whole tile returns together
    uint index = lid.y * size.x + lid.x;
    uint count = size.x * size.y;
    Pixel pixel = pixels.read(lid);
    sums[index] = float4(pixel.color);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = count / 2; stride > 0; stride /= 2) {
        if (index < stride) { sums[index] += sums[index + stride]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    pixel.color = half4(sums[0] / float(count));
    pixels.write(pixel, lid);
}
```

```swift
// deviceReady, when info.tileShaders:
let tile = MTLTileRenderPipelineDescriptor()
tile.tileFunction = library.makeFunction(name: "mosaic")!
tile.colorAttachments[0].pixelFormat = info.sceneColorFormat
tile.threadgroupSizeMatchesTileSize = true
mosaic = try info.device.makeRenderPipelineState(tileDescriptor: tile, options: [], reflection: nil)

// encode, in the .afterMainPass stage:
let descriptor = MTLRenderPassDescriptor()
descriptor.colorAttachments[0].texture = frame.sceneColor
descriptor.colorAttachments[0].loadAction = .load
descriptor.colorAttachments[0].storeAction = .store
descriptor.tileWidth = 16
descriptor.tileHeight = 16
descriptor.threadgroupMemoryLength = 16 * 16 * MemoryLayout<SIMD4<Float>>.size
guard let encoder = pass.renderEncoder(descriptor: descriptor) else { return false }
encoder.setRenderPipelineState(mosaic)
encoder.setTileBytes(&disc, length: MemoryLayout<SIMD4<Float>>.size, index: 0)
encoder.setThreadgroupMemoryLength(16 * 16 * MemoryLayout<SIMD4<Float>>.size, offset: 0, index: 0)
encoder.dispatchThreadsPerTile(MTLSize(width: 16, height: 16, depth: 1))
```

An explicit imageblock holds data of the application's own. Its members cannot be colour attachments, and fragment functions that read or write it need a raster order group on each member. Fragment functions take and return it with `[[imageblock_data]]`, tile kernels see it as `imageblock<T>` (`blocks.data(lid)` points to a pixel's value), and the pass needs `imageblockSampleLength` of at least the largest `imageblockSampleLength` of its pipeline states. A typical pass clears the block with a tile kernel, accumulates into it with several draws, reduces or sorts it with another tile kernel, and resolves it into the colour attachment with a last fullscreen draw. `crates/engine-ios/tests/metal_tile.rs` does exactly that and checks the pixels:

```metal
struct Block {
    float weight [[raster_order_group(0)]];        // tile memory only
};
struct BlockOut {
    Block block [[imageblock_data]];
};

fragment BlockOut accumulate(Vertex in [[stage_in]], Block block [[imageblock_data]],
                             constant float& weight [[buffer(0)]]) { /* block.weight += ... */ }
kernel void average(imageblock<Block> blocks, threadgroup float* sums [[threadgroup(0)]],
                    ushort2 lid [[thread_position_in_threadgroup]],
                    ushort2 size [[threads_per_threadgroup]]) { /* blocks.data(lid)->weight = ... */ }
fragment half4 resolve(Block block [[imageblock_data]]) { return half4(half3(block.weight), 1.0h); }
```

Notes:

- The pass is single-sampled: the scene colour is the main pass's resolve target. Tile work over the multisampled attachment would need the engine's main pass itself, which this hook cannot reach.
- The scene colour and output pixel formats are given in `device_ready`; tile pipelines must match the pass's attachments.
- On the simulator, compile no tile functions: they are not supported there.
- A full-screen tile kernel averaging every 16 x 16 tile added about 0.35 to 0.6 ms per frame on an iPhone 18 Pro and about 0.16 ms on an M5 Pro Mac ([cost of stages](#cost-of-stages)). The demo's disc covers far less of the screen.

## Post-processing with a fullscreen pass

If `intermediate_format` returns `Some(format)`, the main pass renders (and resolves MSAA) into an engine-owned single-sampled intermediate texture of that format, exposed as `ctx.scene_color`. The hook's `after_main_pass` is then responsible for writing `ctx.output_view`: if it does not, the target is left unwritten. Use a linear, filterable, MSAA-resolvable format such as `Rgba16Float`.

`FullscreenPass` draws one triangle over the target with your fragment shader. Before your source, the pass prepends `FULLSCREEN_VERTEX_WGSL` (the vertex entry point `vs_fullscreen` and the input struct `FullscreenVertex { position, uv }`, with `uv` in 0..1 and its origin at the top-left) and `FULLSCREEN_OUTPUT_WGSL` (the output helpers below).

```rust
use engine_render::ext::{self, BindEntry};
use engine_render::{wgpu, FrameContext, FrameHooks, FullscreenPass, FullscreenPassDesc};

#[derive(Default)]
struct Invert {
    pass: Option<FullscreenPass>,
    sampler: Option<ext::Sampler>,
}

impl FrameHooks for Invert {
    fn intermediate_format(&self) -> Option<wgpu::TextureFormat> {
        Some(wgpu::TextureFormat::Rgba16Float)
    }

    fn after_main_pass(&mut self, ctx: &mut FrameContext<'_>) {
        // A pass and a sampler belong to one device: start again after device loss.
        if self.pass.as_ref().is_some_and(|pass| pass.generation() != ctx.gpu.generation()) {
            *self = Self::default();
        }
        if self.pass.is_none() {
            let desc = FullscreenPassDesc {
                label: "invert",
                fragment_wgsl: "
                    @group(0) @binding(0) var scene_color: texture_2d<f32>;
                    @group(0) @binding(1) var scene_sampler: sampler;
                    @fragment
                    fn fs_main(v: FullscreenVertex) -> @location(0) vec4<f32> {
                        let c = textureSample(scene_color, scene_sampler, v.uv);
                        return fullscreen_output(vec4<f32>(1.0 - c.rgb, 1.0));
                    }",
                fragment_entry: None,
                format: ctx.output_format,
                blend: None,
                bind_group_layouts: None,
            };
            self.pass = FullscreenPass::new(ctx.gpu, &desc).ok();
        }
        let Some(pass) = &mut self.pass else { return };
        let Some(layout) = pass.bind_group_layout(0) else { return };
        let sampler = self
            .sampler
            .get_or_insert_with(|| ctx.gpu.create_sampler(&wgpu::SamplerDescriptor::default()));
        // Re-created only when the scene colour view changes.
        let group = pass.bind_group(ctx.scene_color_generation, |_| {
            ctx.gpu.create_bind_group(
                Some("invert"),
                &layout,
                &[
                    BindEntry::texture_view(0, ctx.scene_color),
                    BindEntry::sampler(1, sampler),
                ],
            )
        });
        let drawn = group.and_then(|group| pass.draw_to_output(ctx, &[(&group).into()], None));
        if let Err(error) = drawn {
            eprintln!("invert pass failed: {error}");
        }
    }
}

engine.set_hooks(Box::new(Invert::default()));
```

**The pass owns sRGB output encoding.** The built-in material shaders call `encode_output`, which reads a frame-globals flag. A `FullscreenPass` has its own mechanism: it defines `const FULLSCREEN_ENCODE_SRGB: bool` per target format and provides `fullscreen_output(color: vec4<f32>) -> vec4<f32>` (and `fullscreen_linear_to_srgb`). The constant is `true` for `Rgba8Unorm`, `Bgra8Unorm` and `Rgb10a2Unorm` targets (the same rule as the built-in shaders, `engine_render::needs_manual_srgb`) and `false` for sRGB and float targets. A fragment shader that returns `fullscreen_output(linear_colour)` writes correct colours to every target, and the pass keeps one pipeline per output format, created the first time it draws into that format. The application generates no shader variants and does not rebuild the pass when the output format changes. A shader that returns its colour without `fullscreen_output` writes it unchanged, which is correct only for targets that need no encoding (sRGB or float formats). The scene colour read from the intermediate texture is linear. When the renderer's tone mapping is on (`RenderSettings::tone_mapping`) and the hooks request no intermediate format, `ctx.scene_color` is the renderer's `Rgba16Float` scene colour and the output already holds the tone-mapped image when `after_main_pass` runs. Hooks that do request an intermediate format own the output and get no tone mapping from the renderer; `engine_render::TONE_MAPPING_WGSL` provides the renderer's curves (`tone_map(color, tone_operator)` with `ToneMapping::wgsl_operator`) for their own pass.

**Bind groups.** `FullscreenPass::bind_group(key, create)` caches one bind group under a `u64` key and calls `create` (which receives the pass and returns a `Result<ext::BindGroup, E>`) only when the key differs from the cached one; an error is returned and caches nothing. It returns the group (an `ext::BindGroup`, cheap to clone); pass it to `draw` as `&[(&group).into()]`. `bind_groups_created()` counts the creations. `FrameContext::scene_color_generation` is the key for groups that bind `ctx.scene_color`: it changes whenever the engine re-creates the intermediate texture (first use, resize, change of intermediate format or sample count, `Renderer::trim`, device loss), and it never repeats for a different view. When `intermediate_format` returns `None` the main pass renders straight into the caller's target, whose view the renderer cannot track (a surface hands out a new texture every frame), so the generation changes on every such frame and a cached group is re-created each time. A hook that wants a stable key should use an intermediate format.

**Drawing.** `FullscreenPass::draw_to_output(ctx, groups, clear)` draws into `ctx.output_view` in `ctx.output_format`. For another target use `draw(gpu, &mut recorder, view, format, groups, clear)` with an `ext::TextureViewRef` (for example `(&texture_view).into()` of a texture the hook made) whose `format` is the target's format; `clear` is `Some(colour)` to clear first and `None` to load. Both return `Result<(), RenderError>`: a pipeline the device rejects for a format is reported there (`RenderError::Shader`), and not retried; a pass, target or bind group of an earlier device is refused (`RenderError::Extension`) and nothing is recorded. `prepare(gpu, format)` creates a format's pipeline ahead of time and `formats()` lists the formats that have one (the raw pipelines are not handed out). `bind_group_layout(index)` returns an `ext::BindGroupLayout`, `None` past the last group.

**Layouts.** With `bind_group_layouts: None`, the pass derives the layouts from the fragment shader (fragment visibility; a float texture that is sampled with a sampler is filterable, one that is only loaded is not). Derivation does not support storage textures or external textures: pass explicit layouts in `FullscreenPassDesc::bind_group_layouts` for those (for example one that includes `FrameContext::frame_globals_layout`).

`FullscreenPass::new(gpu, &desc)` validates the WGSL on the CPU and returns `RenderError::Shader` for invalid shaders or pipelines the device rejects for `desc.format` (and `RenderError::Extension` for layouts of an earlier device). A pass belongs to the device generation it was created with (`FullscreenPass::generation`); create a new one when `ctx.gpu.generation()` differs, as above.

## Compute tasks

`ComputeTask::new(gpu, label, wgsl, entry_point, None)` validates the WGSL and creates a compute pipeline (`None` derives the bind group layouts from the shader; `Some(&[layout_ref, ..])` gives them), returning `RenderError::Shader` if either fails. `bind_group_layout(index)` returns an `ext::BindGroupLayout`, and `dispatch(&mut ctx.encoder, &[(&group).into()], [x, y, z])` records one compute pass; a task or group of an earlier device records nothing and leaves a `RenderError::Extension` in the recorder. Like a `FullscreenPass`, a task belongs to one device generation (`ComputeTask::generation`).

Dispatching from `before_main_pass` puts the work in the same encoder, ahead of the main pass, so the main pass sees the results. This is the pattern of the example:

```rust
fn before_main_pass(&mut self, ctx: &mut FrameContext<'_>) {
    let (Some(task), Some(table), Some(lift)) = (
        &self.compute,
        ctx.storage_buffer(self.table), // BufferHandle -> ext::BufferRef
        ctx.storage_buffer(self.lift),
    ) else {
        return;
    };
    let group = match ctx.gpu.create_bind_group(
        Some("lift"),
        &task.bind_group_layout(0),
        &[BindEntry::buffer(0, table), BindEntry::buffer(1, lift)],
    ) {
        Ok(group) => group,
        Err(error) => return eprintln!("lift bind group: {error}"),
    };
    let tiles: u32 = 64; // one invocation per tile, 64 per workgroup (the example: TILES * TILES)
    task.dispatch(&mut ctx.encoder, &[(&group).into()], [tiles.div_ceil(64), 1, 1]);
}
```

Compute requires a device with compute support; `GpuContext::capabilities().compute` reports it.

## Walkthrough: the custom-shader example

`examples/custom-shader` combines every mechanism above. Run it with `cargo run -p engine-examples --bin custom-shader`; `V` toggles post-processing, `C` the compute pass, `+`/`-` the wave amplitude. The files:

| File | Role |
|---|---|
| [`scene.rs`](../examples/custom-shader/scene.rs) | Builds the scene, the hooks and the per-frame updates. |
| [`field.wgsl`](../examples/custom-shader/field.wgsl) | The material: vertex and fragment stages. |
| [`lift.wgsl`](../examples/custom-shader/lift.wgsl) | The compute shader. |
| [`grade.wgsl`](../examples/custom-shader/grade.wgsl) | The post-processing fragment shader. |

![custom shader](images/custom-shader.png)

1. **Application WGSL.** The scene registers `field.wgsl` after the prelude: `scene.add_shader("field", &format!("{SHADER_PRELUDE}\n{FIELD_WGSL}"))`. The material is `Material::custom(shader).with_buffer(table).with_buffer(lift).double_sided()`. The engine knows nothing about waves or fields.
2. **Custom vertex attributes.** The tiled mesh (8x8 flat tiles, 16x16 quads each) is built with `MeshBuilder` and two `.custom(...)` streams: `field` (`Float32x2`, location 5, the position inside the tile) and `tile` (`Uint32`, location 6, the tile index). The vertex shader declares `@location(5) field: vec2<f32>` and `@location(6) tile: u32`.
3. **Application storage buffer.** The displacement table (time, wave directions, amplitudes and wavelengths, colour ramp) is a `Pod` struct mirrored in WGSL. Every frame, `update` calls `scene.update_buffer(table, 0, bytes_of(&table))`. The vertex shader reads it at `@group(2) @binding(0)` and displaces each vertex by the sum of the waves, deriving the normal analytically.
4. **Compute pass.** `lift.wgsl` runs as a `ComputeTask` in `before_main_pass`. It reads the table and writes a second storage buffer (`@group(2) @binding(1)` in the material, one `vec4` per tile: lift and glow). The vertex shader reads it through the `tile` attribute, so the same frame's draw uses the compute result.
5. **Post-processing.** `grade.wgsl` (colour grading and a vignette) runs as a `FullscreenPass` in `after_main_pass`. While post-processing is on, `intermediate_format` returns `Rgba16Float`, and the main pass renders into that engine-owned intermediate. The shader returns `fullscreen_output(...)`, so the pass handles the sRGB encoding for whatever output format it draws into; its bind group is cached under `ctx.scene_color_generation`.

The hooks (`FieldHooks`) own their toggles. The key handlers change them through `engine.hooks_mut::<FieldHooks>()`, which also requests the frame that shows the change. The hooks create the compute task, the fullscreen pass and the sampler lazily from `ctx.gpu`, re-create them when `ctx.gpu.generation()` changes, and fall back to doing nothing (after printing one error) if creation fails. They are restricted code: the example uses only `engine_render::ext` and contains no `unsafe`.
