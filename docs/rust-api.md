# Rust API tour

A guided tour of the main types of `engine-core` and `engine-render`. It is not a reference: run `cargo doc --workspace --no-deps --open` for that. All snippets assume

```rust
use engine_render::prelude::*;
```

which brings in the common types of both crates, `glam` math types (`Vec3`, `Mat4`, ...) and `primitives`. Types outside the prelude are named with their path. Snippets that use `?` return `Result<(), Box<dyn std::error::Error>>`; the engine's own error types are covered at the end.

## Engine

`Engine` owns everything needed to draw: GPU context, renderer, scene, upload queue, frame scheduler, and a surface or an internal offscreen target.

```rust
// Headless: renders into an internal offscreen target.
let mut engine = Engine::new_headless(&GpuConfig::default(), EngineConfig::default())?;

// Windowed: any window type that implements the raw-window-handle traits,
// for example Arc<winit::window::Window>.
let mut engine = Engine::with_surface(window, (width, height), &GpuConfig::default(), EngineConfig::default())?;
```

`EngineConfig` holds `RenderSettings` (MSAA sample count, default 4; depth format, default `Depth32Float`; frustum culling, default on; tone mapping, default off), the `RenderMode`, `FramePacing`, the headless target size and format (default 640x480 `Rgba8UnormSrgb`) and `SurfaceConfig` (present mode, sRGB preference, frame latency). `GpuConfig` selects backends, power preference, limits and required features. The defaults use the primary backends and downlevel limits (portable across mobile and desktop GPUs).

The main loop methods are `resize(w, h)`, `render_frame(now)`, `needs_frame()`, `request_frame()`, `pause()`/`resume()`, `scene()`/`scene_mut()`, `take_errors()`, `recover_device()` and `replace_surface(surface)`. `now` is a monotonic `Duration`; when `render_frame` actually renders, it also becomes the scene time that shaders see.

Read-only state: `config()` returns the `EngineConfig` as changed by `set_render_mode` and `set_pacing` (its `render.sample_count` is the requested count), `render_mode()` the current mode, and `sample_count()` the MSAA sample count frames are rendered with. The count is resolved against the device when the engine is created, so it is known before the first frame and is never 0; it can change after `replace_surface`, `set_hooks` (a different intermediate format) or `recover_device`. Which optional features the last frame ran, against those requested, is `effective_features()` ([requested and effective features](#requested-and-effective-features)). The scene time is `time()` (seconds) and `set_time(seconds)`; see [Offscreen rendering](#offscreen-rendering).

Engines are built from a context when you need to create the device yourself: `Engine::from_context`, `GpuContext::from_parts`.

## Scene and handles

A `Scene` is a plain-data description of what to draw. It is device-free and `Send`, so you can build it on a worker thread and hand it over. `Scene::new()` contains the two built-in shaders, a default camera at the origin, default lights and a dark clear colour.

Resources are added with `add_*` and return handles: `MeshHandle`, `TextureHandle`, `ShaderHandle`, `BufferHandle`, `MaterialHandle`, `NodeHandle`. Handles are `Copy`, hashable and generational:

```rust
let mesh = scene.add_mesh(primitives::cube(1.0))?;
let material = scene.add_material(Material::lit(Color::WHITE))?;
let node = scene.add_node(Node::new(mesh, material));

scene.remove_mesh(mesh)?;
// The handle is stale now: lookups return None, mutations return an error.
assert!(scene.mesh_info(mesh).is_none());
assert!(scene.remove_mesh(mesh).is_err()); // SceneError::StaleHandle
// The node still exists but is skipped when drawing, because its mesh is gone.
assert!(scene.node(node).is_some());
```

Within its scene, a stale handle never panics and never aliases a different resource. Handles can be converted to and from `u64` (`to_bits`, `from_bits`, never 0 for a live handle) for foreign interfaces. Details: [resource-lifecycle.md](resource-lifecycle.md).

Handles are scene-local. Every scene numbers its slots from the same start, so a handle of one scene used with another is not detected: it can name a different, live resource there rather than fail with `StaleHandle`. With several scenes, keep each handle with its scene, or carry it as a `Scoped<H>`, which remembers the scene that issued it:

```rust
use engine_render::{Material, Scene, SceneError};
use engine_render::engine_core::Color;

let (mut a, b) = (Scene::new(), Scene::new());
let red = a.add_material(Material::unlit(Color::RED))?;
let scoped = a.scoped(red);
assert_eq!(a.resolve(scoped), Ok(red));
assert_eq!(b.resolve(scoped), Err(SceneError::ForeignHandle));
```

`Scene::resolve` checks only the scene; whether the handle is still live is checked by the call it is then given to.

Mutations bump `Scene::revision()`, which drives on-demand rendering. The setters compare the new value with the current one: an equal value changes nothing and does not bump the revision, and they return whether anything changed. This holds for `set_camera`, `set_ambient`, `set_directional`, `set_clear_color`, `set_retention`, `set_node`, `set_node_transform`, `set_node_tint`, `set_node_visible`, `set_node_mesh`, `set_node_material`, `set_node_instances`, `set_material`, `set_material_color`, `set_material_params`, `set_material_texture`, `set_material_render_state`, `update_buffer` and `update_mesh_vertices`, so code that runs every tick can call them without defeating on-demand mode. The `*_mut` accessors (`camera_mut`, `node_mut`, `material_mut`) assume you changed something and always bump the revision. `mark_changed()` bumps it without changing anything.

## Meshes and vertex layouts

`MeshData` (in `engine-core`) is interleaved vertex bytes plus a `VertexLayout`, optional `Indices` (`u16` or `u32`) and a `PrimitiveTopology`. The layout is data, not a type. The standard layout (`VertexLayout::standard()`, matching `StandardVertex`, 48-byte stride) is position `Float32x3` at location 0, normal `Float32x3` at 1, uv0 `Float32x2` at 2 and colour0 `Float32x4` at 3; tangent uses location 4.

Procedural primitives return standard-layout meshes: `triangle()`, `quad(size)`, `plane(size, subdivisions)`, `cube(size)`, `cuboid(size)`, `uv_sphere(radius, segments, rings)`, `cylinder(radius, height, segments)` and `torus(...)`.

`MeshBuilder` interleaves separate attribute streams:

```rust
use engine_core::MeshBuilder;

let quad = MeshBuilder::new()
    .positions(&[[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]])
    .uvs(&[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
    .indices_u16(&[0, 1, 2, 0, 2, 3])
    .build()?;
let handle = scene.add_mesh(quad)?;
```

`build_standard()` produces the standard layout and fills missing attributes. `.custom(id, format, location, bytes)` adds an application-defined attribute (see [custom-rendering.md](custom-rendering.md#custom-vertex-attributes)). `MeshData` offers `bounds()`, `bounds_transformed(&Mat4)`, `compute_flat_normals`, `compute_smooth_normals`, `compute_tangents`, `flip_winding` and `transform(&Mat4)`. `bounds_transformed` returns the exact box of the transformed vertices (`None` for a mesh without positions) and visits every vertex; `Aabb::transformed` is cheaper but conservative: it encloses the transformed box, which grows under rotation.

`add_mesh` validates the mesh and rejects attributes at locations above 10 (11 to 15 carry instance data). For vertices that change often, add the mesh as dynamic and patch it:

```rust
use engine_render::MeshUsage;

let mesh = scene.add_mesh_with(primitives::plane(Vec2::new(2.0, 2.0), 8), MeshUsage::Dynamic)?;
let one_vertex = [0u8; 48]; // whole vertices, in the mesh layout
scene.update_mesh_vertices(mesh, 0, &one_vertex)?; // partial upload when the renderer has the preceding revision
```

`replace_mesh` swaps a mesh wholesale; `mesh_info` returns metadata (`layout`, counts, `bounds`, triangle count) even after the CPU copy was released.

### Optional glTF resource limits

With the `gltf` feature, `GltfLoader::load_with_resource_limits` accepts separate budgets for the input, parsed document, resolved buffers and images. For example, an application can choose these limits for one load.

```rust
use engine_core::{GltfLimits, GltfLoader, GltfResourceLimits};

let mut resources = GltfResourceLimits::UNLIMITED;
resources.max_input_bytes = 64 << 20;
resources.max_document_bytes = Some(128 << 20);
resources.max_buffer_bytes = 96 << 20;
resources.max_image_width = 4096;
resources.max_image_height = 4096;
resources.max_image_bytes = 128 << 20;
resources.max_image_transient_bytes = 160 << 20;
let model = GltfLoader::new().load_with_resource_limits(bytes, &GltfLimits::DEFAULT, &resources)?;
```

The loader checks the input length before parsing. It then estimates the document, parser scratch and diagnostic storage before decoding JSON. `max_document_bytes = None` applies a 256 MiB ceiling when `max_input_bytes` is finite and leaves the estimate disabled otherwise. Use `Some(u64::MAX)` to disable it explicitly. The [compiler guide](texture-streaming.md#build-requirements-and-limits) describes the bounded parser’s depth and validation rules.

Buffer bytes accumulate across embedded payloads. The image budget counts retained RGBA8 bytes across the load, including both copies when one source supplies colour and data textures. The transient limit covers estimated encoded copies and native pixels for one decode. Codec scratch, metadata and allocator overhead fall outside it. Measure process memory separately.

`ModelLoader::load` keeps the default limits of 512 MiB of decoded geometry and 65,536 drawable instances. It leaves the extra resource limits unset. Malformed references, sparse indices and mismatched vertex counts fail validation even when limits are unset.

### glTF triangle attributes

When a triangle primitive omits `NORMAL`, the importer generates a face normal for each triangle, following the [glTF 2.0 mesh rules](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#meshes-overview). It ignores any supplied tangent in that case. A strip or fan keeps its winding. The result is an unindexed triangle list, so adjacent faces can have distinct normals and unreferenced source positions no longer contribute to its bounds. This can change the appearance of models that previously relied on smoothing during import. Supply vertex normals to preserve authored smoothing. `MeshBuilder::build_standard` retains its own normal generation policy.

For a normal map without usable tangents, the importer generates tangents and separates vertices shared by opposite UV orientations where necessary. A strip that needs this split becomes a triangle list. The importer normalizes per-face UV derivatives before accumulating them. This can change the generated tangent direction even within one UV island. For exact agreement with an external authoring tool, supply both normals and tangents. Admission checks the source and the potential expanded vertex and index counts before conversion. The default memory limit can therefore reject an otherwise small file that expands into a large mesh.

### Migrating glTF mesh ownership

`ModelPrimitive::mesh` now holds an `Arc<MeshData>`. The glTF loader decodes each referenced mesh primitive once per load. Each node keeps its own primitive instance and transform while sharing the decoded geometry. `GltfLimits::max_mesh_bytes` counts each distinct mesh primitive once and `GltfLimits::max_primitives` counts every drawable primitive instance.

During each call to `ModelData::validate` or `ModelData::bounds`, instances of the same `Arc` share the geometry scan. Each instance still validates its own material reference and contributes its own transform. The viewer keeps its precise ground placement under rotation, shear and negative scale. It shares material handles within consecutive runs of the same mesh and source material, including the default material. This preserves draw order for opaque surfaces at equal depth.

Import `std::sync::Arc` for the ownership operations below.

| Before | After |
|---|---|
| `let mesh: MeshData = primitive.mesh;` | `let mesh = Arc::unwrap_or_clone(primitive.mesh);` It moves out a uniquely owned mesh or clones a shared one. |
| `scene.add_mesh(primitive.mesh)` | `scene.add_shared_mesh(primitive.mesh)` |
| `primitive.mesh.vertex_data.push(byte)` | `Arc::make_mut(&mut primitive.mesh).vertex_data.push(byte)` |
| `ModelPrimitive { mesh, .. }` with a `MeshData` | `ModelPrimitive { mesh: mesh.into(), .. }` or `ModelPrimitive::new(mesh)` for default fields. The constructor also accepts an `Arc<MeshData>`. |
| `primitive.mesh.bounds()` or `let mesh: &MeshData = &primitive.mesh;` | Use the same expression. Deref coercion provides the `&MeshData`. |

`Scene::add_shared_mesh` validates the mesh as `Scene::add_mesh` does and retains the supplied `Arc`. Each call creates a new `MeshHandle`. Reuse one handle on all nodes that draw the same geometry so they share the GPU mesh. The model-loading example shows how to cache handles by `Arc` identity. See [Enabling glTF loading](getting-started.md#enabling-gltf-loading).

## Materials

A `Material` is a shader, `RenderState`, a parameter block, up to four texture slots, up to four storage buffers (or a raw bind group). Constructors:

| Constructor | Shader |
|---|---|
| `Material::unlit(color)`, `unlit_textured(color, texture)` | colour x texture x vertex colour x tint |
| `Material::lit(color)`, `lit_textured(color, texture)` | Lambert: one directional light plus ambient |
| `Material::pbr(color)`, `PbrMaterial { .. }.into_material()` | metallic-roughness PBR: one directional light plus ambient, normal, occlusion and emission ([below](#pbr-materials)) |
| `Material::from_desc(&MaterialDesc, texture)`, `from_desc_with_textures(&MaterialDesc, [textures; 4])` | PBR, from a loader's description (factors, textures, alpha mode, double-sided) |
| `Material::custom(shader)` | your own shader ([custom-rendering.md](custom-rendering.md)) |

A colour with alpha below 1 selects `BlendMode::AlphaBlend` automatically. Builder methods adjust the state:

```rust
use engine_render::{BlendMode, CullMode, RenderState};

let glass = scene.add_material(Material::lit(Color::new(0.2, 0.5, 1.0, 0.4)).double_sided())?;
let glow = scene.add_material(Material::unlit(Color::WHITE).with_blend(BlendMode::Additive))?;
let custom_state = scene.add_material(Material::lit(Color::WHITE).with_render_state(RenderState {
    cull: CullMode::None,
    depth_write: false,
    ..RenderState::default()
}))?;

// Change a built-in material's colour later. Returns whether it changed;
// an equal colour leaves the scene revision alone.
let changed = scene.set_material_color(glass, Color::rgb(1.0, 0.0, 0.0))?;
assert!(changed);
```

A material's storage buffers are checked against its shader before each draw: every `@group(2)` binding the shader's entry points use must be a `var<storage, read>` buffer that the material binds, at least as large as the declared type (`ShaderInfo::storage_bindings` lists them with `StorageBinding::min_size`; a runtime-sized array counts one element). A material that fails the check is skipped and reported (`SceneError::InvalidMaterial` from `Renderer::take_errors`); the rest of the frame is drawn. Raw bind groups cannot be checked this way ([custom-rendering.md](custom-rendering.md#raw-bind-groups)).

Opaque materials create pipelines without a blend state. Blended materials (`AlphaBlend`, `Premultiplied`, `Additive`, and the experimental `Programmable`, whose shader blends itself) are drawn after all opaque draws, sorted back to front, with depth writes off. `Programmable` goes with a shader whose fragment stage is MSL that reads the target's colour; see [MSL fragment stages and programmable blending](custom-rendering.md#experimental-msl-fragment-stages-and-programmable-blending). `with_alpha_cutoff(c)` enables alpha testing on the built-in shaders. Colours are linear; `Color::from_srgb` converts from sRGB ([coordinate-systems.md](coordinate-systems.md#colour)).

### PBR materials

`ShaderHandle::PBR` (`shaders/pbr.wgsl`) is a metallic-roughness shader in the glTF model: a GGX specular term with a height-correlated Smith visibility term and Schlick's Fresnel plus Lambert diffuse for the directional light, and an analytic fit of the split-sum environment BRDF (Brian Karis, "Physically Based Shading on Mobile") for ambient light. Its intensity scale matches the Lambert shader: a fully rough white dielectric lit head-on looks about the same in both. `PbrMaterial` fills its parameter block (`PbrParams`, 64 bytes) and texture slots:

| Slot | Texture | Read as |
|---|---|---|
| 0 | base colour | sRGB colour, multiplies `base_color` |
| 1 | metallic-roughness | linear data: green multiplies `roughness`, blue `metallic` |
| 2 | normal map | linear data, tangent space, xy scaled by `normal_scale` |
| 3 | occlusion | linear data: red, blended in by `occlusion_strength`; darkens ambient light only |

`emissive` is added after lighting (there is no emissive texture). Data textures must be uploaded as `PixelFormat::Rgba8Unorm`; the glTF loader does that for them.

```rust
use engine_render::PbrMaterial;

let gold = scene.add_material(
    PbrMaterial {
        metallic: 1.0,
        roughness: 0.3,
        normal_texture: Some(normal_map),
        ..PbrMaterial::new(Color::rgb(1.0, 0.77, 0.34))
    }
    .into_material(),
)?;
```

Normal maps use the mesh's tangents (`VertexSemantic::Tangent`, `Float32x4`, handedness in `w`): `MeshData::with_tangent_attribute` adds the attribute and `MeshData::compute_tangents` fills it. Without tangents the shader derives a frame from screen-space derivatives, which is less smooth across triangles. See [glTF triangle attributes](#gltf-triangle-attributes) for the import rules when normals or tangents are missing. `set_material_color` and `with_alpha_cutoff` work on PBR materials too. PBR nodes are frustum culled like the other built-in shaders.

`Scene::add_material` validates the material (parameter block size, slot counts, buffers vs raw bind group). References to resources are resolved at render time: a node whose material, mesh or shader is gone is skipped, and a missing texture binds the default white texture.

## Streaming local assets

For a paged mesh, [`ClusterOptions`](gpu-driven-rendering.md#choose-a-mode) selects direct, CPU reference or GPU indirect drawing. Use [keyed instances](gpu-driven-rendering.md#follow-a-placement-through-the-frame) to preserve placement identity across changes in instance order.

Select [`VisibilityMode`](visibility-buffer.md#choose-how-to-draw) before uploading the geometry if you want to compare forward and visibility shading. After the host accepts the frame, check `visibility_stats()` for the chosen path and `frame_plan()` for the matching frame, attempt, dimensions and [product descriptions](visibility-buffer.md#read-an-accepted-frame). Both `Engine` and the Apple host's `ScenePainter` provide these methods.

To stream a static mesh, [compile it with `--geometry paged`](geometry-streaming.md#build-and-check-an-example). Use the same cooked loader as for a texture pack. Each entry in `CookedInstance::meshes()` is a scoped handle in geometry table order. Pass it directly to `Engine::geometry_info` or pass the scene and handle to `Renderer::geometry_info`. See [geometry diagnostics](geometry-streaming.md#check-residency-in-rust) for the distinction between a pending mesh, an active level and a capacity limit.

For a packed scene, [load cooked materials through Engine or ScenePainter](texture-streaming.md#load-through-a-host). The host publishes residency after submission. Query the effective image and its source mip when deciding whether a texture has reached the requested resolution.

[Streaming local assets](streaming.md) shows how to build an asset pack and read individual pages with `engine_render::streaming`. Run synchronous pack and file operations off the render thread. The [texture compiler](texture-streaming.md) prepares native mip levels and per-material data from glTF, GLB and standalone images.

On Apple, create a `ScenePainter` with CPU copies, attach a `StreamHub` with a separate device budget and bind a client's `BufferId` to a whole-buffer page once the `SceneInbox` has applied its creation. A [forwarding painter](streaming.md#apple-host) can handle bind, trim and statistics requests on the render thread. A buffer waiting behind the FIFO upload allowance remains unavailable until its creation takes effect.

## Textures

`ImageData` is a CPU image (`Rgba8UnormSrgb`, `Rgba8Unorm` or `R8Unorm`, rows top first). Constructors: `ImageData::new`, `from_fn`, `solid`, `checkerboard`, `gradient`. Use an sRGB format for colour images and `Rgba8Unorm` for data.

```rust
use engine_core::ImageData;
use engine_render::{AddressMode, FilterMode, SamplerDesc};

let image = ImageData::checkerboard(256, 256, 32, Color::WHITE, Color::from_srgb(0.2, 0.2, 0.2, 1.0))?;
// Default options: full mip chain generated on the CPU, trilinear, repeating.
let texture = scene.add_texture(image.clone(), TextureOptions::default())?;
let material = scene.add_material(Material::lit_textured(Color::WHITE, texture))?;

// Pixel-art look: no mipmaps, nearest filtering, clamped edges.
let sharp = scene.add_texture(
    image,
    TextureOptions {
        mipmaps: false,
        sampler: SamplerDesc {
            address_u: AddressMode::ClampToEdge,
            address_v: AddressMode::ClampToEdge,
            ..SamplerDesc::NEAREST
        },
    },
)?;
```

Mipmaps are generated inside `add_texture`, on the calling thread (a box filter; sRGB images are filtered in linear space). `update_texture` replaces the pixels; the size and format may change. A material has four texture slots (`with_texture(slot, handle)`); the built-in shaders sample slot 0.

## Nodes and instancing

A `Node` draws a mesh with a material at a transform, with a tint and a visibility flag. `with_instances` turns it into an instanced draw: one draw call per run of identical pipeline, material and mesh, each instance with its own transform and tint (`world = node.transform * instance.transform`).

```rust
use engine_render::InstanceTransform;

let instances = (0..100)
    .map(|i| {
        let (x, z) = ((i % 10) as f32, (i / 10) as f32);
        InstanceTransform::new(Mat4::from_translation(Vec3::new(x, 0.0, z)))
            .with_tint(Color::from_srgb(x / 10.0, 0.5, z / 10.0, 1.0))
    })
    .collect();
let node = scene.add_node(Node::new(mesh, material).with_instances(instances));

scene.set_node_transform(node, Mat4::from_rotation_y(0.3))?; // true: it changed
scene.set_node_visible(node, false)?;
```

Nodes are flat: there is no parent-child hierarchy. Compose transforms in application code. Nodes of the same mesh and material that sort next to each other are merged into one instanced draw automatically.

A node can also carry a few bytes of immediate data for its shader's `var<immediate>` block (`Node::with_immediates`, `Scene::set_node_immediates`), set per draw without a buffer. It needs `GpuConfig::immediate_size`; see [per-node immediate data](custom-rendering.md#per-node-immediate-data).

## Camera and orbit controller

`Camera` is a `Transform` plus a `Projection` (`Perspective { fov_y, near, far }` or `Orthographic { height, near, far }`). It looks down its local -Z axis.

```rust
scene.set_camera(
    Camera::perspective(40f32.to_radians(), 0.1, 100.0)
        .looking_at(Vec3::new(4.0, 3.0, 5.0), Vec3::ZERO, Vec3::Y),
);
```

Beyond the matrices (`view_matrix`, `projection_matrix(aspect)`, `view_projection(aspect)`), a camera projects and unprojects: `world_to_ndc`, `world_to_screen`, `screen_to_world`, and `screen_to_ray` for picking, with a `Viewport` that defines the pixel rectangle. `Ray` has intersection tests against planes, boxes, spheres and triangles.

`Ray::intersect_triangle` accepts hits from either side and returns the nonnegative parameter along the supplied direction. It uses single precision and hardware fused multiply-add where available. The test checks the determinant and intermediate magnitudes before accepting a hit or miss. It recomputes at-risk cases in double precision from the original coordinates and checks the parameter range in the working precision before returning `f32`. Near an edge or the representable limit, rounding can still affect the result. See [ray measurements](performance.md#ray-intersections).

`OrbitController` keeps a camera on a sphere around a target. It is driven by plain deltas, so any input source can feed it; the examples map the mouse to it.

```rust
use engine_core::{OrbitController, Viewport};

let mut orbit = OrbitController::new(Vec3::ZERO, 4.0);
orbit.yaw = 0.5;
orbit.pitch = 0.4;
orbit.orbit(0.1, -0.05); // delta yaw, delta pitch (radians)
orbit.zoom(1.1);         // factor > 1 moves closer
let viewport = Viewport::from_size(960.0, 640.0);
orbit.pan(Vec2::new(10.0, 0.0), &viewport, &scene.camera().projection); // pixels
orbit.apply(scene.camera_mut());
```

`frame_sphere` and `frame_aabb` fit bounds into the view. Use `zoom_camera` instead of `zoom` for orthographic cameras.

## Lights and clear colour

The shading model has one directional light, one ambient light and any number of local lights, all stored in the scene:

```rust
use engine_core::{AmbientLight, DirectionalLight};

// `direction` is the direction the light travels in.
scene.set_directional(DirectionalLight::new(Vec3::new(-0.4, -1.0, -0.6), Color::WHITE, 1.0));
scene.set_ambient(AmbientLight::new(Color::WHITE, 0.15));
scene.set_clear_color(Color::from_srgb(0.05, 0.05, 0.07, 1.0));
```

Local lights are point lights and spot lights (`engine_core::LocalLight`), added like other scene objects:

```rust
use engine_core::LocalLight;

let lamp = scene.add_light(LocalLight::point(Vec3::new(0.0, 2.0, 1.0), Color::rgb(1.0, 0.8, 0.6), 3.0));
let torch = scene.add_light(
    LocalLight::spot(Vec3::new(0.0, 3.0, 0.0), Vec3::NEG_Y, Color::WHITE, 8.0, 0.3, 0.5)
        .with_range(10.0),
);
scene.set_light(lamp, LocalLight::point(Vec3::new(0.0, 2.5, 1.0), Color::WHITE, 3.0))?;
scene.remove_light(torch)?;
```

A local light falls off with the inverse square of the distance (clamped at 1 cm), so its `intensity` is its strength at distance 1 in the units of the directional light's. A positive `range` fades it smoothly to zero at that distance; `range` 0 means unbounded. A spot light is at full strength inside `inner_angle` and dark outside `outer_angle` (half-angles in radians). `LocalLight::radiance_at` computes the same light on the CPU.

The standard and PBR shaders shade each frame with up to `MAX_LOCAL_LIGHTS` (16) local lights, in a loop in the fragment shader ([tiled lighting](#tiled-lighting) raises that to 256). With frustum culling on, lights whose range ends outside the view are left out; of the rest the 16 nearest to the camera are kept (for ranged lights, the nearest point of their range). `RenderStats::local_lights` and `local_lights_dropped` count the lights used and those left out over the limit. Lights with a non-finite field are ignored. Prefer few, ranged lights: an unbounded light costs every lit pixel.

### Light culling

With three or more lights whose ranges cover little of the area they span, the renderer culls them per fragment with a light grid built on the CPU, with or without tiled lighting. The grid spans the bounds of the frame's ranged lights: its two widest axes are cut into 64 × 64 columns and the third into 64 slabs, and each column and slab lists, as one bit per light, the lights whose range (grown by a small margin) can reach it. A fragment loops over the lights listed for both its column and its slab, in the same order as without the grid, and a light adds nothing beyond its range, so the grid changes no pixel. It needs no depth prepass, compute pass or device feature; it is rebuilt and uploaded (66 KB, or 133 KB above 128 lights) when the ordered list of selected positions or ranges changes, and left off when the lights' ranges cover most of their bounds (more than 60% on average), with fewer than three lights, or when the lights are so far from the origin that the shaders' `f32` cell lookup could be off. `RenderStats::light_tiles` is 64 × 64 in frames that use it, else 0.

Custom shaders read the same values from the frame globals (`frame.ambient`, `frame.light_direction`, `frame.light_color`, and the local lights through `local_light_sample`; see [custom-rendering.md](custom-rendering.md#the-prelude)).

### Tiled lighting

`RenderSettings::tiled_lighting` (off by default) raises the limit to `MAX_TILED_LIGHTS` (256) lights, culled per fragment by the [light grid](#light-culling):

```rust
let settings = RenderSettings { tiled_lighting: true, ..RenderSettings::default() };
```

A frame with 16 lights or fewer looks the same as without it, pixel for pixel; unbounded lights (range 0) are in every grid cell. Ranged lights are what makes it pay. It needs nothing from the device or the settings (no depth buffer, depth prepass or compute pass), so it is never ignored.

The 256 nearest lights are kept as before (`RenderStats::local_lights` and `local_lights_dropped` count them); shadows stay with the 16 nearest, which are also those in `FrameGlobals::local_lights`. Custom shaders see the 16 nearest lights unless they use the light-grid helpers of the prelude (`light_cell`, `light_word`, `shaded_light`).

Before this, tiled lighting turned the depth prepass on and listed the lights of each 16 × 16 pixel tile in a compute pass over the prepass depth. On an iPhone 18 Pro that pass alone cost about 1.6 ms a frame and the prepass about 0.5 ms, more than the culling saved; see [performance.md](performance.md#light-culling-grid).

### Order-independent transparency (experimental, Apple GPUs)

Blended surfaces are normally drawn back to front, sorted by the distance of the centre of each node's bounds, or of the node's origin when it has instances or a dynamic mesh. That cannot be right for surfaces that intersect or overlap in depth, and it stops draws of the same mesh and material from being merged. A node with instances is one draw: it is sorted by the node's origin (its transform's translation), not by its instances, and the instances are drawn in the order of the array. For dense blended instances, sort the instance array back to front for the current camera before `Scene::set_node_instances`, or use order-independent transparency where it is available. `RenderSettings::order_independent_transparency` (off by default) combines blended surfaces of the built-in shaders with weighted blended order-independent transparency instead:

```rust
let gpu = GpuConfig { passthrough_shaders: true, ..GpuConfig::default() };
let settings = RenderSettings { order_independent_transparency: true, ..RenderSettings::default() };
```

The main pass gets two more colour targets, memoryless, so they live in tile memory only. Each blended fragment adds its premultiplied colour and its alpha, both weighted by view depth (nearer counts more), to the first, and multiplies the second by 1 − alpha. After the last such draw, one full-screen draw in the same pass reads both back with framebuffer fetch and blends the weighted average colour over the scene, with coverage 1 − the product. The sums never reach memory.

- **What it gives.** One layer looks as it does sorted, to within rounding. Where layers overlap, the result is an average weighted towards the nearer layer rather than exact layering, and it does not depend on drawing order. As the order does not matter, these draws are grouped by state like opaque ones, and equal ones merge: in the benchmark's 1 000 translucent nodes, 983 draw calls become 25.
- **Which draws.** Draws with `BlendMode::AlphaBlend` or `BlendMode::Premultiplied` and a built-in shader are summed, and `RenderStats::transparency_draw_calls` counts them. On targets whose format is not sRGB and not tone mapped, where the shaders encode sRGB themselves, premultiplied draws stay sorted: sorted blending adds their encoded colour, which an average cannot reproduce. Additive, programmable and custom-shader draws stay sorted too, after the composite.
- **Requirements.** The composite reads colour attachments, which WGSL cannot, so it is a Metal Shading Language stage. The setting needs the `experimental-metal` feature, `GpuConfig::passthrough_shaders`, the Metal backend and an Apple GPU (not the iOS simulator); elsewhere it is ignored and blending stays sorted. If the composite cannot be created for a target, its frames are drawn sorted too, and the failure is reported once (`take_errors`).
- **Rejected attachments.** If validation rejects an extra transparency attachment, the renderer draws the frame sorted at the MSAA count selected for the base target and reports `UnsupportedDevice`. It remembers recent target and sample-count rejections on the current device and clears them on trim or device recreation. Allocation and internal errors still end the frame.
- **Custom MSL fragment stages.** Under this setting, colour attachments 1 and 2 of the main pass hold the sums, so custom MSL fragment stages must not write them.

`TargetKey::oit` tells pipelines made for the main pass that it has these targets.

### Shadows

The directional light casts shadows when `RenderSettings::shadow_map_size` is not 0 (it is 0, off, by default):

```rust
use engine_render::{RenderSettings, ShadowSettings};

let settings = RenderSettings { shadow_map_size: 2048, ..RenderSettings::default() };
scene.set_shadows(ShadowSettings { distance: 60.0, cascades: 4, ..ShadowSettings::default() });
let ground = scene.add_node(Node::new(plane, concrete));
let glass = scene.add_node(Node::new(pane, window).with_cast_shadows(false));
```

The part of the view nearer to the camera than `ShadowSettings::distance` (20 by default, measured along the view direction) is cut by depth into `cascades` slices (3 by default, at most `MAX_SHADOW_CASCADES`, 4). Near slices are shorter than far ones: `split_lambda` mixes geometric lengths (1) with even ones (0), 0.75 by default. Each frame the engine renders the scene's depth from the light into one layer of a square `Depth32Float` shadow map per cascade, of that size (clamped to 16..=8192 and to the device's texture limits). Each layer covers a square around its slice, and casters up to twice the radius of the whole distance further towards the light. Near surfaces thus get much finer texels than far ones. Layers are snapped to whole texels so that shadows do not shimmer as the camera moves. Beyond `distance` everything is lit. A larger map, more cascades or a shorter distance give sharper shadows. Memory is `size² × 4` bytes per cascade (48 MiB for three 2048 layers), and every cascade draws its casters again.

The standard and PBR shaders pick the cascade by view depth and multiply the directional light by a 3×3 percentage-closer filter of its layer, so shadow edges are about two texels soft. Over the last `cascade_blend` (0.1) of each cascade the result is blended with the next one's, hiding the change of resolution. Ambient light is not shadowed; point and spot lights have [their own shadows](#point-and-spot-light-shadows). Two biases keep lit surfaces free of self-shadowing ("acne"), both in texels of each cascade: `normal_bias` (1.5) moves the lookup off the surface along its normal, and `depth_bias` (1.0) moves the compared depth towards the light. Raise them if acne appears; lower them if shadows detach from their casters ("peter-panning").

Nodes cast shadows when they are visible, `Node::cast_shadows` is true (the default; `Node::with_cast_shadows`), their material uses a built-in shader and is not blended, and their mesh is a triangle mesh. Alpha-tested materials cast as solid. Casters outside the camera's view still cast; static, non-instanced nodes are drawn only into the cascades whose box they reach. `RenderStats::shadow_casters` counts the nodes drawn into the map (once each) and `shadow_draw_calls` the draw calls of all cascades.

**Shadow filtering.** Lambert and PBR skip directional and local shadow lookups when N·L is zero or negative. PBR tests the normal-mapped shading normal and uses the geometric normal for shadow bias. Fragments that receive direct light still use the 3×3 filter, including both cascades in a blend band.

### Point and spot light shadows

Point and spot lights cast shadows when `RenderSettings::local_shadow_map_size` is not 0 (it is 0, off, by default) and the light opts in with `LocalLight::shadows` (false by default):

```rust
let settings = RenderSettings { local_shadow_map_size: 1024, ..RenderSettings::default() };
let lamp = scene.add_light(LocalLight::point(Vec3::new(0.0, 2.0, 1.0), Color::WHITE, 3.0).with_shadows(true));
let torch = scene.add_light(
    LocalLight::spot(Vec3::new(0.0, 3.0, 0.0), Vec3::NEG_Y, Color::WHITE, 8.0, 0.3, 0.5)
        .with_range(10.0)
        .with_shadows(true),
);
```

The shadowed lights among those the frame shades get layers of one square `Depth32Float` array of that size (clamped like `shadow_map_size`), at most `MAX_LOCAL_SHADOW_LAYERS` (16) per frame. A spot light whose `outer_angle` is at most 60° takes one perspective layer around its cone; a point light, or a wider spot, takes six, one per cube face. Layers go to the shadowed lights nearest to the camera first; a light whose layers no longer fit stays unshadowed (two point lights and four spot lights fill the budget). The layers reach to the light's `range`, or 1 000 units for unbounded lights, so a range also sharpens depth precision. Memory is `size² × 4` bytes per layer in use, rounded up to a power of two of layers (64 MiB for 16 layers of 1024), and every layer draws its casters again.

The standard and PBR shaders multiply each local light by a 3×3 percentage-closer filter of its layer, picking the cube face by the direction from the light. Faces are rendered slightly wider than 90° so that the filter never reads across an edge. The scene's `ShadowSettings::depth_bias` and `normal_bias` apply here too, in texels of the layer at the receiver's distance: the lookup moves along the normal and towards the light. Casters are chosen as for the directional light (visible, `cast_shadows`, built-in unblended material, triangle mesh); static, non-instanced nodes are drawn only into the layers they reach, whether or not the camera sees them. `RenderStats::local_shadow_lights`, `local_shadow_layers`, `local_shadow_casters` and `local_shadow_draw_calls` count the pass.

### Environment lighting and skybox

An `Environment` lights the scene from every direction and can be drawn behind it, from one source: an equirectangular image or a procedural gradient.

```rust
use engine_core::{Color, ImageData, SkyGradient};
use engine_render::{Environment, EnvironmentSource};

// High dynamic range: linear RGBA floats, stored as Rgba16Float.
let image = ImageData::from_rgba_f32(2048, 1024, &radiance)?;
let sky = scene.add_texture(image, TextureOptions::default())?;
scene.set_environment(Some(Environment { intensity: 0.8, ..Environment::new(EnvironmentSource::Equirect(sky)) }));

// Or a gradient from the zenith through the horizon to the ground.
let gradient = SkyGradient { zenith: Color::rgb(0.2, 0.4, 0.9), horizon: Color::rgb(0.8, 0.8, 0.7), ground: Color::rgb(0.2, 0.15, 0.1) };
scene.set_environment(Some(Environment::new(EnvironmentSource::Gradient(gradient))));
```

The image's centre column faces −Z, a quarter to its right +X, and its top row +Y (`engine_core::environment::equirect_direction` and `equirect_uv` give the mapping). Its pixels are linear radiance: use `PixelFormat::Rgba16Float` (`ImageData::from_rgba_f32`) for values above 1, or an sRGB image, which is decoded. Add it with mipmaps, the default: they filter it into the cube.

When the environment, its texture's pixels or `cube_size` change (or on a new device), the next frame first bakes the source into three things:

- an environment cube of `cube_size` (256 by default, 16..=2048) with all mips, `Rgba16Float`, which is the skybox;
- a specular cube of at most 128 with six mips, each filtered by the GGX lobe of roughness 0, 0.2, …, 1 (64 importance samples, reading filtered mips of the environment cube against aliasing);
- the environment's diffuse light as nine spherical-harmonic coefficients (`engine_core::ShIrradiance`), computed on the CPU from the image's pixels or the gradient.

Because of that last step, the texture of an equirectangular environment keeps its CPU image under `ResourceRetention::ReleaseAfterUpload`. A texture that was released before it became the environment cannot be baked: the scene is drawn without the environment, `RenderError::ResourceUnavailable` is reported once, and `Scene::update_texture` with its image bakes it.

`RenderStats::environment_bakes` is 1 on frames that bake. The bake is recorded at the start of that frame's commands; code that drives a `Renderer` itself and drops a frame's commands while keeping its uploads (`UploadQueue::defer_into`) calls `Renderer::frame_dropped`, so the next frame bakes again. `intensity` (a multiplier for lighting and sky alike) and `skybox` apply without baking. A split-sum BRDF table (64 × 64, computed once per process) completes the specular term. The standard shader adds the diffuse light to the ambient light. The PBR shader adds diffuse light × diffuse colour, plus the prefiltered radiance along the reflected view direction × (F0 × scale + bias), both × occlusion. With `skybox` on (the default), the environment cube is drawn first in the main pass, without depth testing or writing, so the scene covers it; otherwise the clear colour stays. Without an environment (the default), frames are unchanged. Memory is about `cube_size² × 64` bytes for the environment cube plus 1.3 MiB for the specular cube at 128. If the source texture is removed, the scene is drawn as without an environment until `set_environment` gives it a new one. `set_environment` refuses environments with a negative or non-finite intensity, a cube size outside 16..=2048, an invalid gradient or a texture the scene does not hold.

### Ambient occlusion

`Scene::set_ambient_occlusion` darkens the ambient and environment light where nearby surfaces block it: creases, the ground under and around objects, the inside of corners.

```rust
use engine_render::AmbientOcclusion;

scene.set_ambient_occlusion(Some(AmbientOcclusion { radius: 0.5, intensity: 1.0, ..AmbientOcclusion::default() }));
```

It is screen-space: each frame, after the [depth prepass](#depth-prepass) (which runs for it whether or not `RenderSettings::depth_prepass` is set), a full-resolution pass rebuilds each pixel's position and normal from the depth buffer (sample 0 of a multisampled one) and takes 16 depth samples on a spiral of `radius` world units. A sample occludes by how far it rises above the surface's tangent plane, less `bias`, over its distance, fading out at the radius (the normal-oriented estimator of the Alchemy algorithm, McGuire et al. 2011). A 4×4 blur that skips neighbours at another depth removes the per-pixel rotation pattern. `intensity` (0 to 4, default 1) scales the result; 0 turns the passes off.

The standard and PBR shaders multiply their ambient and environment light by the result (in PBR, together with the material's occlusion texture); direct light from the directional and local lights is not affected. Only nodes in the prepass (built-in shader, opaque, depth tested and written with `<=`, no alpha cutoff) cast occlusion, and the result is applied only to a fragment at the depth it was computed for, so a blended, cut-out or custom-shader surface in front of a crease is not darkened by it. Custom shaders read it with `screen_ambient_occlusion` from the [prelude](custom-rendering.md#the-prelude). Only what is on screen occludes, so occlusion fades near the image's edges and behind objects that leave the view.

It needs a depth buffer. The depth buffer is then stored and sampled rather than memoryless, and two `Rg16Float` textures of the target's size are added (8 bytes per pixel). `RenderStats::ambient_occlusion_passes` is 2 on frames that compute it. `set_ambient_occlusion` refuses a radius that is not positive and finite, an intensity outside 0..=4 and a negative or non-finite bias. On the Apple host it is set with `SceneClient::set_ambient_occlusion` (see [the optional passes on the Apple host](#the-optional-passes-on-the-apple-host)), and from C and Swift with `w3d_scene_set_ambient_occlusion` and `Engine.setAmbientOcclusion(_:)`.

## Depth prepass

`RenderSettings::depth_prepass` (off by default) draws the depth of opaque nodes in a pass of its own before the main pass:

```rust
let settings = RenderSettings { depth_prepass: true, ..RenderSettings::default() };
```

The main pass then loads that depth, so each pixel is shaded once, by the surface in front, however the opaque draws are ordered. It pays when fragments are expensive (many lights, shadows, PBR) and opaque surfaces overlap on screen; otherwise it adds a second geometry pass for nothing, so measure (see [performance.md](performance.md)). Nodes take part when they use a built-in shader and their material is opaque, depth tested and written with `<=` (the default) and has no alpha cutoff, since then the vertex stage alone gives their depth; the built-in shaders mark their position `@invariant` so both passes compute the same depth. Every other node is drawn by the main pass alone, as without the prepass. The prepass uses the main pass's batches and depth-only variants of their pipelines; `RenderStats::prepass_draw_calls` counts its draw calls. The depth buffer is stored between the passes instead of being memoryless. GPU timing then measures from the start of the prepass to the end of the main pass. The setting needs a depth buffer and does not change any pixel.

Depth masks (opaque materials that write depth but no colour, `RenderState::color_write == false`) are drawn before every other opaque draw, with or without the prepass and whatever order the nodes were added in, so a mask hides the opaque surfaces behind it in both cases. Beyond that, the order of opaque draws is undefined: what a mask or any opaque draw with a depth compare other than `Less` or `LessEqual` (for example `Greater` or `Equal`) shows can depend on it.

## Occlusion culling

`RenderSettings::occlusion_culling` (off by default) skips instances hidden behind other opaque geometry, on the GPU:

```rust
let settings = RenderSettings { occlusion_culling: true, ..RenderSettings::default() };
```

It turns the depth prepass on and tests every instance of the prepass's nodes whose mesh is `MeshUsage::Static` and whose `Node::cull` is set (instanced nodes included, each instance on its own). Each frame, a compute pass copies the instances that were visible in the previous frame, and are in the view, into a compacted instance buffer and the prepass draws them with indirect draws. A hierarchical depth buffer (each level the farthest depth of the texels below it) is then built from their depth. A second compute pass tests every instance's bounds against the view and that pyramid: the visible ones go to the main pass's list, and those the first phase did not draw are added to the depth buffer before the main pass. So an object that comes into view is drawn in the same frame, and no pixel changes: an instance is skipped only when the nearest point of its bounds lies behind every depth the pyramid holds over its screen rectangle (widened by a pixel). Material shaders need no change, since they read the compacted records through the usual instance attributes; custom shaders are not culled.

`RenderStats::occlusion_culled_draws` and `occlusion_tested_instances` count the draws and instances tested; `draw_calls`, `instances` and `triangles` count every tested instance, since how many were drawn is known on the GPU only. `Renderer::write_occlusion_culling_counts` copies a frame's GPU counters (tested, drawn by each prepass phase, drawn by the main pass) into a buffer of yours. The renderer collects these diagnostics on frames with a pending counts request. It reuses the culling bind group while its buffers, binding ranges and depth pyramid view match. Trimming releases the culling buffers and depth pyramid, and the next culled frame starts with fresh visibility history.

Culling needs a depth buffer and compute shaders (four storage buffers per stage); without them the setting is ignored. The history is kept per batch layout, so adding, removing or re-ordering nodes starts it afresh (the next frame's first phase draws everything in view). Instances of one draw are written in the order the GPU finds them, so coplanar surfaces of instances of one draw may swap which is in front. A frame whose culling buffers would pass the device's storage-binding or buffer-size limit, or whose cull dispatch would pass the workgroup limit, is drawn without culling (about 559 000 instances in the frame's draw list with the default 128 MiB binding limit): its stats show no culled draws.

## Levels of detail

A node can switch to coarser meshes as the camera moves away, and disappear beyond a distance:

```rust
let lod = Lod::new(vec![
    LodLevel::new(medium_mesh, 20.0), // from 20 units on
    LodLevel::new(low_mesh, 50.0),    // from 50 units on
])
.expect("positive, increasing distances")
.with_cull_distance(120.0) // hidden from 120 units on
.expect("beyond the last level");
scene.add_node(Node::new(high_mesh, material).with_lod(lod));
```

The node's own mesh is level 0. Each frame the renderer measures the distance from the camera to the centre of the node's bounds (the node's origin for instanced nodes and dynamic meshes), divides it by `Scene::lod_bias` (1 by default; 2 keeps the finer levels twice as far, 0.5 switches twice as soon) and picks the level. To avoid flicker at a boundary, a node returns to a finer level only once it is closer than the boundary by `Lod::hysteresis` (5% by default, `Lod::with_hysteresis`). The chosen mesh replaces `Node::mesh` for that frame everywhere: drawing, frustum culling (with that mesh's bounds) and the directional and local shadow passes. The material, transform, tint, instances and immediate data stay the node's; levels can use any vertex layout. A level whose mesh was removed skips the node like a removed mesh. `RenderStats::nodes_lod_reduced` counts the nodes drawn with a coarser level and `nodes_lod_culled` those hidden by their cull distance. The distances are in world units, so they do not follow the camera's field of view or the target's size: scale `lod_bias` for those if needed.

## The optional passes on the Apple host

On iOS the scene lives on the host's render thread and the UI thread edits it through an `engine_ios::SceneClient`. The passes above are reached from there:

```rust
use engine_core::{glam::Vec3, Color, LocalLight};
use engine_ios::{LodLevelSpec, LodSpec, ScenePainter, ScenePainterConfig};
use engine_render::{AmbientOcclusion, RenderSettings};

// The settings of the first frame...
let config = ScenePainterConfig {
    render: RenderSettings { depth_prepass: true, ..RenderSettings::default() },
    ..ScenePainterConfig::default()
};
let (painter, mut client) = ScenePainter::new(config);
// ...and later ones: applied from the next frame the render thread encodes, the scene kept.
client.set_render_settings(RenderSettings {
    occlusion_culling: true,
    tiled_lighting: true,
    order_independent_transparency: true, // needs the `experimental-metal` feature and an Apple GPU
    ..RenderSettings::default()
})?;
client.set_ambient_occlusion(Some(AmbientOcclusion::default()))?;
let lod = LodSpec::new(vec![LodLevelSpec::new(low_mesh, 30.0)])
    .with_cull_distance(120.0)
    .with_hysteresis(0.1);
client.set_node_lod(node, Some(lod))?;
client.set_lod_bias(0.5)?; // coarser levels at half the distance, for a slower device
// Local lights, by id: ranged, so tiled lighting and frustum culling can skip them.
let lamp = client.create_light(
    LocalLight::point(Vec3::new(0.0, 2.0, 1.0), Color::rgb(1.0, 0.8, 0.6), 3.0).with_range(6.0),
)?;
let moved = LocalLight::point(Vec3::new(1.0, 2.0, 0.0), Color::WHITE, 3.0).with_range(6.0);
client.set_light(lamp, moved)?;
client.destroy_light(lamp)?;
```

On the Apple scene client, `StaticUnlitMesh::from_standard_bytes` packs finite native-endian standard vertices and optional `Indices` for an immutable built-in Unlit triangle list. Inspect `stride()` before enqueuing the mesh with `SceneClient::create_static_unlit_mesh`. Custom vertex consumers must read the resulting layout. Node material and LOD edits are checked against the packed mesh's restrictions. See [compact mesh inputs and layout](swift-integration.md#compact-static-unlit-meshes).

`set_render_settings` replaces the whole `RenderSettings` (the client does not keep them), so pass every field you want, sample count and depth format included. `LodSpec` describes a `Lod` with the client's `MeshId`s; the client checks the meshes and the distances before it sends anything and refuses them with `ClientError::InvalidArgument` or `InvalidHandle`, as `set_ambient_occlusion` does for an out-of-range value and `set_lod_bias` for a bias that is not positive and finite. `create_light`, `set_light` and `destroy_light` add, replace and remove [local lights](#lights-and-clear-colour) by `LightId`; the inbox maps each id to the scene's `LightHandle` (`SceneInbox::light_handle`). The client refuses, before sending, a non-finite position, a negative or non-finite colour or intensity, a range that is not positive and finite (unlike `Scene::add_light`, the host takes only bounded lights) and a spot light whose direction is zero or not finite or whose angles are not `0 <= inner <= outer <= pi/2`; it normalises a spot light's direction. `LocalLight::shadows` is passed through, so a light casts shadows when the painter's `RenderSettings::local_shadow_map_size` is non-zero (the C ABI and Swift always send `false`). `SceneStats` (from `client.stats()`) has the counters of the most recent frame: `prepass_draw_calls`, `ambient_occlusion_passes`, `nodes_lod_reduced`, `nodes_lod_culled`, `occlusion_culled_draws`, `occlusion_tested_instances`, `local_lights` (the lights shaded with: at most 16, or 256 with tiled lighting, of those whose range reaches the view), `light_tiles` and `transparency_draw_calls`. The C ABI and Swift wrap the same calls: see [Swift and C integration](swift-integration.md#scene-api-tour).

### Queue admission and upload telemetry

Use `SceneClient::check_update_buffer`, `check_update_mesh_vertices`, `check_set_node_instances` and `check_set_node_immediates` to validate a handle and payload size against the current queue before preparing the data. These checks take sizes or counts and leave the queue untouched. The update methods also check the range. The eventual call checks admission again.

`SceneClient::set_upload_budget(Some(bytes))` queues a per-frame target for scene payloads. `SceneStats` reports actual bytes written in `upload_bytes_last_frame` and `upload_bytes_peak_frame`, and current and peak retained bytes from dropped frames in `deferred_bytes` and `deferred_bytes_peak`. See [Upload budget](resource-lifecycle.md#upload-budget).

### Host frame timings

`engine_ios::status().frame_times` returns `FrameTimes`. Its four `u32` fields in microseconds are `cpu_p50_us`, `cpu_p95_us`, `gpu_p50_us` and `gpu_p95_us`. These windows hold up to `FrameTimes::SAMPLES` (128) samples each, across presented frames in the process. A timing is zero before its first sample. The host computes these windows independently of the optional pass counters in `SceneStats`. See [Apple host frame timings](performance.md#apple-host-frame-timings).

### Host startup

`engine_ios::status().startup` returns a process-wide `StartupMarks` with three `Option<Nanos>` fields. `opened` marks the first epoch-opening tick, `device` marks the first successful rendering device open, and `presented` marks the first host-reported frame present call. Each duration is measured from entry to the first successful `engine_ios::configure` call and is `None` until the host reports it. The values persist across surface changes and device rebuilds. Use `startup: engine_ios::StartupMarks::default()` when constructing an `engine_ios::Status` literal without startup data. See [Apple host startup](performance.md#apple-host-startup).

### Renderer profiles and frame evidence

Use `Engine::set_renderer_profile` to apply a validated `RendererProfile` and receive a revision. It combines `RenderPolicy` (including `LightingSettings` and `ShadowSettings`), `ResourceBudget` and `StreamingSettings`. Configure a streaming session separately. The optional profile limits add controls at upload boundaries and preserve the session's hard ledgers. Set `RendererProfile::post` to `Some(ProfilePostSettings)` to request the SSAO estimator resolution, capped bloom and linear exposure together. The queue-owning `Engine` preserves existing post settings when this field is absent. An accepted plain Apple profile restores defaults after an explicit override.

`SceneClient::set_renderer_profile` queues a revision. Read `render_diagnostics()` to distinguish pending, refused and frame-backed revisions. Use `renderer_capabilities()` after the host has observed a device. Device facts can refresh while the last profile request remains refused. Check the matching frame and refusal when assessing whether settings applied. The owning `Engine` can report `ProfileFrameStage::Submitted` after it gets a wgpu submission identity. The Apple profile's `Admitted` evidence covers upload admission.

For typed materials, Apple Rust callers can use `SceneClient::create_pbr_material(PbrMaterialSpec)` and `create_mask_material(MaskMaterialSpec)`. Use `set_node_casts_shadows` to control casting per node. See [the rendering guide](mobile-rendering.md) for lighting and resource controls, and [Swift and C profile setup](swift-integration.md#renderer-profiles-and-cadence).

## Requested and effective features

A requested feature does not always run: the build or the device may not support it, it may need a depth buffer the settings do not have, or hooks may own the output. `effective_features()` says what the last encoded frame actually ran, and why a requested feature did not:

```rust
use engine_render::{FeatureStatus, RenderFeatures};

engine.render_frame(now)?;
if let Some(features) = engine.effective_features() {
    match features.status(RenderFeatures::OCCLUSION_CULLING) {
        FeatureStatus::Off | FeatureStatus::On => {}
        FeatureStatus::UnsupportedDevice => eprintln!("this GPU cannot cull occluded instances"),
        other => eprintln!("occlusion culling not in effect: {other:?}"),
    }
    if features.sample_count_lowered() {
        eprintln!("MSAA {}x instead of {}x", features.sample_count, features.requested_sample_count);
    }
}
```

`EffectiveFeatures` has a `FeatureStatus` for each optional feature: `depth_prepass`, `occlusion_culling`, `tiled_lighting`, `order_independent_transparency` (the four `RenderFeatures` bits, which match the C `W3DRenderFeature` values), `ambient_occlusion` and `bloom` (requested while the scene's intensity is above 0) and `tone_mapping` (requested unless `ToneMapping::None`); `requested_sample_count` and `sample_count` (the count of the frame's attachments, as in `RenderStats::sample_count`). `requested()`, `effective()` and `status(feature)` read the four bits as sets; `sample_count_lowered()` tells whether the device gave fewer samples than asked for.

| Status | Meaning |
|---|---|
| `Off` | Not requested, not in effect. |
| `On` | Requested and in effect. |
| `Implied` | Not requested, but in effect because a feature in effect needs it: the depth prepass under ambient occlusion or occlusion culling. |
| `UnsupportedBuild` | This build does not include it: order-independent transparency without the `experimental-metal` feature, or in the iOS simulator. |
| `UnsupportedDevice` | The device cannot run it (limits, features, GPU), or its pipeline could not be created. |
| `NoDepthBuffer` | `RenderSettings::depth_format` is `None`: the depth prepass, occlusion culling and ambient occlusion. |
| `Overridden` | Hooks with an intermediate format own the output, so the renderer neither tone maps nor blooms. |
| `MissingPrerequisite` | Bloom without tone mapping. |

`FeatureStatus::is_effective` is true for `On` and `Implied`, `is_requested` for every status but `Off` and `Implied`. The enum is `#[non_exhaustive]` (later versions may add reasons) and its values are stable (`from_u32`); `EffectiveFeatures::pack` and `unpack` turn a report into one `u64` and back, which is also how tests build one.

The renderer decides each frame's passes from this same value, so it is exactly what was encoded. "In effect" is not "had work": order-independent transparency is `On` in a frame without blended surfaces, and occlusion culling `On` in a frame with nothing to test. What each pass did is counted in `RenderStats`.

When it is known: `Renderer::effective_features` is `None` before the first encoded frame and again from `Renderer::set_settings` (new settings) or `Renderer::invalidate_device` (or an encode with another device) until the next frame is encoded, so it never answers for other settings or another device; a failed encode keeps the previous value, and a change of the scene or the hooks shows with the next frame. `Engine::effective_features` is the same, also cleared by `Engine::set_hooks`, `take_hooks` and `recover_device`; its requested sample count is the engine's request (`EngineConfig::render`) before the engine clamped it, so `sample_count_lowered` shows the clamp. On the Apple host, `SceneClient::effective_features` reads what the render thread published (one atomic, any thread): `None` from the moment the render thread applies new render settings or frame hooks, or loses its device, until it encodes the next frame. Settings sent but not applied yet still show the previous report, so to know whether a report answers your latest `set_render_settings`, compare `requested()` and `requested_sample_count` with what you sent. The C ABI and Swift add a `pending` flag that does this for you ([swift-integration.md](swift-integration.md#scene-api-tour)).

## Render modes and frame scheduling

```rust
use engine_render::{FramePacing, RenderMode};

engine.set_render_mode(RenderMode::OnDemand);   // the default: draw only when something changed
engine.set_pacing(FramePacing::MaxFps(60));
match engine.render_frame(now)? {
    FrameOutcome::Rendered(stats) => println!("{} draw calls", stats.draw_calls),
    FrameOutcome::Skipped(reason) => println!("skipped: {reason:?}"),
}
```

In `OnDemand` mode, any scene mutation, `resize`, `request_frame`, `resume`, `set_hooks`, `take_hooks` or a successful `hooks_mut` causes a frame; with none pending, `render_frame` returns `Skipped(SkipReason::Idle)` without touching the GPU. `Continuous` draws on every call. `Engine::submissions()` counts command-buffer submissions, which makes "idle means idle" testable. `FrameOutcome::Rendered` carries `RenderStats`: draw calls, instances, triangles, nodes drawn and skipped, pipeline switches and creations, bytes staged, the MSAA sample count in use, and two CPU timings: `encode_time` (inside `Renderer::encode`, up to and including `CommandEncoder::finish`) and `submit_time` (the engine flushing the upload queue and calling `Queue::submit`). `submit_time` does not include waiting for the GPU, surface acquisition or presentation, and is zero when you call `Renderer::encode` yourself. Nodes whose bounds are entirely outside the camera's view are not drawn and are counted in `nodes_culled` (`RenderSettings::frustum_culling`, on by default; `Node::cull` per node). Only nodes drawn with a built-in shader, not instanced, with a `MeshUsage::Static` mesh are culled, because only for those do the mesh's bounds show where the geometry ends up; `engine_core::Frustum` does the same test for application code. With `EngineConfig::gpu_timing` on a device created with `GpuConfig::timestamp_queries` (where the adapter offers `TIMESTAMP_QUERY`; `GpuCapabilities::timestamp_queries` says whether it did), `gpu_main_pass_time` is the GPU time of the main pass of a recent frame, read back a few frames late without waiting. Code that drives a `Renderer` itself can have a frame write the two timestamps into its own query set with `Renderer::write_main_pass_timestamps` and resolve them once the frame has completed. `engine_render::RenderStats` is distinct from `engine_core::FrameStats`, the scheduler's statistics.

`FrameScheduler` (in `engine-core`) is available on its own for hosts that drive their own loop; `Engine::scheduler()` exposes its statistics (idle, paused, paced and dropped ticks).

## HDR and tone mapping

By default the main pass renders straight into the output, so colours above 1 clip. Set `RenderSettings::tone_mapping` to keep them: the main pass then renders into an `Rgba16Float` texture (`engine_render::HDR_FORMAT`; MSAA resolves into it), and a built-in pass maps it into the output.

```rust
use engine_render::{RenderSettings, ToneMapping};

let config = EngineConfig {
    render: RenderSettings { tone_mapping: ToneMapping::Neutral, ..RenderSettings::default() },
    ..EngineConfig::default()
};
// Later, per scene: one stop brighter.
engine.scene_mut().set_exposure(2.0);
```

The curves are `Clamp` (exposure only, then clipped), `Reinhard`, `Aces` (Krzysztof Narkowicz's fit of the ACES filmic curve) and `Neutral` (the Khronos PBR Neutral curve, which keeps base colours recognisable). `Scene::exposure` multiplies the scene colour before the curve; it is part of the scene, so changing it renders a new frame in on-demand mode. Hooks see the `Rgba16Float` scene colour as `FrameContext::scene_color` and find the output already tone-mapped, so overlays drawn into `ctx.output_view` stay untouched. Hooks that request an intermediate format of their own keep it and write the output themselves; the renderer does not tone map for them, and their passes can use the same curves from `engine_render::TONE_MAPPING_WGSL`. The cost is one fullscreen pass and twice the colour bandwidth of an 8-bit target; see [performance.md](performance.md#hdr-and-tone-mapping). Tone mapping is not yet configurable through the C ABI or Swift.

### Bloom

With tone mapping on, `Scene::set_bloom` adds a glow around bright parts of the image:

```rust
use engine_render::Bloom;

scene.set_bloom(Some(Bloom { intensity: 0.15, threshold: 1.0, ..Bloom::default() }));
```

Before the curve, the part of each pixel above `threshold` (its largest channel, after exposure; with a quadratic `knee` below it, 0.5 by default) is blurred at several scales and `intensity` times the result is added. On a uniform area the added light is exactly `intensity` × the excess, so 1 adds as much as was above the threshold. The blur is a chain of half-resolution levels, down to about 4 texels and at most `MAX_BLOOM_LEVELS` (7): a 13-tap downsample (Jimenez, SIGGRAPH 2014), weighted on the first level by 1 / (1 + luminance) per 2 × 2 box so single very bright pixels do not flare, then a 3 × 3 tent upsample summed back up. `radius` (0.25 to 4, default 1) scales the tent: larger moves the glow outwards. `RenderStats::bloom_levels` reports the levels drawn (0 without bloom). Bloom is off by default and ignored while `tone_mapping` is `ToneMapping::None` or hooks request their own intermediate format. Memory is about a third of an `Rgba16Float` frame. `set_bloom` refuses negative or non-finite values and a radius outside 0.25..=4.

## Offscreen rendering

`Engine::render_to_image(w, h)` renders the scene now, ignoring the scheduler, into a target of `EngineConfig::headless_format` and reads it back (blocking). The target is kept and reused by later calls of the same size (`image_target()` returns it); a different size replaces it, and `release_image_target()` or `trim()` frees it.

Headless rendering (`render_to`, `render_to_image`) draws at the engine's scene time, `Engine::time()`: set it with `set_time(seconds)` before rendering to get a reproducible image of a time-dependent shader. `render_frame` sets the scene time from its `now` only when it renders a frame (a skipped tick leaves it alone). Headless submissions poll the device once without blocking, so a headless loop needs no polling of its own; `Engine::maintain()` does the same on request, for an idle engine with work in flight.

```rust
engine.set_time(1.5);
let image = engine.render_to_image(256, 256)?;
```

To read an image asynchronously, start a `PixelReadback` ticket and poll it on a later tick or wait with a timeout.

```rust
let mut readback = engine.begin_render_to_image(256, 256)?;
let image = readback.wait(engine.device(), std::time::Duration::from_millis(5))?;
```

If `image` is `None`, keep the ticket and call `engine.poll_readback(&mut readback)?` on a later tick. This is also how to poll without an initial wait. Use the device that started the ticket. An image or error completes the ticket, and dropping a pending ticket cancels its mapping. Each ticket owns one staging buffer, so multiple reads can be in flight independently.

For rendering into a target of your own or in a custom format, use an `OffscreenTarget`:

```rust
use engine_render::{wgpu, OffscreenTarget};

let target = OffscreenTarget::new(engine.device(), 512, 512, wgpu::TextureFormat::Rgba8UnormSrgb)?;
engine.render_to(&target)?;
let image = target.read_pixels(engine.device(), engine.queue())?; // blocks until the GPU is done
```

`read_pixels` supports `Rgba8Unorm[Srgb]` and `Bgra8Unorm[Srgb]`. Any renderable format can be rendered into and sampled (`target.view()`), for example by a hook. `OffscreenTarget::resize` recreates the texture. Rendering to your own texture works through `FrameTarget { color_view, format, width, height }` and `Renderer::encode`.

Start a ticket for your own target with `target.begin_read_pixels(engine.device(), engine.queue())?` and call `readback.poll(engine.device())?` to check for completion. To wait for all work already submitted to a `GpuContext`, use `wait_idle_timeout`. It returns `Ok(true)` when the work finishes and `Ok(false)` on timeout.

## Using the renderer directly

`Engine` is a thin composition. To own the loop, use the parts:

```rust
use engine_render::NoHooks;

let mut renderer = Renderer::new(context.device(), RenderSettings::default());
let mut uploads = UploadQueue::new();
// per frame:
let encoded = renderer.encode(context.device(), &mut scene, &target, &mut NoHooks, &mut uploads)?;
uploads.flush(context.queue());
context.queue().submit([encoded.commands]);
```

`Renderer::encode` returns one command buffer and refuses hooks that record [frame stages](custom-rendering.md#frame-stages). `Renderer::encode_frame` takes any hooks and returns `EncodedFrames`, whose `commands` (one buffer, or more with stages) must be submitted in order by one `queue.submit(encoded.commands)` after the flush.

`FrameTarget` describes the colour view. `Renderer::set_time` sets the time that shaders see. `Renderer::take_errors` returns per-frame problems that did not stop the frame (pipeline creation failures, unavailable resources, invalid materials); a failing node is skipped and counted in `RenderStats::nodes_skipped`.

Each frame's writes are a batch that must be completed before the next `encode`, with this queue or another: flushed, handed on with `UploadQueue::defer_into`, or discarded (`UploadQueue::discard`, or dropping the queue); otherwise `encode` returns `RenderError::PendingUploads`. Discard the uploads of a frame you do not submit, including one whose `encode` failed: the next encode re-creates only what those writes created or updated (see [deferred uploads](resource-lifecycle.md#deferred-uploads)). A frame whose commands fail validation (a raw bind group that does not fit its shader, or hooks that record invalid commands) returns `RenderError::Validation` and no command buffer; the raw-bind-group materials it drew are then reported and skipped until they change, so the next frame draws the rest.

`Renderer::sample_count()` returns the MSAA count of the last encoded frame, or the one found by `resolve_sample_count`, and `None` if neither is known yet; `Renderer::effective_features()` has it next to the requested count (`EffectiveFeatures::sample_count_lowered`). `Renderer::resolve_sample_count(&mut self, &Device, TextureFormat) -> u32` finds the count for a target format without rendering (the requested count stepped down while the device rejects the format). `Engine` calls it for you when it is created.

## Errors

| Type | Raised by |
|---|---|
| `GpuError` | Adapter, device and surface creation (`NoAdapter`, `RequestDevice`, `CreateSurface`, `SurfaceUnsupported`). |
| `SceneError` | Scene mutations: `StaleHandle`, `ForeignHandle` (a `Scoped` handle of another scene), `InvalidMesh`, `InvalidImage`, `ReservedLocation`, `NotDynamic`, `OutOfRange`, `Unaligned`, `InvalidMaterial`, `BuiltinShader`. |
| `ShaderError` | WGSL validation: `Parse`, `Validation`, `MissingEntryPoint`, `Interface`, `Device`. |
| `RenderError` | Encoding, submission and readback; wraps the three above (`Gpu`, `Scene`, `Shader`) and adds `InvalidTarget`, `PendingUploads`, `Unaligned`, `DeviceLost`, `SurfaceLost`, `SurfaceFatal`, `Validation`, `ResourceUnavailable`, `Readback`, `Hook` (a frame stage failed, or `encode` was given hooks with stages), `Extension` (an operation of the restricted extension API refused: a handle of an earlier device, or a write the queue would reject; see [custom-rendering.md](custom-rendering.md#restricted-by-default)). |
| `MeshError`, `ImageError`, `AssetError` | `engine-core`: invalid geometry, images and model data. |

All implement `std::error::Error`. `?` converts `GpuError`, `SceneError` and `ShaderError` into `RenderError`, and `MeshError` and `ImageError` into `SceneError`, but there is no direct conversion from `MeshError` or `ImageError` to `RenderError`. A function that calls `MeshBuilder::build` or `ImageData::checkerboard` and also returns `RenderError` needs a `map_err`; returning `Box<dyn std::error::Error>` is simpler.

`engine.take_errors()` returns the renderer's recorded errors plus the device's uncaptured errors as `RenderError::Validation`. GPU validation errors never panic: the engine replaces wgpu's default handler with one that collects them.

## Device-loss recovery

```rust
match engine.render_frame(now) {
    Err(RenderError::DeviceLost) => engine.recover_device()?, // new device; scene re-realised next frame
    Err(RenderError::SurfaceLost) => {
        let surface = engine.context().create_surface(window.clone())?;
        engine.replace_surface(surface)?;
    }
    Err(other) => return Err(other.into()),
    Ok(_) => {}
}
```

`recover_device` requests a new adapter and device, drops every GPU object of the renderer (re-created from the scene's CPU copies on the next frame), reconfigures the surface and requests a frame. GPU objects that your hooks or raw bind groups own must be re-created by the application. Two counters tell when, and they are not interchangeable: `Engine::device_generation()` counts the recoveries (0 for the first device), for owner code such as raw bind groups; hooks compare `ctx.gpu.generation()` (`ext::Gpu::generation`), a value unique in the process that changes with every new device and is stamped on every `ext` handle, so a handle of an earlier device is refused (`RenderError::Extension`) rather than used. `Engine::gpu()` returns the `ext::Gpu` the hooks get, and `Renderer::device_generation()` its generation. A raw bind group left from the old device is refused when its pipeline is made (`ShaderError::Device`) or, at the latest, when the frame is finished (`RenderError::Validation`, that frame not submitted): either way its material is reported once and skipped until you replace it with `Scene::set_material`, and the rest is drawn. With `ResourceRetention::ReleaseAfterUpload` (`scene.set_retention(...)`, which frees CPU copies after their first upload), released resources cannot be re-realised and are reported as `ResourceUnavailable` until you replace them. See [resource-lifecycle.md](resource-lifecycle.md#device-loss).
