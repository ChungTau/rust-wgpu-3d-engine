# Coordinate systems and conventions

Every crate follows the same conventions. They are defined in `engine_core::coords` and enforced by the unit tests of `engine-core` (`coords`, `camera`), and the same conventions are used by glam, wgpu, Metal and glTF.

| Topic | Convention |
|---|---|
| World space | Right-handed, **+Y up**. +X is right; in the default view +Z points towards the viewer. |
| View space | The camera sits at the origin looking down **-Z**, +Y up, +X right. |
| Matrices | Column vectors, **column-major** storage (glam): `world = model * local`, `clip = projection * view * world`. |
| Clip space | Depth range **0..1** (near plane 0, far plane 1), as in wgpu, WebGPU and Metal. Never the OpenGL -1..1 range. |
| NDC | x in [-1, 1] to the right, y in [-1, 1] **up**, z in [0, 1] from near to far. |
| Screen and pixel space | Origin at the **top-left**, x right, **y down**, physical pixels. Pixel centres are at half-integer coordinates. |
| Winding | **Counter-clockwise** triangles are front faces. |
| Texture coordinates | Origin at the **top-left** of the image, u right, v **down**. Image rows are stored top row first. |
| Angles | Radians everywhere. |
| Colours | Linear RGBA `f32` (`Color`); sRGB conversion only at the boundaries. |

## World and camera

The default camera sits at the origin and looks down -Z, so with `Camera::default()`:

```
forward = (0, 0, -1)   right = (1, 0, 0)   up = (0, 1, 0)
```

`Camera::looking_at(eye, target, up)` orients the camera to look from `eye` to `target`. A camera with a perspective projection uses glam's right-handed, depth-0..1 constructors. For a camera at `(0, 0, 5)` looking at the origin with a 60 degree field of view:

- `world_to_screen(Vec3::ZERO, &Viewport::from_size(800.0, 600.0))` is the centre of the image, `(400, 300)`;
- a point on the near plane has NDC depth 0 and a point on the far plane has depth 1 (the near and far planes are distances along the view direction).

The `OrbitController` uses the same axes: with yaw 0 and pitch 0 the eye is on the +Z side of the target looking down -Z; positive yaw moves the eye towards +X and positive pitch moves it above the target, looking down. Yaw rotates about world +Y.

## Matrices

All `Mat4` values are glam matrices: four columns, column-major in memory, applied to column vectors. `Mat4::to_cols_array()` gives the 16 floats in the order the GPU, WGSL (`mat4x4<f32>`) and the C ABI (`float[16]`) expect. The instance data the renderer writes per draw is the four columns of the world-from-object matrix followed by the tint.

A node's matrix is world-from-object; an instance's matrix is applied before it (`world = node.transform * instance.transform`). The built-in shaders compute `frame.view_proj * model * vec4(position, 1)`. For normals, use `normal_matrix(model)` (cofactor matrix) in custom shaders, which is correct for non-uniform scale and mirroring.

`frame.view_proj` (clip-from-world), `frame.view` and `frame.inv_view_proj` are provided to every shader (see [custom-rendering.md](custom-rendering.md)). If you build your own projection matrices, use the depth-0..1 variants (`glam::camera::rh::proj::directx`, or `Camera::projection_matrix`), not `glam::camera::rh::proj::opengl`.

## Screen space, NDC and picking

`Viewport` converts between NDC and pixels: `ndc_to_screen` maps NDC (-1, 1) (left, top) to pixel (0, 0), and NDC (1, -1) (right, bottom) to the viewport's far corner; y flips because screen y points down. `Camera::world_to_screen` returns `x`, `y` in pixels and `z` as depth 0..1 (or `None` for a point on or behind the camera plane of a perspective camera; an orthographic camera projects every point, so test `z` against 0..1); `screen_to_world(screen, depth, &viewport)` inverts it; `screen_to_ray(screen, &viewport)` gives a unit-direction world ray for picking.

Pixel coordinates are in physical pixels (a Retina view's bounds times its scale), and a viewport with a non-zero origin maps NDC into that sub-rectangle.

## Colour

All colour maths is linear. `Color` stores linear RGBA with straight alpha.

- Convert colours picked in sRGB (a colour picker, CSS) with `Color::from_srgb(r, g, b, a)` or `Color::from_srgb_u8`, and write 8-bit sRGB with `to_srgb_u8`. Alpha is always linear. Note that `Color::GRAY` is 0.5 in *linear* space, which looks lighter than sRGB 50 % grey.
- **Textures.** Use `PixelFormat::Rgba8UnormSrgb` for colour images (the GPU decodes to linear when sampling; mip generation filters in linear space) and `Rgba8Unorm` or `R8Unorm` for data. The procedural `ImageData` constructors produce `Rgba8UnormSrgb`.
- **Output.** The built-in shaders output linear colour and call `encode_output`, which applies the sRGB transfer function only when the render target is a non-sRGB format (`Rgba8Unorm`, `Bgra8Unorm`, `Rgb10a2Unorm`; see `needs_manual_srgb`). On an sRGB target the hardware encodes. The same scene therefore looks the same on both, as long as nothing is blended: blending happens in the target's own encoding, so a blended (transparent) draw on a non-sRGB target mixes sRGB-encoded values, not linear ones, and its edges and overlaps look different from the same draw on an sRGB target. The iOS host picks the sRGB variant of the surface's default format (`Bgra8UnormSrgb` on Metal), so blended draws there match the desktop. Surfaces prefer an sRGB format by default (`SurfaceConfig::prefer_srgb`).
- **High dynamic range.** With `RenderSettings::tone_mapping` set to anything but `ToneMapping::None`, the main pass renders into an engine-owned `Rgba16Float` texture, where colours above 1 are kept and blending happens in linear space whatever the output format. A built-in pass then multiplies by `Scene::exposure`, applies the curve and writes the output, sRGB-encoded where the output format needs it. Without tone mapping, colours above 1 clip at the output, and on a non-sRGB output blending happens on the already encoded values.
- **Clear colour.** `Scene::set_clear_color` takes a linear colour and converts it as needed for the target.
- **Intermediate textures** used for post-processing (for example `Rgba16Float`) hold linear data and are not encoded. A custom post pass must encode sRGB itself when it writes to a non-sRGB output ([custom-rendering.md](custom-rendering.md#post-processing-with-a-fullscreen-pass)).
- **Readback.** `OffscreenTarget::read_pixels` returns the bytes of the target in its own format; with the default `Rgba8UnormSrgb` they are sRGB-encoded 8-bit values, ready to write as a PNG.

## Winding and culling

Triangles whose vertices appear counter-clockwise on screen are front faces, and the default `CullMode::Back` discards back faces. `FrontFace::Cw` and `CullMode::None` / `double_sided()` change this per material. The engine's primitives are wound counter-clockwise. When you build index buffers by hand, check winding by looking at the triangle from the side its normal points to: the vertices must run counter-clockwise.

## Converting from other conventions

`CoordinateSystem` describes a source by its up axis and handedness, and `conversion_matrix(from, to)` builds the matrix that re-expresses points and directions from one system in another. Conversions map the *right*, *up* and *back* (towards the viewer) directions onto each other, where right is +X (or +Y for X-up systems).

| System | Constant | Maps to the engine's |
|---|---|---|
| Y up, right-handed | `Y_UP_RIGHT_HANDED` (= `ENGINE`) | identity (glTF, this engine) |
| Y up, left-handed | `Y_UP_LEFT_HANDED` | +Z (forward in a left-handed view) becomes -Z; mirrors, so winding flips |
| Z up, right-handed | `Z_UP_RIGHT_HANDED` | +Z up becomes +Y, +Y (away from the viewer) becomes -Z |
| Z up, left-handed | `Z_UP_LEFT_HANDED` | mirrors; winding flips |

For example, checked against the engine's tests: converting from Z-up right-handed maps `(0, 0, 1)` to `(0, 1, 0)` and `(0, 1, 0)` to `(0, 0, -1)`; converting from Y-up left-handed maps `(0, 0, 1)` to `(0, 0, -1)` and has determinant -1.

```rust
use engine_core::CoordinateSystem;

let to_engine = CoordinateSystem::Z_UP_RIGHT_HANDED.to_engine();
let mut mesh = engine_core::primitives::cube(1.0);
// Positions as points, normals with the normal matrix, tangents with the upper 3x3.
// If the matrix mirrors (negative determinant), winding is reversed automatically.
mesh.transform(&to_engine)?;
```

Transform a node by the matrix, or bake it into the mesh with `MeshData::transform`; the latter is the usual choice for imported assets, because it also fixes normals and winding. Converting `a -> b -> a` gives the identity.

Other conventions you may meet:

- **OpenGL clip space (-1..1) and `glam::camera::rh::proj::opengl`:** do not mix with engine matrices; the engine uses 0..1 depth.
- **Y-down image or UI coordinates:** match the engine's screen space (top-left origin, y down), so pixel coordinates from UI toolkits can be used directly after scaling by the display scale.
- **Texture coordinates with a bottom-left origin** (OpenGL, some DCC tools): flip v (`v = 1 - v`) when importing.
- **glTF** needs no conversion; the `gltf` loader maps its data straight into engine conventions.
- **Degrees:** the engine takes radians; use `f32::to_radians`.
