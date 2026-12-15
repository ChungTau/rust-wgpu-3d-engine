# custom-shader

Extending the engine from application code only — no built-in support
beyond the generic plumbing:

1. **Application WGSL** — `field.wgsl` (vertex + fragment), registered with
   `Scene::add_shader` after the engine's `SHADER_PRELUDE`.
2. **Custom vertex attributes** — the tiled field mesh carries
   `field: vec2<f32>` (`Float32x2`, location 5: position inside the tile)
   and `tile: u32` (`Uint32`, location 6: tile index), added with
   `MeshBuilder::custom`. Only the example knows what they mean.
3. **Application storage buffer** — the *displacement table* (time, wave
   directions / amplitudes / wavelengths, colour ramp) is rewritten with
   `Scene::update_buffer` every frame and read by the vertex shader, which
   displaces the grid and derives normals analytically.
4. **Compute pass** — `lift.wgsl` runs as a `ComputeTask` in
   `FrameHooks::before_main_pass`, reads the displacement table and writes a
   second storage buffer (one `vec4` per tile: vertical lift and glow) that
   the same frame's vertex shader reads through the `tile` attribute.
5. **Post-processing** — `grade.wgsl` (colour grade + vignette) runs as a
   `FullscreenPass` in `FrameHooks::after_main_pass`; the main pass then
   renders into an engine-owned linear `Rgba16Float` intermediate
   (`FrameHooks::intermediate_format`). The shader works in linear colour
   and returns `fullscreen_output(...)`: the pass builds one pipeline per
   output format and sRGB-encodes in the shader only where the target does
   not (UNORM swapchains). Its bind group is made once per scene-colour
   view (`FullscreenPass::bind_group` keyed by
   `FrameContext::scene_color_generation`), not every frame.

Both passes are *restricted* extension code: the hooks create their
pipelines, sampler and bind groups through `FrameContext::gpu`, record
through `FrameContext::encoder` and bind engine resources
(`FrameContext::storage_buffer`, `FrameContext::scene_color`) as opaque
`engine_render::ext` handles. They hold no wgpu object and take no trusted opt-in,
so they cannot reach the device or its queue; they re-create their
resources when `FrameContext::gpu.generation()` changes (device loss).

The hooks are installed once and stay owned by the engine; the key
handlers change them through `Engine::hooks_mut::<FieldHooks>()`, which also
requests the frame that shows the change.

| Key | Action |
|---|---|
| `V` | post-processing on / off |
| `C` | compute pass on / off (the lift freezes) |
| `+` / `-` | wave amplitude |

```sh
cargo run -p engine-examples --bin custom-shader
cargo run -p engine-examples --bin custom-shader -- --frames 120
```

![custom shader](../../docs/images/custom-shader.png)
