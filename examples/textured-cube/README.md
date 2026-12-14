# textured-cube

A rotating cube with a procedural checkerboard texture (generated in code,
mipmapped on the CPU by `TextureOptions::default()`), the built-in lit
material, a directional light and an ambient light. The node transform is
updated every frame in `RenderMode::Continuous`.

```sh
cargo run -p engine-examples --bin textured-cube
cargo run -p engine-examples --bin textured-cube -- --frames 120
cargo run -p engine-examples --bin textured-cube -- --screenshot out/cube.png --time 1.1
```

Mouse: left-drag orbit, right-drag (or shift + left-drag) pan, scroll zoom.

![textured cube](../../docs/images/textured-cube.png)
