# triangle

The smallest example: one vertex-coloured triangle drawn with the built-in
unlit material.

```sh
cargo run -p engine-examples --bin triangle
cargo run -p engine-examples --bin triangle -- --frames 120          # present 120 frames, print a summary, exit
cargo run -p engine-examples --bin triangle -- --screenshot out/triangle.png --size 960x640
```

![triangle](../../docs/images/triangle.png)

## The essential lines

Everything the example adds to the shared runner (`examples/common`) is the
scene. The same `build` function serves the window, `--screenshot` and the
regression tests:

```rust
use engine_core::glam::Vec3;
use engine_core::{primitives, Camera, Color};
use engine_render::{Material, Node, Scene};
use examples_common::{Example, ExampleError, ExampleInfo, Setup};

pub struct Triangle;

impl Example for Triangle {
    fn info() -> ExampleInfo {
        ExampleInfo::new("triangle", "triangle — engine example")
    }

    fn build(scene: &mut Scene, _setup: &Setup<'_>) -> Result<Self, ExampleError> {
        // Red, green and blue corners; the unlit material multiplies its
        // colour (white) with the vertex colours.
        let mesh = scene.add_mesh(primitives::triangle())?;
        let material = scene.add_material(Material::unlit(Color::WHITE).double_sided())?;
        scene.add_node(Node::new(mesh, material));
        scene.set_camera(
            Camera::perspective(45f32.to_radians(), 0.1, 10.0)
                .looking_at(Vec3::new(0.0, 0.0, 1.6), Vec3::ZERO, Vec3::Y),
        );
        Ok(Triangle)
    }
}

fn main() -> std::process::ExitCode {
    examples_common::run::<Triangle>()
}
```

Without the runner, the engine calls are `Engine::with_surface(window, size,
&GpuConfig::default(), EngineConfig::default())`, `engine.scene_mut()` to
build the scene as above, `engine.resize(w, h)` on window resizes and
`engine.render_frame(now)` on every redraw.
