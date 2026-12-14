//! `cargo run -p engine-examples --bin textured-cube`
//!
//! A rotating cube with a procedural, mipmapped checkerboard texture, lit
//! by a directional and an ambient light, rendered continuously.

mod scene;

fn main() -> std::process::ExitCode {
    examples_common::run::<scene::TexturedCube>()
}
