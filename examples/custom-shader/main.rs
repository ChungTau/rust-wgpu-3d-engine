//! `cargo run -p engine-examples --bin custom-shader`
//!
//! An application WGSL material on a mesh with custom vertex attributes,
//! deformed through an application storage buffer updated every frame, a
//! compute pass feeding the draw, and a toggleable post-processing pass.
//! See `scene.rs`.

mod scene;

fn main() -> std::process::ExitCode {
    examples_common::run::<scene::CustomShader>()
}
