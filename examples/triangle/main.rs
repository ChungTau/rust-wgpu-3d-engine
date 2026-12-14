//! `cargo run -p engine-examples --bin triangle`
//!
//! The smallest example: one vertex-coloured triangle with the built-in
//! unlit material. See `scene.rs` for the scene.

mod scene;

fn main() -> std::process::ExitCode {
    examples_common::run::<scene::Triangle>()
}
