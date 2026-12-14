//! `cargo run -p engine-examples --bin mesh-viewer [-- --model PATH.glb]`
//!
//! Orbit, pan and zoom around procedural meshes on a ground plane; frames
//! are rendered only on input or resize (`RenderMode::OnDemand`).

mod scene;

fn main() -> std::process::ExitCode {
    examples_common::run::<scene::MeshViewer>()
}
