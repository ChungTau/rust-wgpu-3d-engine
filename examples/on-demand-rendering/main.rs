//! `cargo run -p engine-examples --bin on-demand-rendering`
//!
//! A static scene in `RenderMode::OnDemand`. The engine is ticked at 60 Hz
//! and prints its submission counter and scheduler statistics once per
//! second: while nothing changes, ticks submit no GPU work. A key press or
//! a mouse drag changes the scene and causes exactly the frames needed.
//!
//! `--frames N --idle-check` runs a scripted check in a real window: after
//! the first frame, N idle ticks must submit nothing, one mutation must
//! submit exactly one frame, and N more idle ticks must again submit
//! nothing.

mod scene;

fn main() -> std::process::ExitCode {
    examples_common::run::<scene::OnDemand>()
}
