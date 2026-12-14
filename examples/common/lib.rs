//! Shared plumbing for the engine's desktop examples.
//!
//! Every windowed example implements [`Example`]: it builds its scene from
//! a plain [`Scene`](engine_render::Scene) (the same code path is used for
//! windowed runs, `--screenshot` and the regression tests) and reacts to a
//! few input events. [`run`] supplies the rest:
//!
//! * a [winit](https://docs.rs/winit) application with resize, scale-factor,
//!   occlusion/minimise and close handling, and surface/device-loss
//!   recovery through the [`Engine`](engine_render::Engine);
//! * the command-line flags `--frames N`, `--screenshot PATH`,
//!   `--size WxH`, `--stats`, `--idle-check` ([`Options`]);
//! * mouse orbit / pan / zoom mapped onto
//!   [`OrbitController`](engine_core::OrbitController) ([`OrbitInput`]);
//! * a one-line run summary and an optional once-per-second stats line
//!   ([`stats`]);
//! * a PNG writer ([`write_png`]) and process memory statistics ([`mem`]).

pub mod args;
pub mod headless;
pub mod input;
pub mod mem;
pub mod png_io;
pub mod runner;
pub mod stats;
pub mod style;

pub use args::{Args, ArgsError, Options, Size};
pub use headless::{HeadlessExample, IdleCheck, IdleReport, IdleStep};
pub use input::{OrbitInput, PointerButton};
pub use png_io::write_png;
pub use runner::{run, Example, ExampleError, ExampleInfo, Key, Setup};
