//! Additive profile and cadence controls using the ABI 1 guard conventions.

mod cadence;
mod profile;

pub(crate) use cadence::cadence_from_c;
pub use cadence::w3d_host_cadence_status;
pub use profile::{
    w3d_engine_post_diagnostics, w3d_engine_render_diagnostics, w3d_engine_renderer_capabilities,
    w3d_engine_set_renderer_profile, w3d_engine_set_renderer_profile_with_post,
};

use crate::guard::{Outcome, invalid};

/// A bounded flag mask. Every other bit is reserved.
pub(crate) fn flags(bits: u32, allowed: u32, what: &str) -> Outcome {
    if bits & !allowed == 0 {
        Ok(())
    } else {
        Err(invalid(format!("`{what}` contains reserved bits")))
    }
}

/// An explicitly encoded new ABI boolean.
pub(crate) fn strict_bool(value: u32, what: &str) -> Outcome<bool> {
    match value {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(invalid(format!("`{what}` must be 0 or 1"))),
    }
}
