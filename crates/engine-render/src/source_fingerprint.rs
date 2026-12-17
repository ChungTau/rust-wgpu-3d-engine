//! The fingerprint of the sources this crate was built from, for tools/build/check-xcframework.sh.
//! Reading the variable makes Cargo rebuild the crate when the fingerprint changes.
//!
//! tools/build/build-xcframework.sh sets `W3D_SOURCE_FINGERPRINT`; any other build embeds
//! `unset`. The marker is private data, neither `#[no_mangle]` nor `extern "C"`: it adds no C
//! symbol and no function. This file is identical in engine-core, engine-render, engine-ios and
//! engine-ffi (crates/engine-ffi/tests/source_fingerprint.rs checks it).

const PREFIX: &str = concat!("w3d-source-fingerprint:", env!("CARGO_PKG_NAME"), "=");
const VALUE: &str = match option_env!("W3D_SOURCE_FINGERPRINT") {
    Some(v) => v,
    None => "unset",
};
const LEN: usize = PREFIX.len() + VALUE.len() + 1;

/// `w3d-source-fingerprint:<crate>=<fingerprint>;` as one contiguous object. `#[used]` keeps it
/// through fat LTO.
#[used]
static MARKER: [u8; LEN] = {
    let mut out = [b';'; LEN];
    let (p, v) = (PREFIX.as_bytes(), VALUE.as_bytes());
    let mut i = 0;
    while i < p.len() {
        out[i] = p[i];
        i += 1;
    }
    let mut j = 0;
    while j < v.len() {
        out[p.len() + j] = v[j];
        j += 1;
    }
    out
};
