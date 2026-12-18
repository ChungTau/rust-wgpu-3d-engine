//! The process-default host must draw the same cooked scene through its raw encodings.
#![cfg(all(target_vendor = "apple", target_os = "macos"))]

mod stream_textures;

#[test]
fn raw_cooked_textures_render_and_retire_with_compression_disabled() {
    stream_textures::run(stream_textures::Mode::Raw);
}
