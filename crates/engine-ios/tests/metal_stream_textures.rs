//! Opt-in native compressed textures on the real windowless macOS Metal host.
#![cfg(all(target_vendor = "apple", target_os = "macos"))]

mod stream_textures;

#[test]
fn native_cooked_textures_render_and_retire_under_the_host_gate() {
    stream_textures::run(stream_textures::Mode::Native);
}
