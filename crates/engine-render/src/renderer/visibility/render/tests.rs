#![cfg(test)]

use super::*;
use crate::{Engine, EngineConfig, GpuConfig};

#[test]
fn visibility_programs_validate_with_each_supported_page_count() {
    let id = shader::identify().expect("forward shader sections");
    crate::shader::validate_wgsl("visibility ID", &id).unwrap();
    for pages in 1..=3 {
        let resolve = shader::resolve(pages).expect("forward shader sections");
        crate::shader::validate_wgsl("visibility PBR resolve", &resolve).unwrap();
    }
    assert!(shader::resolve(0).is_none());
    assert!(shader::resolve(4).is_none());
}

#[test]
fn device_creates_real_visibility_and_resolve_pipelines() {
    let mut config = GpuConfig::default();
    if cfg!(target_os = "macos") {
        config.backends = wgpu::Backends::METAL;
    }
    let engine = match Engine::new_headless(&config, EngineConfig::default()) {
        Ok(engine) => engine,
        Err(error) if std::env::var("W3D_REQUIRE_GPU").as_deref() != Ok("1") => {
            eprintln!("SKIPPED (no GPU): {error}");
            return;
        }
        Err(error) => panic!("required GPU: {error}"),
    };
    let device = engine.device();
    let layout = crate::pipeline::frame_layout(device);
    let mut cache = None;
    for count in 1..=3 {
        Pipelines::get(
            &mut cache,
            device,
            &layout,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            count,
        )
        .unwrap_or_else(|error| panic!("visibility pipelines for {count} pages: {error:?}"));
    }
}
