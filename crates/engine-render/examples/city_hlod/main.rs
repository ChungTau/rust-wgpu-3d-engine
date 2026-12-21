//! Run with cargo run -p engine-render --example city_hlod --locked --offline.

use std::time::Duration;

use engine_render::streaming::{
    geometry::{CityOptions, CityPlan},
    manifest::Limits,
};
use engine_render::{Engine, EngineConfig, FrameOutcome, GpuConfig};

mod fixture;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = EngineConfig {
        headless_size: (256, 144),
        ..EngineConfig::default()
    };
    let mut engine = Engine::new_headless(&GpuConfig::default(), config)?;
    fixture::populate(engine.scene_mut(), false);
    let options = CityOptions {
        cell_size: 16.0,
        ..CityOptions::default()
    };
    let plan = CityPlan::compile(fixture::ASSET, engine.scene(), options)?;
    let sidecar = plan.encode(Limits::default())?;
    let plan = CityPlan::decode(&sidecar, fixture::ASSET, options, Limits::default())?;
    let [group] = plan.groups() else {
        return Err("expected one city group".into());
    };
    let mut install = plan.stage(&mut engine)?;
    for (ordinal, distance) in [5.0, 6.0, 40.0].into_iter().enumerate() {
        engine.scene_mut().set_camera(fixture::camera(distance));
        let FrameOutcome::Rendered(stats) =
            install.render_frame(&mut engine, Duration::from_millis(ordinal as u64 * 16))?
        else {
            return Err("expected a submitted frame".into());
        };
        engine.context().wait_idle()?;
        println!(
            "distance={distance} draws={} triangles={} active={}",
            stats.draw_calls,
            stats.triangles,
            install.is_active()
        );
    }
    println!(
        "fine={} proxy={} sidecar_bytes={}",
        group.fine().triangle_count(),
        group.proxy().triangle_count(),
        sidecar.len()
    );
    install.restore(engine.scene_mut());
    Ok(())
}
