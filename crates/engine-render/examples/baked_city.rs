//! Offline sidecar baking and headless preview of the Rust baked-lighting path.
//!
//! cargo run -p engine-render --example baked_city --locked --offline -- bake alley.w3dbake
//! cargo run -p engine-render --example baked_city --locked --offline -- inspect alley.w3dbake
//! cargo run -p engine-render --example baked_city --locked --offline -- render alley.w3dbake alley.png dusk

use std::error::Error;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use engine_core::glam::{Mat4, Vec2, Vec3};
use engine_core::{
    AmbientLight, Camera, Color, DirectionalLight, Indices, MeshData, SkyGradient, StandardVertex,
};
use engine_render::baked::{
    AtlasChart, BakeConfig, BakeGrid, BakePlacement, BakeProbe, BakeState, BakeTriangle,
    BakedAsset, BakedLightingStatus, BakedPlacement, BakedReceiver, MeshSource, ProbeBox,
    TimeBlend, TimeOfDay, Uv1Corner, Uv1Triangle, bake,
};
use engine_render::{Engine, EngineConfig, GpuConfig, Material, Node};

const SIZE: [u32; 2] = [32, 16];

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args_os().skip(1);
    let Some(mode) = arguments.next() else {
        return Err(usage().into());
    };
    let Some(path) = arguments.next() else {
        return Err(usage().into());
    };
    let path = Path::new(&path);
    match mode.to_str() {
        Some("bake") if arguments.next().is_none() => {
            let asset = reference_alley()?;
            let writer = OpenOptions::new().write(true).create_new(true).open(path)?;
            let mut writer = BufWriter::new(writer);
            asset.write(&mut writer)?;
            writer.flush()?;
            println!(
                "Wrote {} bytes to {}",
                writer.get_ref().metadata()?.len(),
                path.display()
            );
            describe(&asset);
        }
        Some("inspect") if arguments.next().is_none() => {
            describe(&BakedAsset::read(BufReader::new(File::open(path)?))?);
        }
        Some("render") => {
            let output = arguments.next().ok_or_else(usage)?;
            let state = arguments.next().ok_or_else(usage)?;
            let time = match state.to_str() {
                Some("day") => TimeOfDay::Day,
                Some("dusk") => TimeOfDay::Dusk,
                Some("night") => TimeOfDay::Night,
                _ => return Err(usage().into()),
            };
            if arguments.next().is_some() {
                return Err(usage().into());
            }
            render_preview(path, Path::new(&output), time)?;
        }
        _ => return Err(usage().into()),
    }
    Ok(())
}

fn usage() -> &'static str {
    "usage: baked_city bake|inspect SIDECAR or baked_city render SIDECAR PNG day|dusk|night"
}

fn describe(asset: &BakedAsset) {
    let data = asset.data();
    println!(
        "Atlas {}×{}, {} placements, {} SH cells, {} reflection probes",
        data.atlas_size[0],
        data.atlas_size[1],
        data.placements.len(),
        data.sh_grid.as_ref().map_or(0, |grid| grid.cells.len()),
        data.probes.len()
    );
    if let Some(placement) = data.placements.first()
        && let Some(chart) = placement.charts.first()
    {
        let [x, y] = chart.origin;
        let [w, h] = chart.size;
        let [atlas_w, atlas_h] = data.atlas_size;
        let center = Vec2::new(
            (x as f32 + w as f32 * 0.5) / atlas_w as f32,
            (y as f32 + h as f32 * 0.5) / atlas_h as f32,
        );
        for state in [TimeOfDay::Day, TimeOfDay::Dusk, TimeOfDay::Night] {
            if let Some(rgb) = asset.atlas_irradiance(placement.id, 0, center, TimeBlend::at(state))
            {
                println!("Placement {} {state:?} irradiance/π {rgb:.4}", placement.id);
            }
        }
    }
}

fn alley_geometry() -> Result<(MeshData, [BakedPlacement; 2]), Box<dyn Error>> {
    let positions = [
        [-1.0, 0.0, -1.0],
        [-1.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 0.0, -1.0],
    ];
    let mesh = MeshData::from_standard_vertices(
        positions
            .into_iter()
            .zip([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
            .map(|(position, uv)| StandardVertex::new(position, [0.0, 1.0, 0.0], uv, [1.0; 4]))
            .collect(),
        Some(Indices::U16(vec![0, 1, 2, 0, 2, 3])),
    )?;
    let source = MeshSource::of(1, 1, &mesh)?;
    let floor = charted_quad(10, source, &mesh, Mat4::IDENTITY, 1);
    let facade_transform = Mat4::from_translation(Vec3::new(0.0, 1.0, -1.0))
        * Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let facade = charted_quad(11, source, &mesh, facade_transform, 17);
    Ok((mesh, [floor, facade]))
}

fn reference_alley() -> Result<BakedAsset, Box<dyn Error>> {
    let (mesh, [floor, facade]) = alley_geometry()?;
    let placements = [
        BakePlacement {
            placement: &floor,
            mesh: &mesh,
            albedo: Vec3::splat(0.65),
        },
        BakePlacement {
            placement: &facade,
            mesh: &mesh,
            albedo: Vec3::new(0.34, 0.21, 0.14),
        },
    ];
    let canopy = [
        BakeTriangle {
            positions: [
                Vec3::new(-1.0, 1.4, -1.0),
                Vec3::new(1.0, 1.4, -1.0),
                Vec3::new(1.0, 1.4, 0.0),
            ],
            albedo: Vec3::splat(0.08),
        },
        BakeTriangle {
            positions: [
                Vec3::new(-1.0, 1.4, -1.0),
                Vec3::new(1.0, 1.4, 0.0),
                Vec3::new(-1.0, 1.4, 0.0),
            ],
            albedo: Vec3::splat(0.08),
        },
    ];
    let states = [
        BakeState {
            sky: SkyGradient {
                zenith: Color::rgb(0.6, 0.8, 1.1),
                horizon: Color::WHITE,
                ground: Color::rgb(0.12, 0.09, 0.07),
            },
            sun_direction: Vec3::new(0.3, 0.6, 0.4),
            sun_radiance: Vec3::new(3.0, 2.7, 2.2),
        },
        BakeState {
            sky: SkyGradient {
                zenith: Color::rgb(0.05, 0.07, 0.18),
                horizon: Color::rgb(0.7, 0.25, 0.09),
                ground: Color::rgb(0.035, 0.02, 0.01),
            },
            sun_direction: Vec3::new(0.4, 0.1, 0.8),
            sun_radiance: Vec3::new(1.6, 0.6, 0.2),
        },
        BakeState {
            sky: SkyGradient::uniform(Color::rgb(0.008, 0.013, 0.035)),
            sun_direction: Vec3::Y,
            sun_radiance: Vec3::ZERO,
        },
    ];
    let grid = BakeGrid {
        origin: Vec3::new(-0.5, 0.6, -0.5),
        spacing: Vec3::ONE,
        dimensions: [2, 1, 2],
        enabled: None,
    };
    let probes = [BakeProbe {
        bounds: ProbeBox {
            id: 1,
            min: Vec3::new(-1.0, 0.0, -1.0),
            max: Vec3::new(1.0, 2.0, 1.0),
            center: Vec3::new(0.0, 0.75, 0.0),
            priority: 0,
            fade_distance: 0.5,
        },
        size: 4,
    }];
    let config = BakeConfig {
        atlas_size: SIZE,
        ..BakeConfig::default()
    };
    let asset = bake(config, &placements, &canopy, states, Some(grid), &probes)?;
    let floor_uv1 = asset.mesh_with_uv1(floor.id, floor.source, &mesh, floor.world_from_local)?;
    let facade_uv1 =
        asset.mesh_with_uv1(facade.id, facade.source, &mesh, facade.world_from_local)?;
    println!(
        "Verified two separate UV1 meshes at {}-byte and {}-byte strides",
        floor_uv1.layout.stride, facade_uv1.layout.stride
    );
    Ok(asset)
}

fn render_preview(sidecar: &Path, output: &Path, state: TimeOfDay) -> Result<(), Box<dyn Error>> {
    let asset = BakedAsset::read(BufReader::new(File::open(sidecar)?))?;
    let (mesh, placements) = alley_geometry()?;
    let mut engine = Engine::new_headless(&GpuConfig::default(), EngineConfig::default())?;
    let scene = engine.scene_mut();
    scene.set_baked_lighting_asset(Some(Arc::new(asset)));
    scene.set_baked_lighting_time(TimeBlend::at(state));
    scene.set_camera(Camera::default().looking_at(
        Vec3::new(2.7, 2.0, 3.2),
        Vec3::new(0.0, 0.55, -0.4),
        Vec3::Y,
    ));
    scene.set_ambient(AmbientLight::new(Color::WHITE, 0.0));
    scene.set_directional(DirectionalLight::new(Vec3::NEG_Y, Color::WHITE, 0.0));
    let mesh = scene.add_mesh(mesh)?;
    let mut receivers = Vec::new();
    for (record, color) in placements
        .into_iter()
        .zip([Color::rgb(0.65, 0.65, 0.65), Color::rgb(0.34, 0.21, 0.14)])
    {
        let material = scene.add_material(Material::pbr(color))?;
        let node =
            scene.add_node(Node::new(mesh, material).with_transform(record.world_from_local));
        receivers.push(scene.install_baked_receiver(
            scene.scoped(node),
            BakedReceiver::Atlas {
                placement: record.id,
                source: record.source,
            },
        )?);
    }
    let image = engine.render_to_image(320, 240)?;
    for receiver in receivers {
        let status = engine.renderer().baked_lighting_status(receiver.material);
        if status != Some(BakedLightingStatus::Atlas) {
            return Err(format!("baked atlas receiver fell back: {status:?}").into());
        }
    }
    let failures = engine.take_errors();
    if !failures.is_empty() {
        return Err(format!("preview failed: {failures:?}").into());
    }
    let target = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    let mut encoder = png::Encoder::new(BufWriter::new(target), image.width, image.height);
    encoder.set_color(png::ColorType::Rgba);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(&image.pixels)?;
    writer.finish()?;
    println!(
        "Rendered {state:?} using {:?}, {} baked GPU bytes, to {}",
        engine.context().adapter_info().backend,
        engine.renderer().baked_lighting_gpu_bytes(),
        output.display()
    );
    Ok(())
}

fn charted_quad(
    id: u64,
    source: MeshSource,
    mesh: &MeshData,
    world_from_local: Mat4,
    x: u32,
) -> BakedPlacement {
    let chart = AtlasChart {
        origin: [x, 1],
        size: [12, 12],
        padding: 1,
    };
    let uvs = [[x, 1], [x, 13], [x + 12, 13], [x + 12, 1]]
        .map(|[u, v]| Vec2::new(u as f32 / SIZE[0] as f32, v as f32 / SIZE[1] as f32));
    let triangles = mesh
        .triangles()
        .map(|indices| Uv1Triangle {
            chart: 0,
            corners: indices.map(|source_vertex| Uv1Corner {
                source_vertex,
                uv: uvs[source_vertex as usize],
            }),
        })
        .collect();
    BakedPlacement {
        id,
        source,
        world_from_local,
        charts: vec![chart],
        triangles,
    }
}
