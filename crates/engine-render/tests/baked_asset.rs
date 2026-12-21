//! Integration tests for static baked-lighting assets and the CPU reference.

use engine_core::glam::{Mat4, Vec2, Vec3};
use engine_core::{
    Color, Indices, MeshBuilder, MeshData, ShIrradiance, SkyGradient, VertexSemantic,
};
use engine_render::Scene;
use engine_render::baked::{
    AtlasChart, BakeConfig, BakeGrid, BakePlacement, BakeProbe, BakeState, BakeTriangle,
    BakedAsset, BakedAssetData, BakedError, BakedPlacement, MeshSource, ProbeBox, ReflectionProbe,
    ShGrid, TimeBlend, TimeOfDay, UV1_LOCATION, Uv1Corner, Uv1Triangle, bake,
};

const SIZE: [u32; 2] = [16, 16];
const DAY: TimeBlend = TimeBlend::at(TimeOfDay::Day);

fn room(seam: bool) -> (MeshData, BakedPlacement) {
    let mut mesh = MeshBuilder::new()
        .positions(&[
            [-1.0, 0.0, -1.0],
            [-1.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 0.0, -1.0],
        ])
        .normals(&[[0.0, 1.0, 0.0]; 4])
        .uvs(&[[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
        .colors(&[[0.8; 4]; 4])
        .tangents(&[[0.0; 4]; 4])
        .indices_u16(&[0, 1, 2, 0, 2, 3])
        .build()
        .unwrap();
    mesh.compute_tangents().unwrap();
    let (charts, uvs) = if seam {
        (
            vec![chart(1, 6), chart(9, 6)],
            [[[1, 1], [1, 9], [7, 9]], [[9, 1], [15, 9], [15, 1]]],
        )
    } else {
        (
            vec![chart(1, 8)],
            [[[1, 1], [1, 9], [9, 9]], [[1, 1], [9, 9], [9, 1]]],
        )
    };
    let triangles = mesh
        .triangles()
        .enumerate()
        .map(|(i, vertices)| Uv1Triangle {
            chart: if seam { i as u32 } else { 0 },
            corners: std::array::from_fn(|corner| Uv1Corner {
                source_vertex: vertices[corner],
                uv: Vec2::from_array(uvs[i][corner].map(|n| n as f32 / 16.0)),
            }),
        })
        .collect();
    let source = MeshSource::of(43, 7, &mesh).unwrap();
    (
        mesh,
        BakedPlacement {
            id: 20,
            source,
            world_from_local: Mat4::IDENTITY,
            charts,
            triangles,
        },
    )
}

fn chart(x: u32, width: u32) -> AtlasChart {
    AtlasChart {
        origin: [x, 1],
        size: [width, 8],
        padding: 1,
    }
}

fn bake_state(color: Color) -> BakeState {
    BakeState {
        sky: SkyGradient::uniform(color),
        sun_direction: Vec3::Y,
        sun_radiance: Vec3::ZERO,
    }
}

fn bake_config() -> BakeConfig {
    BakeConfig {
        atlas_size: SIZE,
        ..BakeConfig::default()
    }
}

fn raw(placements: Vec<BakedPlacement>) -> BakedAssetData {
    BakedAssetData {
        atlas_size: SIZE,
        atlas: std::array::from_fn(|_| vec![Vec3::ZERO; 256]),
        placements,
        sh_grid: None,
        probes: Vec::new(),
    }
}

fn boxes(id: u64, priority: i32) -> ProbeBox {
    ProbeBox {
        id,
        min: Vec3::NEG_ONE,
        max: Vec3::ONE,
        center: Vec3::ZERO,
        priority,
        fade_distance: 1.0,
    }
}

fn painted_probe(id: u64, priority: i32) -> ReflectionProbe {
    let colors = [
        Vec3::X,
        Vec3::Y,
        Vec3::Z,
        Vec3::ONE,
        Vec3::new(1.0, 1.0, 0.0),
        Vec3::new(1.0, 0.0, 1.0),
    ];
    let texels = (0..6)
        .flat_map(|face| [colors[face]; 4])
        .chain([Vec3::splat(2.0); 6])
        .collect::<Vec<_>>();
    ReflectionProbe {
        bounds: boxes(id, priority),
        size: 2,
        texels: [
            texels.clone(),
            texels.iter().map(|v| v * 0.5).collect(),
            texels.iter().map(|v| v * 0.1).collect(),
        ],
    }
}

fn close(actual: Vec3, expected: Vec3, epsilon: f32) {
    assert!(
        actual.abs_diff_eq(expected, epsilon),
        "{actual:?} != {expected:?}"
    );
}

#[test]
fn reference_bake_round_trips_deterministically_and_blends_linear_hdr() {
    let (mesh, placement) = room(false);
    let srgb_dusk = Color::from_srgb(0.5, 0.5, 0.5, 1.0);
    let states = [
        bake_state(Color::WHITE),
        bake_state(srgb_dusk),
        bake_state(Color::rgb(0.0, 0.0, 2.0)),
    ];
    let run = || {
        bake(
            bake_config(),
            &[BakePlacement {
                placement: &placement,
                mesh: &mesh,
                albedo: Vec3::ONE,
            }],
            &[],
            states,
            Some(BakeGrid {
                origin: Vec3::Y * 2.0,
                spacing: Vec3::ONE,
                dimensions: [2, 1, 1],
                enabled: Some(&[true, false]),
            }),
            &[BakeProbe {
                bounds: ProbeBox {
                    center: Vec3::Y * 2.0,
                    min: Vec3::Y,
                    max: Vec3::new(1.0, 3.0, 1.0),
                    ..boxes(9, 0)
                },
                size: 4,
            }],
        )
    };
    // The capture center must also lie strictly inside X and Z.
    assert!(matches!(run(), Err(BakedError::Invalid("probe box"))));
    let run = || {
        bake(
            bake_config(),
            &[BakePlacement {
                placement: &placement,
                mesh: &mesh,
                albedo: Vec3::ONE,
            }],
            &[],
            states,
            Some(BakeGrid {
                origin: Vec3::Y * 2.0,
                spacing: Vec3::ONE,
                dimensions: [2, 1, 1],
                enabled: Some(&[true, false]),
            }),
            &[BakeProbe {
                bounds: ProbeBox {
                    center: Vec3::Y * 2.0,
                    min: Vec3::new(-1.0, 1.0, -1.0),
                    max: Vec3::new(1.0, 3.0, 1.0),
                    ..boxes(9, 0)
                },
                size: 4,
            }],
        )
        .unwrap()
    };
    let asset = run();
    let encoded = asset.to_bytes().unwrap();
    assert_eq!(encoded, run().to_bytes().unwrap());
    assert_eq!(encoded.get(..16), Some(&b"W3DBAKE\0\x01\0\0\0\0\0\0\0"[..]));
    assert_eq!(BakedAsset::from_bytes(&encoded).unwrap(), asset);
    assert_eq!(BakedAsset::read(encoded.as_slice()).unwrap(), asset);
    // (1,1) is a chart corner: the sampler uses a mix of interior and gutter taps.
    let uv = Vec2::splat(1.0 / 16.0);
    close(
        asset.atlas_irradiance(20, 0, uv, DAY).unwrap(),
        Vec3::ONE,
        1e-6,
    );
    let midpoint = TimeBlend::between(TimeOfDay::Day, TimeOfDay::Dusk, 0.5).unwrap();
    let expected = Vec3::ONE.lerp(srgb_dusk.rgb_vec3(), 0.5);
    close(
        asset.atlas_irradiance(20, 0, uv, midpoint).unwrap(),
        expected,
        1e-6,
    );
    close(
        asset
            .atlas_irradiance(20, 0, uv, TimeBlend::at(TimeOfDay::Night))
            .unwrap(),
        Vec3::Z * 2.0,
        1e-6,
    );
    assert_eq!(asset.data().atlas[0][15], Vec3::ZERO);
    assert_eq!(asset.data().probes[0].texels[0].len(), 6 * (16 + 4 + 1));
    assert!(asset.data().sh_grid.as_ref().unwrap().cells[1].is_none());
    assert!(TimeBlend::between(TimeOfDay::Day, TimeOfDay::Night, 0.5).is_err());
    assert!(TimeBlend::between(TimeOfDay::Night, TimeOfDay::Dusk, 0.5).is_err());
    assert!(TimeBlend::between(TimeOfDay::Dusk, TimeOfDay::Night, f32::NAN).is_err());
}

#[test]
fn occluding_roof_darkens_the_room_and_only_hits_bounce_direct_light() {
    let (mesh, placement) = room(false);
    let inputs = [BakePlacement {
        placement: &placement,
        mesh: &mesh,
        albedo: Vec3::ONE,
    }];
    let roof = [
        BakeTriangle {
            positions: [
                Vec3::new(-10.0, 1.0, -10.0),
                Vec3::new(10.0, 1.0, -10.0),
                Vec3::new(10.0, 1.0, 10.0),
            ],
            albedo: Vec3::X,
        },
        BakeTriangle {
            positions: [
                Vec3::new(-10.0, 1.0, -10.0),
                Vec3::new(10.0, 1.0, 10.0),
                Vec3::new(-10.0, 1.0, 10.0),
            ],
            albedo: Vec3::X,
        },
    ];
    let sample = |roof: &[BakeTriangle], state| {
        let asset = bake(bake_config(), &inputs, roof, [state; 3], None, &[]).unwrap();
        asset
            .atlas_irradiance(20, 0, Vec2::splat(0.3), DAY)
            .unwrap()
    };
    close(sample(&[], bake_state(Color::WHITE)), Vec3::ONE, 1e-6);
    assert!(sample(&roof, bake_state(Color::WHITE)).max_element() < 0.2);
    let bright_sun = BakeState {
        sun_radiance: Vec3::splat(5.0),
        ..bake_state(Color::BLACK)
    };
    close(sample(&[], bright_sun), Vec3::ZERO, 1e-6);
    let angled_sun = BakeState {
        sun_direction: Vec3::new(1.0, -0.05, 0.0),
        ..bright_sun
    };
    let bounce = sample(&roof, angled_sun);
    assert!(bounce.x > 0.2, "{bounce:?}");
    assert_eq!(bounce.y, 0.0);
    assert_eq!(bounce.z, 0.0);
    let capped = BakeConfig {
        max_ray_tests: 1,
        ..bake_config()
    };
    assert!(matches!(
        bake(capped, &inputs, &roof, [bright_sun; 3], None, &[]),
        Err(BakedError::Limit("reference ray tests"))
    ));
}

#[test]
fn authored_seam_splits_only_required_corners_and_preserves_bytes() {
    let (mesh, association) = room(true);
    let asset = BakedAsset::new(raw(vec![association.clone()])).unwrap();
    let copy = asset
        .mesh_with_uv1(20, association.source, &mesh, Mat4::IDENTITY)
        .unwrap();
    let attr = copy.layout.find(VertexSemantic::TexCoord(1)).unwrap();
    assert_eq!(
        (attr.shader_location, attr.offset),
        (UV1_LOCATION, mesh.layout.stride)
    );
    assert_eq!(copy.layout.stride, mesh.layout.stride + 8);
    assert_eq!(
        copy.layout.attributes[..mesh.layout.attributes.len()],
        mesh.layout.attributes
    );
    assert_eq!(copy.indices, Some(Indices::U16(vec![0, 1, 2, 4, 5, 3])));
    assert_eq!(copy.vertex_count, 6);
    assert_eq!(copy.bounds(), mesh.bounds());
    for (vertex, source) in copy
        .vertex_data
        .chunks_exact(copy.layout.stride as usize)
        .zip([0, 1, 2, 3, 0, 2])
    {
        let stride = mesh.layout.stride as usize;
        assert_eq!(
            &vertex[..stride],
            &mesh.vertex_data[source * stride..(source + 1) * stride]
        );
    }
    let uv = copy
        .read_attribute::<[f32; 2]>(VertexSemantic::TexCoord(1))
        .unwrap()
        .collect::<Vec<_>>();
    assert_eq!(uv[4], association.triangles[1].corners[0].uv.to_array());
    assert_ne!(uv[0], uv[4]);

    let mut scene = Scene::new();
    let foreign = Scene::new();
    let handle = scene.add_mesh(mesh.clone()).unwrap();
    let saved = scene.scoped(handle);
    assert!(
        asset
            .scene_mesh_with_uv1(20, association.source, &scene, saved, Mat4::IDENTITY)
            .is_ok()
    );
    assert!(matches!(
        asset.scene_mesh_with_uv1(20, association.source, &foreign, saved, Mat4::IDENTITY),
        Err(BakedError::StaleSource)
    ));
    scene.remove_mesh(handle).unwrap();
    scene.add_mesh(mesh.clone()).unwrap();
    assert!(matches!(
        asset.scene_mesh_with_uv1(20, association.source, &scene, saved, Mat4::IDENTITY),
        Err(BakedError::StaleSource)
    ));
    assert!(matches!(
        asset.mesh_with_uv1(
            20,
            association.source,
            &mesh,
            Mat4::from_translation(Vec3::X)
        ),
        Err(BakedError::StaleSource)
    ));
    let revision = MeshSource::of(
        association.source.id,
        association.source.revision + 1,
        &mesh,
    )
    .unwrap();
    assert!(matches!(
        asset.mesh_with_uv1(20, revision, &mesh, Mat4::IDENTITY),
        Err(BakedError::StaleSource)
    ));
    let mut modified = mesh;
    modified.indices = Some(Indices::U32(vec![0, 1, 2, 0, 2, 3]));
    assert!(matches!(
        asset.mesh_with_uv1(20, association.source, &modified, Mat4::IDENTITY),
        Err(BakedError::StaleSource)
    ));
    assert!(MeshSource::of(43, 7, &copy).is_err());
}

#[test]
fn importer_rejects_bad_rectangles_uvs_and_checked_binary_lengths() {
    let (_, placement) = room(false);
    let mut bad = placement.clone();
    bad.charts[0].padding = 0;
    assert!(BakedAsset::new(raw(vec![bad])).is_err());
    let mut bad = placement.clone();
    bad.charts.push(bad.charts[0]);
    assert!(BakedAsset::new(raw(vec![bad])).is_err());
    let mut bad = placement.clone();
    bad.triangles[0].corners[0].uv = Vec2::ZERO;
    assert!(BakedAsset::new(raw(vec![bad])).is_err());
    let mut bad = placement.clone();
    // Both triangles overlap in positive area even without relying on
    // whether a raster sample falls inside the overlap.
    bad.triangles[1].corners[2].uv = Vec2::new(0.0626, 0.0630);
    assert!(BakedAsset::new(raw(vec![bad])).is_err());
    let mut data = raw(vec![placement]);
    data.probes.push(painted_probe(1, 0));
    data.sh_grid = Some(ShGrid {
        origin: Vec3::ZERO,
        spacing: Vec3::ONE,
        dimensions: [1, 1, 1],
        cells: vec![Some([ShIrradiance::default(); 3])],
    });
    let valid = BakedAsset::new(data.clone()).unwrap().to_bytes().unwrap();
    data.atlas[0][0] = Vec3::splat(-0.001);
    assert!(BakedAsset::new(data.clone()).is_err());
    data.atlas[0][0] = Vec3::ZERO;
    data.probes[0].texels[2].pop();
    assert!(BakedAsset::new(data).is_err());
    for length in [0, 15, 79, 80, valid.len() - 1] {
        assert!(BakedAsset::from_bytes(&valid[..length]).is_err());
    }
    for offset in [0, 8, 12, 16, 24, 32, 40, 48, 56, 64, 72] {
        let mut corrupt = valid.clone();
        corrupt[offset] ^= 0x80;
        assert!(
            BakedAsset::from_bytes(&corrupt).is_err(),
            "header byte {offset}"
        );
    }
    let mut trailing = valid.clone();
    trailing.push(0);
    assert!(BakedAsset::from_bytes(&trailing).is_err());
    assert!(BakedAsset::read(trailing.as_slice()).is_err());
    let mut enormous = valid;
    enormous[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(matches!(
        BakedAsset::read(enormous.as_slice()),
        Err(BakedError::Limit("sidecar bytes"))
    ));
}

#[test]
fn sh_neighbors_and_missing_cells_share_weight_with_global_ibl() {
    let white = ShIrradiance::from_fn(96, 48, |_| Vec3::ONE);
    let grid = ShGrid {
        origin: Vec3::new(1.0, 2.0, 3.0),
        spacing: Vec3::new(2.0, 4.0, 6.0),
        dimensions: [2, 2, 2],
        cells: (0..8)
            .map(|cell| (cell != 7).then_some([white, white.scaled(2.0), white.scaled(4.0)]))
            .collect(),
    };
    let point = grid.origin + grid.spacing * 0.5;
    let time = TimeBlend::between(TimeOfDay::Dusk, TimeOfDay::Night, 0.25).unwrap();
    let (blended, global) = grid.blend_at(point, time);
    assert_eq!(global, 0.125);
    for normal in [Vec3::X, Vec3::NEG_Y, Vec3::Z] {
        close(blended.irradiance(normal), Vec3::splat(2.5 * 0.875), 0.002);
    }
    assert_eq!(grid.blended_cells(time).last(), Some(None));
    let outside = grid.origin - grid.spacing;
    assert_eq!(grid.blend_at(outside, time).1, 1.0);
    assert_eq!(grid.blend_at(Vec3::NAN, time).1, 1.0);
    let mut asset = raw(Vec::new());
    asset.sh_grid = Some(grid);
    let asset = BakedAsset::new(asset).unwrap();
    close(
        asset.sh_irradiance(point, Vec3::Y, time, Vec3::X),
        Vec3::splat(2.5 * 0.875) + Vec3::X * 0.125,
        0.002,
    );
}

#[test]
fn probe_conventions_box_exit_priority_falloff_and_roughness() {
    let probe = painted_probe(1, 0);
    let axes = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ];
    for (i, axis) in axes.into_iter().enumerate() {
        close(
            probe.sample(axis, 0.0, DAY).unwrap(),
            probe.texels[0][i * 4],
            1e-6,
        );
        close(
            probe.sample(axis, 0.5, DAY).unwrap(),
            probe.texels[0][i * 4].lerp(Vec3::splat(2.0), 0.5),
            1e-6,
        );
    }
    let mut orientation = probe.clone();
    orientation.texels[0][0] = Vec3::splat(3.0);
    close(
        orientation
            .sample(Vec3::new(1.0, 0.5, 0.5), 0.0, DAY)
            .unwrap(),
        Vec3::splat(3.0),
        1e-6,
    );
    let bounds = ProbeBox {
        center: Vec3::new(0.0, 0.25, 0.0),
        ..probe.bounds
    };
    let corrected = bounds
        .projected_direction(Vec3::new(0.0, 0.75, 0.0), Vec3::X)
        .unwrap();
    close(corrected, Vec3::new(1.0, 0.5, 0.0).normalize(), 1e-6);
    close(
        bounds.projected_direction(Vec3::X, Vec3::X).unwrap(),
        Vec3::new(1.0, -0.25, 0.0).normalize(),
        1e-6,
    );
    assert!(bounds.projected_direction(Vec3::ZERO, Vec3::ZERO).is_none());
    assert!(bounds.projected_direction(Vec3::Y * 2.0, Vec3::Z).is_none());

    let mut data = raw(Vec::new());
    data.probes = vec![
        painted_probe(4, 3),
        painted_probe(5, 1),
        painted_probe(3, 3),
    ];
    let asset = BakedAsset::new(data).unwrap();
    let [first, second] = asset.select_probes(Vec3::ZERO, Vec3::X).0;
    assert_eq!((first.unwrap().index, second.unwrap().index), (2, 0));
    let (pair, global) = asset.select_probes(Vec3::Y * 0.75, Vec3::X);
    assert_eq!(pair[0].unwrap().weight, 0.25);
    assert_eq!(pair[1].unwrap().weight, 0.25);
    assert_eq!(global, 0.5);
    close(
        asset.reflection(Vec3::Y * 0.75, Vec3::X, 1.0, DAY, Vec3::Y),
        Vec3::ONE + Vec3::Y * 0.5,
        1e-6,
    );
}

#[test]
fn constant_sky_survives_offline_sh_projection_and_prefiltering() {
    let skies = [Color::WHITE, Color::rgb(0.25, 0.5, 0.75), Color::BLACK];
    let asset = bake(
        BakeConfig {
            atlas_size: [1, 1],
            ..bake_config()
        },
        &[],
        &[],
        skies.map(bake_state),
        Some(BakeGrid {
            origin: Vec3::ZERO,
            spacing: Vec3::ONE,
            dimensions: [1, 1, 1],
            enabled: None,
        }),
        &[BakeProbe {
            bounds: boxes(1, 0),
            size: 4,
        }],
    )
    .unwrap();
    for (color, state) in skies
        .into_iter()
        .zip([TimeOfDay::Day, TimeOfDay::Dusk, TimeOfDay::Night])
    {
        let time = TimeBlend::at(state);
        let expected = color.rgb_vec3();
        for normal in [Vec3::X, Vec3::Y, Vec3::NEG_Z] {
            close(
                asset.sh_irradiance(Vec3::ZERO, normal, time, Vec3::Z),
                expected,
                0.003,
            );
        }
        for direction in [Vec3::X, Vec3::Y, Vec3::NEG_Z, Vec3::ONE] {
            for roughness in [0.0, 0.25, 1.0] {
                close(
                    asset.reflection(Vec3::ZERO, direction, roughness, time, Vec3::Z),
                    expected,
                    1e-6,
                );
            }
        }
    }
}
