//! Small deterministic CPU reference baker for explicitly unwrapped scenes.

mod raster;

use std::collections::BTreeSet;

use engine_core::glam::{Vec2, Vec3};
use engine_core::{MeshData, Ray, ShIrradiance, SkyGradient, VertexFormat, VertexSemantic};

use super::asset::{atlas_pixels, validate_placements};
use super::lighting::{checked_probe_total, cube_texels, face_direction, grid_size};
use super::mesh::check_association;
use super::{
    BakedAsset, BakedAssetData, BakedError, BakedPlacement, MAX_PROBES, MAX_RADIANCE,
    MAX_TRIANGLES, ProbeBox, ReflectionProbe, ShGrid, valid_rgb,
};

const MAX_BAKE_RAY_TESTS: u64 = 100_000_000;
const MAX_BAKE_RAYS: u64 = 24_000_000;
const MAX_BAKE_MESH_BYTES: u64 = 128 << 20;
const SH_WIDTH: u32 = 32;
const SH_HEIGHT: u32 = 16;
const PROBE_TAPS: u32 = 8;

/// Reference baker configuration. Dimensions and work are capped.
#[derive(Clone, Copy, Debug)]
pub struct BakeConfig {
    /// Atlas width and height in texels.
    pub atlas_size: [u32; 2],
    /// Fixed cosine-weighted directions per covered atlas texel (1 to 64).
    pub hemisphere_samples: u32,
    /// Finite positive world-space surface ray offset.
    pub ray_epsilon: f32,
    /// Maximum worst-case ray/triangle tests including occlusion of hits.
    /// The implementation additionally applies its own fixed ceilings.
    pub max_ray_tests: u64,
}

impl Default for BakeConfig {
    fn default() -> Self {
        Self {
            atlas_size: [64, 64],
            hemisphere_samples: 16,
            ray_epsilon: 0.0001,
            max_ray_tests: 20_000_000,
        }
    }
}

/// One condition in the ordered day/dusk/night bake.
#[derive(Clone, Copy, Debug)]
pub struct BakeState {
    /// Linear sky and ground radiance for directions that escape the scene.
    pub sky: SkyGradient,
    /// World-space direction toward the directional light.
    pub sun_direction: Vec3,
    /// Linear Lambert outgoing radiance at unit cosine and unit diffuse
    /// reflectance. The artist controls its absolute scale.
    pub sun_radiance: Vec3,
}

impl BakeState {
    fn normalized(self) -> Result<Self, BakedError> {
        let sun = self.sun_direction.try_normalize();
        if !valid_rgb(self.sun_radiance)
            || !self.sun_direction.is_finite()
            || (self.sun_radiance != Vec3::ZERO && sun.is_none())
            || [self.sky.zenith, self.sky.horizon, self.sky.ground]
                .into_iter()
                .any(|color| !valid_rgb(Vec3::new(color.r, color.g, color.b)))
        {
            return Err(BakedError::Invalid("bake sky or directional light"));
        }
        Ok(Self {
            sun_direction: sun.unwrap_or(Vec3::Y),
            ..self
        })
    }
}

/// An unwrapped receiver, also included in the visibility scene.
#[derive(Clone, Copy, Debug)]
pub struct BakePlacement<'a> {
    /// Authored chart assignment for every source triangle.
    pub placement: &'a BakedPlacement,
    /// Original mesh before UV1 is added.
    pub mesh: &'a MeshData,
    /// Linear diffuse reflectance used when another surface sees this mesh.
    pub albedo: Vec3,
}

/// Extra opaque geometry that occludes rays without using atlas space.
#[derive(Clone, Copy, Debug)]
pub struct BakeTriangle {
    /// World-space triangle positions.
    pub positions: [Vec3; 3],
    /// Linear diffuse reflectance in [0, 1].
    pub albedo: Vec3,
}

/// World-space locations and optional enable mask for SH samples.
#[derive(Clone, Copy, Debug)]
pub struct BakeGrid<'a> {
    /// World-space position of the first sample.
    pub origin: Vec3,
    /// Positive spacing between samples.
    pub spacing: Vec3,
    /// X, Y and Z sample counts.
    pub dimensions: [u32; 3],
    /// True enables a sample, with X varying fastest. None enables every cell.
    pub enabled: Option<&'a [bool]>,
}

/// A box projection volume and cubemap resolution for the CPU baker.
#[derive(Clone, Copy, Debug)]
pub struct BakeProbe {
    /// Local influence and capture center.
    pub bounds: ProbeBox,
    /// Power-of-two base face size.
    pub size: u32,
}

/// Bakes three lighting states from authored atlas UVs, opaque visibility,
/// a sky and a directional light. Forward shading supplies direct receiver
/// lighting. This reference adds visible sky and one diffuse bounce from
/// directly lit geometry. Reflection mips use a deterministic widening
/// cone, while grid cells use the core SH projection.
pub fn bake(
    config: BakeConfig,
    placements: &[BakePlacement<'_>],
    occluders: &[BakeTriangle],
    states: [BakeState; 3],
    grid: Option<BakeGrid<'_>>,
    probes: &[BakeProbe],
) -> Result<BakedAsset, BakedError> {
    let pixels = atlas_pixels(config.atlas_size)?;
    let [day, dusk, night] = states;
    let states = [day.normalized()?, dusk.normalized()?, night.normalized()?];
    validate_placements(
        placements.iter().map(|item| item.placement),
        config.atlas_size,
    )?;
    let size = plan(config, placements, occluders, grid, probes)?;
    let world = World::new(config.ray_epsilon, placements, occluders, size.triangles)?;
    let atlas = raster::render(&world, config, pixels, placements, &states)?;
    let sh_grid = grid.map(|grid| world.bake_grid(grid, size.cells, &states));
    let probes = probes
        .iter()
        .map(|probe| world.bake_probe(*probe, &states))
        .collect();
    BakedAsset::new(BakedAssetData {
        atlas_size: config.atlas_size,
        atlas,
        placements: placements
            .iter()
            .map(|input| input.placement.clone())
            .collect(),
        sh_grid,
        probes,
    })
}

struct BakeSize {
    triangles: usize,
    cells: usize,
}

fn plan(
    config: BakeConfig,
    placements: &[BakePlacement<'_>],
    occluders: &[BakeTriangle],
    grid: Option<BakeGrid<'_>>,
    probes: &[BakeProbe],
) -> Result<BakeSize, BakedError> {
    if !(1..=64).contains(&config.hemisphere_samples)
        || !(1e-6..=0.1).contains(&config.ray_epsilon)
        || config.max_ray_tests == 0
    {
        return Err(BakedError::Invalid("bake configuration"));
    }
    let mut triangles = occluders.len();
    let mut source_bytes = 0;
    for input in placements {
        source_bytes += input.mesh.vertex_data.len() as u64;
        if source_bytes > MAX_BAKE_MESH_BYTES {
            return Err(BakedError::Limit("reference source mesh bytes"));
        }
        triangles = triangles.saturating_add(input.placement.triangles.len());
    }
    if triangles > MAX_TRIANGLES || probes.len() > MAX_PROBES {
        return Err(BakedError::Limit("reference triangles or probes"));
    }
    let atlas_rays =
        raster::plan(placements, config.atlas_size)? * u64::from(config.hemisphere_samples);
    let (cells, sh_rays) = match grid {
        Some(grid) => {
            let count = grid_size(grid.origin, grid.spacing, grid.dimensions)?;
            let enabled = match grid.enabled {
                Some(enabled) if enabled.len() == count => {
                    enabled.iter().filter(|&&value| value).count()
                }
                Some(_) => return Err(BakedError::Invalid("SH enable mask length")),
                None => count,
            };
            (count, enabled as u64 * u64::from(SH_WIDTH * SH_HEIGHT))
        }
        None => (0, 0),
    };
    let mut ids = BTreeSet::new();
    let mut probe_pixels = 0;
    let mut probe_rays = 0;
    for probe in probes {
        probe.bounds.validate()?;
        if !ids.insert(probe.bounds.id) {
            return Err(BakedError::Invalid("duplicate probe ID"));
        }
        let pixels = cube_texels(probe.size)?;
        probe_pixels = checked_probe_total(probe_pixels, pixels)?;
        let base = 6 * (probe.size as usize).pow(2);
        probe_rays += (base + (pixels - base) * PROBE_TAPS as usize) as u64;
    }
    let rays = 3 * (atlas_rays + sh_rays + probe_rays);
    let max_tests = config.max_ray_tests.min(MAX_BAKE_RAY_TESTS);
    if rays > MAX_BAKE_RAYS || 2 * rays * triangles as u64 > max_tests {
        return Err(BakedError::Limit("reference ray tests"));
    }
    Ok(BakeSize { triangles, cells })
}

struct World {
    triangles: Vec<Surface>,
    epsilon: f32,
}

#[derive(Clone, Copy)]
struct Surface {
    positions: [Vec3; 3],
    normals: [Vec3; 3],
    geometric_normal: Vec3,
    albedo: Vec3,
}

impl Surface {
    fn new(positions: [Vec3; 3], albedo: Vec3) -> Result<Self, BakedError> {
        let [a, b, c] = positions;
        let geometric_normal = (b - a)
            .cross(c - a)
            .try_normalize()
            .filter(|_| positions.iter().all(|p| p.is_finite()))
            .ok_or(BakedError::Invalid("degenerate world-space triangle"))?;
        if !valid_rgb(albedo) || !albedo.cmple(Vec3::ONE).all() {
            return Err(BakedError::Invalid("linear diffuse reflectance"));
        }
        Ok(Self {
            positions,
            normals: [geometric_normal; 3],
            geometric_normal,
            albedo,
        })
    }

    fn point(self, w: Vec3) -> Vec3 {
        self.positions[0] * w.x + self.positions[1] * w.y + self.positions[2] * w.z
    }

    fn normal(self, w: Vec3) -> Vec3 {
        (self.normals[0] * w.x + self.normals[1] * w.y + self.normals[2] * w.z)
            .normalize_or(self.geometric_normal)
    }
}

impl World {
    fn new(
        epsilon: f32,
        inputs: &[BakePlacement<'_>],
        extras: &[BakeTriangle],
        size: usize,
    ) -> Result<Self, BakedError> {
        let mut triangles = Vec::with_capacity(size);
        for input in inputs {
            let placement = input.placement;
            check_association(
                placement,
                placement.source,
                input.mesh,
                placement.world_from_local,
            )?;
            let transform = placement.world_from_local;
            let inverse_transpose = transform.inverse().transpose();
            let position_offset = input
                .mesh
                .layout
                .find(VertexSemantic::Position)
                .ok_or(BakedError::Invalid("source position attribute"))?
                .offset as usize;
            let normal_offset = input
                .mesh
                .layout
                .find(VertexSemantic::Normal)
                .filter(|attr| attr.format == VertexFormat::Float32x3)
                .map(|attr| attr.offset as usize);
            for triangle in input.mesh.triangles() {
                let positions = triangle.map(|v| {
                    transform.transform_point3(vertex_vec3(input.mesh, v, position_offset))
                });
                let mut surface = Surface::new(positions, input.albedo)?;
                if let Some(offset) = normal_offset {
                    for (normal, v) in surface.normals.iter_mut().zip(triangle) {
                        let original = vertex_vec3(input.mesh, v, offset);
                        *normal = inverse_transpose
                            .transform_vector3(original)
                            .try_normalize()
                            .ok_or(BakedError::Invalid("source normal"))?;
                    }
                }
                triangles.push(surface);
            }
        }
        for extra in extras {
            triangles.push(Surface::new(extra.positions, extra.albedo)?);
        }
        Ok(Self { triangles, epsilon })
    }

    fn intersect(&self, ray: Ray, excluded: Option<usize>) -> Option<(usize, f32)> {
        let mut closest = None;
        for (index, triangle) in self.triangles.iter().enumerate() {
            if Some(index) == excluded {
                continue;
            }
            let [a, b, c] = triangle.positions;
            if let Some(t) = ray.intersect_triangle(a, b, c)
                && t > 0.0
                && closest.is_none_or(|(_, distance)| t < distance)
            {
                closest = Some((index, t));
            }
        }
        closest
    }

    fn incoming(&self, ray: Ray, excluded: Option<usize>, state: BakeState) -> Vec3 {
        let Some((index, distance)) = self.intersect(ray, excluded) else {
            return state.sky.radiance(ray.direction);
        };
        let surface = self.triangles[index];
        let mut normal = surface.geometric_normal;
        if normal.dot(ray.direction) > 0.0 {
            normal = -normal;
        }
        let cosine = normal.dot(state.sun_direction).max(0.0);
        if cosine == 0.0 || state.sun_radiance == Vec3::ZERO {
            return Vec3::ZERO;
        }
        let origin = ray.at(distance) + normal * self.epsilon;
        let shadow = Ray::new(origin, state.sun_direction);
        if self.intersect(shadow, Some(index)).is_some() {
            return Vec3::ZERO;
        }
        surface.albedo * state.sun_radiance * cosine
    }

    fn bake_grid(&self, grid: BakeGrid<'_>, count: usize, states: &[BakeState; 3]) -> ShGrid {
        let [width, height, _] = grid.dimensions.map(|n| n as usize);
        let cells = (0..count)
            .map(|i| {
                if grid.enabled.is_some_and(|mask| !mask[i]) {
                    return None;
                }
                let coordinate = Vec3::new(
                    (i % width) as f32,
                    (i / width % height) as f32,
                    (i / (width * height)) as f32,
                );
                let center = grid.origin + grid.spacing * coordinate;
                Some(states.map(|state| {
                    ShIrradiance::from_fn(SH_WIDTH, SH_HEIGHT, |dir| {
                        self.incoming(Ray::new(center + dir * self.epsilon, dir), None, state)
                    })
                }))
            })
            .collect();
        ShGrid {
            origin: grid.origin,
            spacing: grid.spacing,
            dimensions: grid.dimensions,
            cells,
        }
    }

    fn bake_probe(&self, probe: BakeProbe, states: &[BakeState; 3]) -> ReflectionProbe {
        let center = probe.bounds.center;
        let max_mip = probe.size.ilog2();
        let texels = states.map(|state| {
            let mut result = Vec::new();
            for mip in 0..=max_mip {
                let size = probe.size >> mip;
                let roughness = mip as f32 / max_mip.max(1) as f32;
                for face in 0..6 {
                    for y in 0..size {
                        for x in 0..size {
                            let uv = (Vec2::new(x as f32, y as f32) + Vec2::splat(0.5))
                                * (2.0 / size as f32)
                                - Vec2::ONE;
                            let direction = face_direction(face, uv).normalize();
                            let rgb = if mip == 0 {
                                self.incoming(Ray::new(center, direction), None, state)
                            } else {
                                (0..PROBE_TAPS)
                                    .map(|i| {
                                        let tap = hemisphere(direction, i, PROBE_TAPS, roughness);
                                        self.incoming(Ray::new(center, tap), None, state)
                                    })
                                    .sum::<Vec3>()
                                    / PROBE_TAPS as f32
                            };
                            result.push(rgb.clamp(Vec3::ZERO, Vec3::splat(MAX_RADIANCE)));
                        }
                    }
                }
            }
            result
        });
        ReflectionProbe {
            bounds: probe.bounds,
            size: probe.size,
            texels,
        }
    }
}

fn vertex_vec3(mesh: &MeshData, vertex: u32, offset: usize) -> Vec3 {
    let start = vertex as usize * mesh.layout.stride as usize + offset;
    let field = &mesh.vertex_data[start..start + 12];
    Vec3::from_array(std::array::from_fn(|i| {
        let j = i * 4;
        f32::from_ne_bytes([field[j], field[j + 1], field[j + 2], field[j + 3]])
    }))
}

fn hemisphere(normal: Vec3, sample: u32, count: u32, radius_scale: f32) -> Vec3 {
    let (tangent, bitangent) = normal.any_orthonormal_pair();
    let v = (sample as f32 + 0.5) / count as f32;
    let radius = v.sqrt() * radius_scale;
    let angle = std::f32::consts::TAU * (sample.reverse_bits() as f32 * 2.328_306_4e-10);
    let (sin, cos) = angle.sin_cos();
    tangent * (radius * cos) + bitangent * (radius * sin) + normal * (1.0 - radius * radius).sqrt()
}
