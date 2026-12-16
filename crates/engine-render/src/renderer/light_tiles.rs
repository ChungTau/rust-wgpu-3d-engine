//! Tiled light culling: a compute pass that finds, for each 16 × 16 pixel
//! tile of the target, the local lights that can reach it.
//!
//! It runs after the depth prepass. One workgroup per tile reads the
//! prepass depth of its pixels (every sample of a multisampled buffer) for
//! the tile's nearest and farthest depth, then tests every light's range
//! sphere against the tile's frustum twice: once bounded by those depths
//! (for fragments inside them, which is every fragment of a surface the
//! prepass drew) and once from the near plane to infinity (for the rest:
//! blended and custom surfaces, which the prepass does not draw). Each test
//! sets a bit per light; the shaders loop over the set bits.
//!
//! Each tile is five texels of an `Rgba32Uint` texture, `tiles_x * 5` wide:
//! texels 0-1 are the bits of the bounded test (lights 0-255), texels 2-3
//! those of the unbounded one, and texel 4 holds the nearest and farthest
//! depth as `f32` bits.
//!
//! The tests are conservative: a light is left out only when its sphere,
//! grown by a small margin for rounding, lies outside one of the tile's
//! planes. Lights shade nothing outside their range, so a frame shades the
//! same with and without the tiles.
//!
//! Only the threads that test a light work out the tile's planes, and a
//! frame without local lights skips the pass: its shaders do not read the
//! tiles (`frame.local_light_count.y` is 0), so the texture keeps whatever
//! an earlier frame left in it.

use crate::error::ShaderError;
use crate::postfx::ComputeTask;
use crate::uniforms::{LocalLightRecord, MAX_TILED_LIGHTS};
use bytemuck::{Pod, Zeroable};

use super::{FeatureJobs, FeatureResults, FeatureTask, TaskJob};

/// The width and height of a light tile, in pixels.
pub(crate) const LIGHT_TILE_SIZE: u32 = 16;
/// Texels per tile in the tile texture.
pub(crate) const TILE_TEXELS: u32 = 5;

/// The lights of tiled shading (`TiledLights` in WGSL): the frame's local
/// lights, nearest first, the first [`MAX_LOCAL_LIGHTS`](crate::MAX_LOCAL_LIGHTS)
/// in the same order as `FrameGlobals::local_lights`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct TiledLights {
    pub lights: [LocalLightRecord; MAX_TILED_LIGHTS],
}

/// The parameters of the culling pass (`TileParams` in WGSL).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct TileParams {
    /// World-from-clip.
    inv_view_proj: [[f32; 4]; 4],
    /// View-from-world.
    view: [[f32; 4]; 4],
    /// Camera position (xyz).
    camera: [f32; 4],
    /// Target width and height, tiles per row, number of lights.
    size: [u32; 4],
}

const TILE_WGSL: &str = r#"
struct LocalLight {
    position_range: vec4<f32>,
    color_cone_scale: vec4<f32>,
    direction_cone_offset: vec4<f32>,
};

struct TiledLights {
    lights: array<LocalLight, MAX_TILED_LIGHTSu>,
};

struct TileParams {
    inv_view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    camera: vec4<f32>,
    // Width, height, tiles per row, number of lights.
    size: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: TileParams;
@group(0) @binding(1) var<uniform> tiled: TiledLights;
@group(0) @binding(2) var depth: SOURCE;
@group(0) @binding(3) var tiles: texture_storage_2d<rgba32uint, write>;

const TILE: u32 = 16u;

var<workgroup> nearest: atomic<u32>;
var<workgroup> farthest: atomic<u32>;
var<workgroup> bounded: array<atomic<u32>, 8>;
var<workgroup> unbounded: array<atomic<u32>, 8>;

fn load_range(p: vec2<i32>) -> vec2<f32> {
    LOAD
}

// The world position of a point of the target (pixels) at depth `z`.
fn unproject(pixel: vec2<f32>, z: f32) -> vec3<f32> {
    let size = vec2<f32>(params.size.xy);
    let ndc = vec2<f32>(pixel.x / size.x * 2.0 - 1.0, 1.0 - pixel.y / size.y * 2.0);
    let p = params.inv_view_proj * vec4<f32>(ndc, z, 1.0);
    return p.xyz / p.w;
}

// The plane through the edge from `a` to `b` of the tile (pixels), facing
// the point `inside` (world).
fn side(a: vec2<f32>, b: vec2<f32>, inside: vec3<f32>) -> vec4<f32> {
    let p = unproject(a, 0.0);
    let q = unproject(b, 0.0);
    let r = unproject(a, 0.5);
    var n = normalize(cross(q - p, r - p));
    if dot(n, inside - p) < 0.0 {
        n = -n;
    }
    return vec4<f32>(n, -dot(n, p));
}

// The view depth (distance in front of the camera) at depth `z`.
fn view_depth(z: f32) -> f32 {
    let p = unproject(vec2<f32>(params.size.xy) * 0.5, z);
    return -(params.view * vec4<f32>(p, 1.0)).z;
}

@compute @workgroup_size(16, 16)
fn build(
    @builtin(workgroup_id) tile: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
) {
    if index == 0u {
        atomicStore(&nearest, 0x7f800000u);
    }
    workgroupBarrier();
    let pixel = tile.xy * TILE + local.xy;
    if all(pixel < params.size.xy) {
        let range = load_range(vec2<i32>(pixel));
        // Depths are not negative, so their bits order like the values.
        atomicMin(&nearest, bitcast<u32>(max(range.x, 0.0)));
        atomicMax(&farthest, bitcast<u32>(max(range.y, 0.0)));
    }
    workgroupBarrier();

    // Thread i tests lights i, i + 256, ...: only those with a light need
    // the tile's planes and depths.
    if index < params.size.w {
        test_lights(tile.xy, index);
    }
    workgroupBarrier();

    if index < 5u {
        var texel: vec4<u32>;
        if index < 4u {
            for (var c = 0u; c < 4u; c++) {
                let w = (index % 2u) * 4u + c;
                if index < 2u {
                    texel[c] = atomicLoad(&bounded[w]);
                } else {
                    texel[c] = atomicLoad(&unbounded[w]);
                }
            }
        } else {
            texel = vec4<u32>(atomicLoad(&nearest), atomicLoad(&farthest), 0u, 0u);
        }
        textureStore(tiles, vec2<u32>(tile.x * 5u + index, tile.y), texel);
    }
}

// Sets the bits of the lights `index`, `index + 256`, ... that can reach
// `tile`, once its nearest and farthest depth are known.
fn test_lights(tile: vec2<u32>, index: u32) {
    let lo = vec2<f32>(tile * TILE);
    let hi = vec2<f32>(min((tile + vec2<u32>(1u)) * TILE, params.size.xy));
    let centre = unproject((lo + hi) * 0.5, 0.25);
    let planes = array<vec4<f32>, 4>(
        side(lo, vec2<f32>(hi.x, lo.y), centre),
        side(vec2<f32>(hi.x, lo.y), hi, centre),
        side(hi, vec2<f32>(lo.x, hi.y), centre),
        side(vec2<f32>(lo.x, hi.y), lo, centre),
    );
    let z0 = bitcast<f32>(atomicLoad(&nearest));
    let z1 = bitcast<f32>(atomicLoad(&farthest));
    let near_depth = view_depth(z0);
    // A tile whose farthest depth is the far plane has no far bound.
    let far_depth = select(view_depth(z1), 3.4e38, z1 >= 1.0);

    for (var i = index; i < params.size.w; i += TILE * TILE) {
        let light = tiled.lights[i];
        let position = light.position_range.xyz;
        let range = light.position_range.w;
        let word = i / 32u;
        let bit = 1u << (i % 32u);
        if range <= 0.0 {
            atomicOr(&bounded[word], bit);
            atomicOr(&unbounded[word], bit);
            continue;
        }
        // Grown for rounding in the planes and in the shaders' positions.
        let r = range * 1.001
            + 1e-3 * (distance(position, params.camera.xyz) + range) + 1e-4;
        var outside = false;
        for (var k = 0u; k < 4u; k++) {
            outside = outside || dot(planes[k].xyz, position) + planes[k].w < -r;
        }
        if outside {
            continue;
        }
        atomicOr(&unbounded[word], bit);
        let d = -(params.view * vec4<f32>(position, 1.0)).z;
        if d + r >= near_depth && d - r <= far_depth {
            atomicOr(&bounded[word], bit);
        }
    }
}
"#;

fn tile_wgsl(multisampled: bool) -> String {
    let (source, load) = if multisampled {
        (
            "texture_depth_multisampled_2d",
            "var range = vec2<f32>(1.0, 0.0);
    for (var s = 0u; s < textureNumSamples(depth); s++) {
        let d = textureLoad(depth, p, i32(s));
        range = vec2<f32>(min(range.x, d), max(range.y, d));
    }
    return range;",
        )
    } else {
        (
            "texture_depth_2d",
            "let d = textureLoad(depth, p, 0);
    return vec2<f32>(d, d);",
        )
    };
    TILE_WGSL
        .replace("MAX_TILED_LIGHTS", &MAX_TILED_LIGHTS.to_string())
        .replace("SOURCE", source)
        .replace("LOAD", load)
}

/// Whether `device` can run the culling pass: compute shaders with
/// 256-invocation workgroups and a storage texture.
pub(super) fn supported(device: &wgpu::Device) -> bool {
    let limits = device.limits();
    limits.max_storage_textures_per_shader_stage >= 1
        && limits.max_compute_invocations_per_workgroup >= LIGHT_TILE_SIZE * LIGHT_TILE_SIZE
        && limits.max_compute_workgroup_size_x >= LIGHT_TILE_SIZE
        && limits.max_compute_workgroup_size_y >= LIGHT_TILE_SIZE
        && limits.max_uniform_buffer_binding_size as usize >= std::mem::size_of::<TiledLights>()
}

/// The number of tiles across and down a target.
pub(crate) fn tile_counts(size: (u32, u32)) -> (u32, u32) {
    (
        size.0.div_ceil(LIGHT_TILE_SIZE),
        size.1.div_ceil(LIGHT_TILE_SIZE),
    )
}

/// The tile texture of one target size.
struct Tiles {
    size: (u32, u32),
    view: wgpu::TextureView,
    id: u64,
}

/// The culling pass and its resources.
pub(crate) struct LightTiles {
    tasks: [ComputeTask; 2],
    layouts: [wgpu::BindGroupLayout; 2],
    params: wgpu::Buffer,
    /// The lights, bound by the culling pass and by `@group(3)`.
    pub lights: wgpu::Buffer,
    tiles: Option<Tiles>,
    /// The pass's bind group and what it binds: depth generation and
    /// variant, tile texture id.
    group: Option<((u64, u64), wgpu::BindGroup)>,
    next_id: u64,
}

/// A [`LightTiles`] whose pipelines are being created
/// ([`super::Renderer::with_feature_passes`]).
pub(crate) struct LightTilesPlan {
    layouts: [wgpu::BindGroupLayout; 2],
    tasks: [TaskJob; 2],
}

impl LightTiles {
    /// Makes the bind group layouts and describes the culling pipelines
    /// (made by [`LightTilesPlan::finish`]).
    pub(super) fn plan(device: &wgpu::Device, jobs: &mut FeatureJobs) -> LightTilesPlan {
        let layout = |multisampled| {
            let uniform = |binding, size: usize| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(size as u64),
                },
                count: None,
            };
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("engine light tiles"),
                entries: &[
                    uniform(0, std::mem::size_of::<TileParams>()),
                    uniform(1, std::mem::size_of::<TiledLights>()),
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba32Uint,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            })
        };
        let layouts = [layout(false), layout(true)];
        let mut task = |multisampled: bool, layout: &wgpu::BindGroupLayout| {
            jobs.task(FeatureTask {
                label: "engine light tiles",
                wgsl: tile_wgsl(multisampled),
                entry_point: "build",
                layouts: vec![layout.clone()],
            })
        };
        let tasks = [task(false, &layouts[0]), task(true, &layouts[1])];
        LightTilesPlan { layouts, tasks }
    }
}

impl LightTilesPlan {
    /// The culling pass, once its pipelines were created: the first error
    /// in the order single-sampled, multisampled depth.
    pub(super) fn finish(
        self,
        device: &wgpu::Device,
        created: &mut FeatureResults,
    ) -> Result<LightTiles, ShaderError> {
        let label = "engine light tiles";
        let tasks = [
            created.task(self.tasks[0], label)?,
            created.task(self.tasks[1], label)?,
        ];
        let layouts = self.layouts;
        let buffer = |label, size: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Ok(LightTiles {
            tasks,
            layouts,
            params: buffer(
                "engine light tile params",
                std::mem::size_of::<TileParams>(),
            ),
            lights: buffer("engine tiled lights", std::mem::size_of::<TiledLights>()),
            tiles: None,
            group: None,
            next_id: 1,
        })
    }
}

impl LightTiles {
    /// Makes sure the tile texture fits `size` and returns its id.
    pub(crate) fn prepare(&mut self, device: &wgpu::Device, size: (u32, u32)) -> u64 {
        if let Some(tiles) = self.tiles.as_ref().filter(|t| t.size == size) {
            return tiles.id;
        }
        {
            let (x, y) = tile_counts(size);
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("engine light tiles"),
                size: wgpu::Extent3d {
                    width: x * TILE_TEXELS,
                    height: y,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Uint,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            self.tiles = Some(Tiles {
                size,
                view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
                id: self.next_id,
            });
            self.next_id += 1;
            self.group = None;
        }
        self.next_id - 1
    }

    /// The tile texture, after [`LightTiles::prepare`].
    pub(crate) fn view(&self) -> Option<&wgpu::TextureView> {
        self.tiles.as_ref().map(|t| &t.view)
    }

    /// Stages the lights; call every frame the tiles are used.
    pub(crate) fn stage_lights(
        &self,
        uploads: &mut crate::upload::UploadQueue,
        records: &[LocalLightRecord],
    ) -> Result<(), crate::RenderError> {
        let mut lights = TiledLights::zeroed();
        let count = records.len().min(MAX_TILED_LIGHTS);
        lights.lights[..count].copy_from_slice(&records[..count]);
        uploads.stage_buffer(&self.lights, 0, bytemuck::bytes_of(&lights))
    }

    /// Records the culling pass over `depth` (with `samples` samples,
    /// reallocated at `generation`) for `count` lights; nothing without
    /// lights, as no shader reads the tiles then. Call
    /// [`LightTiles::prepare`] for the same size first.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        uploads: &mut crate::upload::UploadQueue,
        depth: &wgpu::TextureView,
        samples: u32,
        generation: u64,
        camera: &engine_core::Camera,
        count: u32,
    ) -> Result<(), crate::RenderError> {
        let Some(tiles) = self.tiles.as_ref().filter(|_| count > 0) else {
            return Ok(());
        };
        let (width, height) = tiles.size;
        let aspect = width as f32 / height.max(1) as f32;
        let view = camera.view_matrix();
        let inv = (camera.projection_matrix(aspect) * view).inverse();
        let inv = if inv.is_finite() {
            inv
        } else {
            engine_core::glam::Mat4::IDENTITY
        };
        let position = camera.position();
        let (x, y) = tile_counts(tiles.size);
        let params = TileParams {
            inv_view_proj: inv.to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            camera: [position.x, position.y, position.z, 1.0],
            size: [width, height, x, count.min(MAX_TILED_LIGHTS as u32)],
        };
        uploads.stage_buffer(&self.params, 0, bytemuck::bytes_of(&params))?;
        let variant = usize::from(samples > 1);
        let key = (generation * 2 + variant as u64, tiles.id);
        let group = match &mut self.group {
            Some((k, group)) if *k == key => &*group,
            slot => {
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("engine light tiles"),
                    layout: &self.layouts[variant],
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.lights.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(depth),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&tiles.view),
                        },
                    ],
                });
                &slot.insert((key, group)).1
            }
        };
        self.tasks[variant].dispatch(encoder, &[group], [x, y, 1]);
        Ok(())
    }

    /// Drops the tile texture (it is re-created on the next frame).
    pub(crate) fn trim(&mut self) {
        self.tiles = None;
        self.group = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shaders_validate() {
        for multisampled in [false, true] {
            let module = naga::front::wgsl::parse_str(&tile_wgsl(multisampled)).expect("parse");
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .expect("valid");
        }
        assert_eq!(std::mem::size_of::<TileParams>(), 160);
        assert_eq!(std::mem::size_of::<TiledLights>(), 48 * MAX_TILED_LIGHTS);
        assert_eq!(tile_counts((33, 16)), (3, 1));
    }
}
