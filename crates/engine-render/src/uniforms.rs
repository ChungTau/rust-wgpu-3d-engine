//! GPU data blocks shared with WGSL.
//!
//! Each struct here mirrors a WGSL struct in `shaders/*.wgsl` byte for
//! byte. Unit tests parse the shipped shaders with naga and compare member
//! offsets and sizes, so the two sides cannot drift apart.

use bytemuck::{Pod, Zeroable};
use engine_core::glam::{Mat4, Vec4};
use engine_core::{Camera, Color};

#[cfg(test)]
use engine_core::glam as glam_types;

/// Size of [`FrameGlobals`] in bytes.
pub const FRAME_GLOBALS_SIZE: u64 = std::mem::size_of::<FrameGlobals>() as u64;
/// Size of one [`InstanceRecord`] in bytes (the instance vertex stride).
pub const INSTANCE_STRIDE: u64 = std::mem::size_of::<InstanceRecord>() as u64;
/// Shader location of the first instance attribute (model matrix column 0).
pub const INSTANCE_FIRST_LOCATION: u32 = 11;
/// Highest shader location available to mesh attributes.
pub const MAX_MESH_LOCATION: u32 = 10;
/// Most local lights a frame shades with (`FrameGlobals::local_lights`).
pub const MAX_LOCAL_LIGHTS: usize = 16;

/// Most local lights a frame shades with under
/// [`RenderSettings::tiled_lighting`](crate::RenderSettings::tiled_lighting).
pub const MAX_TILED_LIGHTS: usize = 256;

/// Size of the tiled light block at `@group(3) @binding(8)` in bytes.
pub(crate) const TILED_LIGHTS_SIZE: u64 =
    (MAX_TILED_LIGHTS * std::mem::size_of::<LocalLightRecord>()) as u64;

/// Most shadow cascades of the directional light (the length of the
/// `FrameGlobals` cascade arrays).
pub const MAX_SHADOW_CASCADES: usize = 4;

/// Most shadow-map layers of local lights per frame (the length of
/// `FrameGlobals::local_shadow_view_proj`): a spot light takes one, a point
/// light (or a spot wider than 120°) six.
pub const MAX_LOCAL_SHADOW_LAYERS: usize = 16;

/// One local light as the shaders read it (`LocalLight` in WGSL).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct LocalLightRecord {
    /// xyz = world position, w = range (0 = unbounded).
    pub position_range: [f32; 4],
    /// rgb = colour × intensity, w = spot cone scale (0 for point lights).
    pub color_cone_scale: [f32; 4],
    /// xyz = spot direction, w = spot cone offset (1 for point lights).
    pub direction_cone_offset: [f32; 4],
}

impl LocalLightRecord {
    /// The record of `light`.
    pub fn new(light: &engine_core::LocalLight) -> Self {
        let p = light.position;
        let c = light.scaled_color();
        let d = light
            .spot
            .map_or(engine_core::glam::Vec3::ZERO, |s| s.direction);
        let (scale, offset) = light.cone_scale_offset();
        Self {
            position_range: [p.x, p.y, p.z, light.range],
            color_cone_scale: [c.x, c.y, c.z, scale],
            direction_cone_offset: [d.x, d.y, d.z, offset],
        }
    }
}

/// The engine-owned per-frame uniform block at `@group(0) @binding(0)`
/// (`FrameGlobals` in WGSL). All colours are linear.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct FrameGlobals {
    /// Clip-from-world matrix.
    pub view_proj: [[f32; 4]; 4],
    /// View-from-world matrix.
    pub view: [[f32; 4]; 4],
    /// World-from-clip matrix.
    pub inv_view_proj: [[f32; 4]; 4],
    /// Camera position (xyz), w = 1.
    pub camera_position: [f32; 4],
    /// `[width, height, 1 / width, 1 / height]` in pixels.
    pub viewport: [f32; 4],
    /// Ambient colour × intensity (rgb).
    pub ambient: [f32; 4],
    /// Unit vector from surfaces towards the directional light (xyz).
    pub light_direction: [f32; 4],
    /// Directional light colour × intensity (rgb).
    pub light_color: [f32; 4],
    /// x = time in seconds (wraps hourly), y = 1 when shaders must encode
    /// sRGB themselves, z = frame counter (wraps at 2^24), w = 1 when the
    /// screen-space ambient occlusion map is bound (`@group(3)
    /// @binding(6)`).
    pub params: [f32; 4],
    /// x = number of valid entries in `local_lights`; y = number of lights
    /// in the tiled light block when the frame has more than
    /// [`MAX_LOCAL_LIGHTS`] (tiled lighting), else 0; z = cells per side of
    /// the light grid (0 when the frame does not cull with it); w = 128-light
    /// texels per grid cell.
    pub local_light_count: [u32; 4],
    /// The frame's local lights; entries past the count are zero.
    pub local_lights: [LocalLightRecord; MAX_LOCAL_LIGHTS],
    /// Clip-from-world matrix of each shadow cascade (identity when
    /// unused).
    pub shadow_view_proj: [[[f32; 4]; 4]; MAX_SHADOW_CASCADES],
    /// View depth (distance in front of the camera) at which each cascade
    /// ends; 0 when unused.
    pub shadow_splits: [f32; 4],
    /// x = number of cascades (0 without shadows), y = 1 / shadow map
    /// size, z = fraction of each cascade blended into the next, w = 0.
    pub shadow_params: [f32; 4],
    /// Normal offset of each cascade's lookup, in world units.
    pub shadow_normal_bias: [f32; 4],
    /// Depth bias of each cascade, in shadow-map depth units.
    pub shadow_depth_bias: [f32; 4],
    /// x = 1 when an environment lights the scene, y = its intensity, z =
    /// the specular cube's roughness-1 mip level, w = 0.
    pub environment: [f32; 4],
    /// The environment's diffuse light as nine spherical-harmonic
    /// coefficients (rgb; w = 0), not yet multiplied by the intensity (see
    /// [`engine_core::ShIrradiance`]).
    pub environment_sh: [[f32; 4]; 9],
    /// Per local light (same order as `local_lights`): x = its first layer
    /// in the local shadow map, or -1 without shadows; y = 1 for six cube
    /// faces, 0 for one layer; z = the size of a texel at distance 1 (world
    /// units); w = 0.
    pub local_shadow: [[f32; 4]; MAX_LOCAL_LIGHTS],
    /// Clip-from-world of each local shadow-map layer.
    pub local_shadow_view_proj: [[[f32; 4]; 4]; MAX_LOCAL_SHADOW_LAYERS],
    /// x = 1 / local shadow map size, y = depth bias, z = normal bias (both
    /// in texels), w = number of layers in use.
    pub local_shadow_params: [f32; 4],
    /// The light grid's mapping from world positions to cells: rows u, v
    /// and slab, the cell coordinate of `p` along each being
    /// `dot(row.xyz, p) + row.w` (zero without the grid).
    pub light_grid: [[f32; 4]; 3],
}

/// The local-shadow part of [`FrameGlobals`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LocalShadowGlobals {
    pub lights: [[f32; 4]; MAX_LOCAL_LIGHTS],
    pub view_proj: [Mat4; MAX_LOCAL_SHADOW_LAYERS],
    pub params: [f32; 4],
}

/// The environment part of [`FrameGlobals`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct EnvironmentGlobals {
    pub intensity: f32,
    pub max_specular_lod: f32,
    pub sh: engine_core::ShIrradiance,
}

/// The shadow part of [`FrameGlobals`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ShadowGlobals {
    pub view_proj: [Mat4; MAX_SHADOW_CASCADES],
    pub splits: [f32; 4],
    pub params: [f32; 4],
    pub normal_bias: [f32; 4],
    pub depth_bias: [f32; 4],
}

/// Inputs of [`FrameGlobals::new`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct FrameGlobalsInput<'a> {
    pub camera: &'a Camera,
    pub ambient: &'a engine_core::AmbientLight,
    pub directional: &'a engine_core::DirectionalLight,
    pub width: u32,
    pub height: u32,
    pub time_seconds: f32,
    pub encode_srgb: bool,
    pub frame_index: u64,
    /// At most [`MAX_LOCAL_LIGHTS`] records; the rest are ignored.
    pub local_lights: &'a [LocalLightRecord],
    /// The shadow cascades, when the frame has shadows.
    pub shadow: Option<ShadowGlobals>,
    /// The environment, when the frame has one.
    pub environment: Option<EnvironmentGlobals>,
    /// Local light shadows, when the frame has any.
    pub local_shadow: Option<&'a LocalShadowGlobals>,
    /// Whether the frame has screen-space ambient occlusion.
    pub ambient_occlusion: bool,
    /// The number of lights in the tiled light block (0: the frame has
    /// at most [`MAX_LOCAL_LIGHTS`]).
    pub tiled_lights: u32,
    /// The light grid's rows and texels per cell, when the frame culls with
    /// it.
    pub light_grid: Option<([[f32; 4]; 3], u32)>,
}

impl FrameGlobals {
    pub(crate) fn new(input: &FrameGlobalsInput<'_>, view: Mat4, view_proj: Mat4) -> Self {
        let width = input.width.max(1) as f32;
        let height = input.height.max(1) as f32;
        let inv = view_proj.inverse();
        let inv_view_proj = if inv.is_finite() { inv } else { Mat4::IDENTITY };
        let position = input.camera.position();
        let ambient = input.ambient.scaled_color();
        let light_dir = input.directional.direction_to_light();
        let light = input.directional.scaled_color();
        let count = input.local_lights.len().min(MAX_LOCAL_LIGHTS);
        let mut local_lights = [LocalLightRecord::default(); MAX_LOCAL_LIGHTS];
        local_lights[..count].copy_from_slice(&input.local_lights[..count]);
        Self {
            view_proj: view_proj.to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            camera_position: [position.x, position.y, position.z, 1.0],
            viewport: [width, height, 1.0 / width, 1.0 / height],
            ambient: [ambient.x, ambient.y, ambient.z, 0.0],
            light_direction: [light_dir.x, light_dir.y, light_dir.z, 0.0],
            light_color: [light.x, light.y, light.z, 0.0],
            params: [
                input.time_seconds,
                if input.encode_srgb { 1.0 } else { 0.0 },
                (input.frame_index % (1 << 24)) as f32,
                if input.ambient_occlusion { 1.0 } else { 0.0 },
            ],
            local_light_count: [
                count as u32,
                input.tiled_lights,
                input
                    .light_grid
                    .map_or(0, |_| crate::renderer::LIGHT_GRID_SIZE),
                input.light_grid.map_or(0, |(_, texels)| texels),
            ],
            local_lights,
            shadow_view_proj: input
                .shadow
                .map_or([Mat4::IDENTITY; MAX_SHADOW_CASCADES], |s| s.view_proj)
                .map(|m| m.to_cols_array_2d()),
            shadow_splits: input.shadow.map_or([0.0; 4], |s| s.splits),
            shadow_params: input.shadow.map_or([0.0; 4], |s| s.params),
            shadow_normal_bias: input.shadow.map_or([0.0; 4], |s| s.normal_bias),
            shadow_depth_bias: input.shadow.map_or([0.0; 4], |s| s.depth_bias),
            environment: input
                .environment
                .map_or([0.0; 4], |e| [1.0, e.intensity, e.max_specular_lod, 0.0]),
            environment_sh: input.environment.map_or([[0.0; 4]; 9], |e| {
                e.sh.coefficients.map(|c| [c.x, c.y, c.z, 0.0])
            }),
            local_shadow: input
                .local_shadow
                .map_or([[-1.0, 0.0, 0.0, 0.0]; MAX_LOCAL_LIGHTS], |s| s.lights),
            local_shadow_view_proj: input
                .local_shadow
                .map_or([Mat4::IDENTITY; MAX_LOCAL_SHADOW_LAYERS], |s| s.view_proj)
                .map(|m| m.to_cols_array_2d()),
            local_shadow_params: input.local_shadow.map_or([0.0; 4], |s| s.params),
            light_grid: input.light_grid.map_or([[0.0; 4]; 3], |(rows, _)| rows),
        }
    }
}

/// One per-instance vertex record (vertex buffer slot 1, step mode
/// Instance): the world-from-object matrix at locations 11..=14 and the
/// linear RGBA tint at location 15.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct InstanceRecord {
    /// World-from-object matrix columns.
    pub model: [[f32; 4]; 4],
    /// Linear RGBA tint (multiplied with the vertex colour).
    pub tint: [f32; 4],
}

impl InstanceRecord {
    /// Creates a record.
    #[inline]
    pub fn new(model: &Mat4, tint: Color) -> Self {
        Self {
            model: model.to_cols_array_2d(),
            tint: tint.to_array(),
        }
    }
}

/// Vertex attributes of [`InstanceRecord`].
pub(crate) const INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    11 => Float32x4,
    12 => Float32x4,
    13 => Float32x4,
    14 => Float32x4,
    15 => Float32x4,
];

/// The parameter block of the built-in unlit and standard shaders
/// (`StandardParams` in WGSL),
/// stored in [`Material::params`](crate::Material::params).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct StandardParams {
    /// Linear RGBA base colour.
    pub base_color: [f32; 4],
    /// Alpha-test threshold; 0 disables the test.
    pub alpha_cutoff: f32,
    /// Padding to the WGSL struct size.
    pub _pad: [f32; 3],
}

impl StandardParams {
    /// Parameters with the given base colour and no alpha test.
    #[inline]
    pub fn new(base_color: Color) -> Self {
        Self {
            base_color: Vec4::from(base_color).to_array(),
            alpha_cutoff: 0.0,
            _pad: [0.0; 3],
        }
    }
}

/// [`PbrParams::flags`] bit: the material has a normal map in texture
/// slot 2.
pub const PBR_FLAG_NORMAL_MAP: u32 = 1;

/// The parameter block of the built-in PBR shader (`PbrParams` in
/// `shaders/pbr.wgsl`). Usually made by
/// [`PbrMaterial`](crate::PbrMaterial).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct PbrParams {
    /// Linear RGBA base colour.
    pub base_color: [f32; 4],
    /// Linear emitted colour (rgb); the fourth component is unused.
    pub emissive: [f32; 4],
    /// Metalness, multiplied with texture slot 1's blue channel.
    pub metallic: f32,
    /// Perceptual roughness, multiplied with texture slot 1's green channel.
    pub roughness: f32,
    /// Scale of the normal map's x and y.
    pub normal_scale: f32,
    /// How much texture slot 3's red channel darkens ambient light.
    pub occlusion_strength: f32,
    /// Alpha-test threshold; 0 disables the test.
    pub alpha_cutoff: f32,
    /// [`PBR_FLAG_NORMAL_MAP`] when texture slot 2 holds a normal map.
    pub flags: u32,
    /// Padding to the WGSL struct size.
    pub _pad: [f32; 2],
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn sizes_are_fixed() {
        assert_eq!(
            size_of::<FrameGlobals>(),
            288 + 16
                + 48 * MAX_LOCAL_LIGHTS
                + 64 * MAX_SHADOW_CASCADES
                + 16 * 4
                + 16
                + 16 * 9
                + 16 * MAX_LOCAL_LIGHTS
                + 64 * MAX_LOCAL_SHADOW_LAYERS
                + 16
                + 16 * 3
        );
        assert_eq!(size_of::<LocalLightRecord>(), 48);
        assert_eq!(size_of::<InstanceRecord>(), 80);
        assert_eq!(size_of::<StandardParams>(), 32);
        assert_eq!(size_of::<PbrParams>(), 64);
        assert_eq!(FRAME_GLOBALS_SIZE % 16, 0);
        assert_eq!(offset_of!(InstanceRecord, tint), 64);
    }

    #[test]
    fn instance_attributes_cover_locations_11_to_15() {
        let locations: Vec<u32> = INSTANCE_ATTRIBUTES
            .iter()
            .map(|a| a.shader_location)
            .collect();
        assert_eq!(locations, vec![11, 12, 13, 14, 15]);
        let last = INSTANCE_ATTRIBUTES[4];
        assert_eq!(last.offset + last.format.size(), INSTANCE_STRIDE);
        assert_eq!(INSTANCE_FIRST_LOCATION, MAX_MESH_LOCATION + 1);
    }

    #[test]
    fn frame_globals_encode_inputs() {
        let camera = Camera::perspective(1.0, 0.1, 100.0).looking_at(
            glam_types::Vec3::new(0.0, 0.0, 5.0),
            glam_types::Vec3::ZERO,
            glam_types::Vec3::Y,
        );
        let ambient = engine_core::AmbientLight::new(Color::WHITE, 0.25);
        let sun = engine_core::DirectionalLight::new(-glam_types::Vec3::Y, Color::RED, 2.0);
        let g = FrameGlobals::new(
            &FrameGlobalsInput {
                camera: &camera,
                ambient: &ambient,
                directional: &sun,
                width: 200,
                height: 100,
                time_seconds: 1.5,
                encode_srgb: true,
                frame_index: 7,
                local_lights: &[LocalLightRecord::new(&engine_core::LocalLight::point(
                    glam_types::Vec3::new(1.0, 2.0, 3.0),
                    Color::WHITE,
                    2.0,
                ))],
                shadow: None,
                environment: None,
                local_shadow: None,
                ambient_occlusion: true,
                tiled_lights: 40,
                light_grid: Some((
                    [
                        [1.0, 0.0, 0.0, 2.0],
                        [0.0, 0.0, 1.0, 3.0],
                        [0.0, 4.0, 0.0, 5.0],
                    ],
                    1,
                )),
            },
            camera.view_matrix(),
            camera.view_projection(2.0),
        );
        assert_eq!(g.viewport, [200.0, 100.0, 0.005, 0.01]);
        assert_eq!(g.params[3], 1.0);
        assert_eq!(g.local_light_count, [1, 40, 64, 1]);
        assert_eq!(g.light_grid[2], [0.0, 4.0, 0.0, 5.0]);
        assert_eq!(g.local_lights[0].position_range, [1.0, 2.0, 3.0, 0.0]);
        assert_eq!(g.local_lights[0].color_cone_scale, [2.0, 2.0, 2.0, 0.0]);
        assert_eq!(
            g.local_lights[0].direction_cone_offset,
            [0.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(g.local_lights[1], LocalLightRecord::default());
        assert_eq!(g.shadow_params, [0.0; 4]);
        assert_eq!(
            g.shadow_view_proj,
            [Mat4::IDENTITY.to_cols_array_2d(); MAX_SHADOW_CASCADES]
        );
        assert_eq!(g.shadow_splits, [0.0; 4]);
        assert_eq!(g.environment, [0.0; 4]);
        assert_eq!(g.environment_sh, [[0.0; 4]; 9]);
        assert!(g.local_shadow.iter().all(|s| s[0] == -1.0));
        assert_eq!(g.local_shadow_params, [0.0; 4]);
        assert_eq!(g.ambient[..3], [0.25, 0.25, 0.25]);
        assert_eq!(g.light_direction[..3], [0.0, 1.0, 0.0]);
        assert_eq!(g.light_color[..3], [2.0, 0.0, 0.0]);
        assert_eq!(g.params, [1.5, 1.0, 7.0, 1.0]);
        assert_eq!(g.camera_position, [0.0, 0.0, 5.0, 1.0]);
        let vp = Mat4::from_cols_array_2d(&g.view_proj);
        let inv = Mat4::from_cols_array_2d(&g.inv_view_proj);
        assert!((vp * inv).abs_diff_eq(Mat4::IDENTITY, 1e-4));
        // The origin projects to the centre of the screen, depth in 0..1.
        let clip = vp * glam_types::Vec4::new(0.0, 0.0, 0.0, 1.0);
        let ndc = clip / clip.w;
        assert!(ndc.x.abs() < 1e-5 && ndc.y.abs() < 1e-5);
        assert!(ndc.z > 0.0 && ndc.z < 1.0);
    }
}
