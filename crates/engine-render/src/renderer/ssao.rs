//! Screen-space ambient occlusion from the depth prepass.
//!
//! The occlusion pass reconstructs each pixel's view-space position and
//! normal from the depth buffer (sample 0 when multisampled; the normal from
//! the neighbour on each axis whose depth is closer, so it does not bend at
//! silhouettes) and takes 16 depth samples on a spiral of the projected
//! radius. Each sample occludes by its rise above the tangent plane (less
//! the bias) over its distance, fading to nothing at the radius, the
//! normal-oriented estimator of McGuire et al., "The Alchemy Screen-Space
//! Ambient Obscurance Algorithm" (HPG 2011). The spiral is rotated per pixel
//! by a 4×4 ordered pattern, which the second pass removes with a 4×4 blur
//! that skips neighbours at another depth.
//!
//! Both passes write `[visibility, view depth]` (view depth −1 where no
//! surface was drawn). The material shaders apply the visibility only to a
//! fragment at the stored depth, so surfaces the prepass did not draw
//! (blended, cut-out, custom) are not darkened by what lies behind them.

use crate::error::{RenderError, ShaderError};
use crate::postfx::FullscreenPass;
use crate::scene::AmbientOcclusion;
use crate::upload::UploadQueue;
use engine_core::glam::Mat4;

use super::shared::create_buffer;
use super::{FeatureJobs, FeaturePass, FeatureResults, PassJob};

/// Format of the occlusion textures: visibility and view depth.
pub(crate) const AO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;

/// Depth samples per pixel.
const SAMPLES: u32 = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct AoParams {
    /// Clip-from-view matrix.
    proj: [[f32; 4]; 4],
    /// View-from-clip matrix.
    inv_proj: [[f32; 4]; 4],
    /// x = radius, y = intensity, z = bias, w = 1 for an orthographic
    /// camera.
    settings: [f32; 4],
    /// `[width, height, 1 / width, 1 / height]`.
    size: [f32; 4],
}

const COMMON_WGSL: &str = "
struct AoParams {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    settings: vec4<f32>,
    size: vec4<f32>,
};
@group(0) @binding(0) var<uniform> ao: AoParams;
";

/// The occlusion pass; `DEPTH_TEXTURE` is replaced by the depth binding's
/// type (`textureLoad`'s last argument is the level or the sample index,
/// 0 either way).
const OCCLUSION_WGSL: &str = "
@group(0) @binding(1) var depth_map: DEPTH_TEXTURE;

const SAMPLES: i32 = SAMPLE_COUNT;
const PATTERN = array<f32, 16>(0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0,
                               3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);

fn inside(p: vec2<i32>) -> bool {
    return all(p >= vec2<i32>(0)) && all(p < vec2<i32>(ao.size.xy));
}

fn load_depth(p: vec2<i32>) -> f32 {
    let c = clamp(p, vec2<i32>(0), vec2<i32>(ao.size.xy) - vec2<i32>(1));
    return textureLoad(depth_map, c, 0);
}

fn view_position(p: vec2<i32>, depth: f32) -> vec3<f32> {
    let ndc = vec2<f32>(
        (f32(p.x) + 0.5) * ao.size.z * 2.0 - 1.0,
        1.0 - (f32(p.y) + 0.5) * ao.size.w * 2.0,
    );
    let v = ao.inv_proj * vec4<f32>(ndc, depth, 1.0);
    return v.xyz / v.w;
}

fn neighbour(p: vec2<i32>) -> vec3<f32> {
    return view_position(p, load_depth(p));
}

// Of the differences towards the previous and the next neighbour, the one
// with the smaller depth change (one of them may be zero at the border).
fn tangent(before: vec3<f32>, after: vec3<f32>) -> vec3<f32> {
    if dot(before, before) == 0.0 {
        return after;
    }
    if dot(after, after) == 0.0 {
        return before;
    }
    return select(after, before, abs(before.z) < abs(after.z));
}

@fragment
fn fs_occlusion(v: FullscreenVertex) -> @location(0) vec4<f32> {
    let p = vec2<i32>(v.position.xy);
    let depth = load_depth(p);
    if depth >= 1.0 {
        return vec4<f32>(1.0, -1.0, 0.0, 0.0);
    }
    let center = view_position(p, depth);
    let dx = tangent(center - neighbour(p - vec2<i32>(1, 0)), neighbour(p + vec2<i32>(1, 0)) - center);
    let dy = tangent(center - neighbour(p - vec2<i32>(0, 1)), neighbour(p + vec2<i32>(0, 1)) - center);
    // Pixel x runs along +x and pixel y along -y in view space, so this
    // normal faces the camera.
    let n = normalize(cross(dy, dx));

    let radius = ao.settings.x;
    let bias = ao.settings.z;
    // The radius in pixels at this depth.
    let scale = select(1.0 / max(-center.z, 1e-4), 1.0, ao.settings.w > 0.5);
    let radius_px = clamp(radius * ao.proj[1][1] * 0.5 * ao.size.y * scale, 1.0, 256.0);
    let rotation = (PATTERN[(p.x & 3) + 4 * (p.y & 3)] + 0.5) / 16.0 * 6.2831853;
    let r2 = radius * radius;
    var sum = 0.0;
    for (var i = 0; i < SAMPLES; i++) {
        let t = (f32(i) + 0.5) / f32(SAMPLES);
        let angle = rotation + f32(i) * 2.3999632;
        let q = p + vec2<i32>(round(vec2<f32>(cos(angle), sin(angle)) * (radius_px * t)));
        // Outside the image nothing is known: it counts as open.
        if !inside(q) {
            continue;
        }
        let s = neighbour(q) - center;
        let d2 = dot(s, s);
        if d2 > 1e-8 && d2 < r2 {
            sum += max(dot(s, n) - bias, 0.0) * inverseSqrt(d2) * (1.0 - d2 / r2);
        }
    }
    let visibility = clamp(1.0 - 2.0 * ao.settings.y * sum / f32(SAMPLES), 0.0, 1.0);
    return vec4<f32>(visibility, -center.z, 0.0, 0.0);
}
";

/// The blur pass: the mean of the 4×4 block around the pixel (one full
/// period of the rotation pattern), over neighbours at about the pixel's
/// depth.
const BLUR_WGSL: &str = "
@group(0) @binding(1) var occlusion: texture_2d<f32>;

@fragment
fn fs_blur(v: FullscreenVertex) -> @location(0) vec4<f32> {
    let p = vec2<i32>(v.position.xy);
    let last = vec2<i32>(ao.size.xy) - vec2<i32>(1);
    let center = textureLoad(occlusion, p, 0);
    if center.y < 0.0 {
        return center;
    }
    let tolerance = 0.05 * center.y;
    var sum = 0.0;
    var weight = 0.0;
    for (var y = -2; y < 2; y++) {
        for (var x = -2; x < 2; x++) {
            let q = clamp(p + vec2<i32>(x, y), vec2<i32>(0), last);
            let texel = textureLoad(occlusion, q, 0);
            if texel.y >= 0.0 && abs(texel.y - center.y) <= tolerance {
                sum += texel.x;
                weight += 1.0;
            }
        }
    }
    return vec4<f32>(sum / max(weight, 1.0), center.y, 0.0, 0.0);
}
";

/// The occlusion texture pair of one size.
struct Targets {
    size: (u32, u32),
    raw: wgpu::TextureView,
    blurred: wgpu::TextureView,
    blur_group: wgpu::BindGroup,
    id: u64,
}

/// The ambient occlusion passes of one device.
pub(crate) struct Ssao {
    occlusion_layout: [wgpu::BindGroupLayout; 2],
    blur_layout: wgpu::BindGroupLayout,
    /// Occlusion passes reading a single-sampled and a multisampled depth
    /// buffer.
    occlusion: [FullscreenPass; 2],
    blur: FullscreenPass,
    params: wgpu::Buffer,
    targets: Option<Targets>,
    /// The occlusion pass's bind group and the depth generation it binds.
    depth_group: Option<(u64, wgpu::BindGroup)>,
    next_id: u64,
}

/// The result of [`Ssao::prepare`]: the texture the material shaders read.
pub(crate) struct SsaoTarget<'a> {
    pub view: &'a wgpu::TextureView,
    pub id: u64,
}

fn layout(device: &wgpu::Device, texture: wgpu::BindingType) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("engine ambient occlusion"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<AoParams>() as u64),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: texture,
                count: None,
            },
        ],
    })
}

fn occlusion_source(multisampled: bool) -> String {
    let depth = if multisampled {
        "texture_depth_multisampled_2d"
    } else {
        "texture_depth_2d"
    };
    format!(
        "{COMMON_WGSL}{}",
        OCCLUSION_WGSL
            .replace("DEPTH_TEXTURE", depth)
            .replace("SAMPLE_COUNT", &SAMPLES.to_string())
    )
}

/// An [`Ssao`] whose pipelines are being created
/// ([`super::Renderer::with_feature_passes`]).
pub(crate) struct SsaoPlan {
    occlusion_layout: [wgpu::BindGroupLayout; 2],
    blur_layout: wgpu::BindGroupLayout,
    occlusion: [PassJob; 2],
    blur: PassJob,
}

impl Ssao {
    /// Makes the bind group layouts and describes the passes (made by
    /// [`SsaoPlan::finish`]).
    pub(super) fn plan(device: &wgpu::Device, jobs: &mut FeatureJobs) -> SsaoPlan {
        let depth = |multisampled| wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled,
        };
        let occlusion_layout = [layout(device, depth(false)), layout(device, depth(true))];
        let blur_layout = layout(
            device,
            wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
        );
        let mut pass = |source: String, entry: &'static str, layout: &wgpu::BindGroupLayout| {
            jobs.pass(FeaturePass {
                label: "engine ambient occlusion",
                fragment_wgsl: source,
                fragment_entry: Some(entry),
                format: AO_FORMAT,
                blend: None,
                layouts: Some(vec![layout.clone()]),
            })
        };
        let occlusion = [
            pass(
                occlusion_source(false),
                "fs_occlusion",
                &occlusion_layout[0],
            ),
            pass(occlusion_source(true), "fs_occlusion", &occlusion_layout[1]),
        ];
        let blur = pass(format!("{COMMON_WGSL}{BLUR_WGSL}"), "fs_blur", &blur_layout);
        SsaoPlan {
            occlusion_layout,
            blur_layout,
            occlusion,
            blur,
        }
    }
}

impl SsaoPlan {
    /// The passes, once their pipelines were created: the first error in
    /// the order single-sampled occlusion, multisampled occlusion, blur.
    pub(super) fn finish(
        self,
        device: &wgpu::Device,
        created: &mut FeatureResults,
    ) -> Result<Ssao, ShaderError> {
        let label = "engine ambient occlusion";
        let occlusion = [
            created.pass(self.occlusion[0], label)?,
            created.pass(self.occlusion[1], label)?,
        ];
        let blur = created.pass(self.blur, label)?;
        Ok(Ssao {
            occlusion_layout: self.occlusion_layout,
            blur_layout: self.blur_layout,
            occlusion,
            blur,
            params: create_buffer(
                device,
                "engine ambient occlusion params",
                std::mem::size_of::<AoParams>() as u64,
                wgpu::BufferUsages::UNIFORM,
            ),
            targets: None,
            depth_group: None,
            next_id: 1,
        })
    }
}

impl Ssao {
    fn group(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        texture: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine ambient occlusion"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(texture),
                },
            ],
        })
    }

    /// Makes the occlusion textures match `size` and returns the one the
    /// material shaders read (written by [`Ssao::encode`] later in the
    /// frame).
    pub(crate) fn prepare(&mut self, device: &wgpu::Device, size: (u32, u32)) -> SsaoTarget<'_> {
        let targets = match self.targets.take() {
            Some(targets) if targets.size == size => targets,
            _ => self.create_targets(device, size),
        };
        let targets = self.targets.insert(targets);
        SsaoTarget {
            view: &targets.blurred,
            id: targets.id,
        }
    }

    fn create_targets(&mut self, device: &wgpu::Device, size: (u32, u32)) -> Targets {
        {
            let texture = |label| {
                device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some(label),
                        size: wgpu::Extent3d {
                            width: size.0,
                            height: size.1,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: AO_FORMAT,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
                    })
                    .create_view(&wgpu::TextureViewDescriptor::default())
            };
            let raw = texture("engine ambient occlusion");
            let blurred = texture("engine ambient occlusion (blurred)");
            let blur_group = self.group(device, &self.blur_layout, &raw);
            let id = self.next_id;
            self.next_id += 1;
            Targets {
                size,
                raw,
                blurred,
                blur_group,
                id,
            }
        }
    }

    /// Stages the parameters and records both passes, reading `depth` (the
    /// prepass's depth buffer of `samples` samples, identified by
    /// `generation`). Call [`Ssao::prepare`] first in the same frame.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        uploads: &mut UploadQueue,
        depth: &wgpu::TextureView,
        samples: u32,
        generation: u64,
        projection: Mat4,
        orthographic: bool,
        settings: &AmbientOcclusion,
    ) -> Result<(), RenderError> {
        let Some(size) = self.targets.as_ref().map(|t| t.size) else {
            return Ok(());
        };
        let inverse = projection.inverse();
        let params = AoParams {
            proj: projection.to_cols_array_2d(),
            inv_proj: if inverse.is_finite() {
                inverse
            } else {
                Mat4::IDENTITY
            }
            .to_cols_array_2d(),
            settings: [
                settings.radius,
                settings.intensity,
                settings.bias,
                if orthographic { 1.0 } else { 0.0 },
            ],
            size: [
                size.0 as f32,
                size.1 as f32,
                1.0 / size.0 as f32,
                1.0 / size.1 as f32,
            ],
        };
        uploads.stage_buffer(&self.params, 0, bytemuck::bytes_of(&params))?;
        let variant = usize::from(samples > 1);
        let key = generation * 2 + variant as u64;
        if self.depth_group.as_ref().is_none_or(|(k, _)| *k != key) {
            let group = self.group(device, &self.occlusion_layout[variant], depth);
            self.depth_group = Some((key, group));
        }
        let (Some((_, depth_group)), Some(targets)) = (&self.depth_group, &self.targets) else {
            return Ok(());
        };
        self.occlusion[variant]
            .draw(
                device,
                encoder,
                &targets.raw,
                AO_FORMAT,
                &[depth_group],
                None,
            )
            .map_err(RenderError::Shader)?;
        self.blur
            .draw(
                device,
                encoder,
                &targets.blurred,
                AO_FORMAT,
                &[&targets.blur_group],
                None,
            )
            .map_err(RenderError::Shader)?;
        Ok(())
    }

    /// Drops the textures (re-created by the next frame with occlusion).
    pub(crate) fn trim(&mut self) {
        self.targets = None;
        self.depth_group = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::postfx::{FULLSCREEN_OUTPUT_WGSL, FULLSCREEN_VERTEX_WGSL};
    use crate::shader::validate_wgsl_with_info;

    fn with_prefix(source: &str) -> String {
        format!(
            "const FULLSCREEN_ENCODE_SRGB: bool = false;\n{FULLSCREEN_VERTEX_WGSL}\n\
             {FULLSCREEN_OUTPUT_WGSL}\n{source}"
        )
    }

    #[test]
    fn the_shaders_validate() {
        for multisampled in [false, true] {
            validate_wgsl_with_info("occlusion", &with_prefix(&occlusion_source(multisampled)))
                .unwrap();
        }
        validate_wgsl_with_info("blur", &with_prefix(&format!("{COMMON_WGSL}{BLUR_WGSL}")))
            .unwrap();
        assert_eq!(std::mem::size_of::<AoParams>(), 160);
    }
}
