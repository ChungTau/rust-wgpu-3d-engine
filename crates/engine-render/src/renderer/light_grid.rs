//! Light culling: a world-space grid, built on the CPU, of the local lights
//! that can reach each part of the scene.
//!
//! The grid spans the bounds of the frame's ranged lights. Its two widest
//! axes are cut into [`LIGHT_GRID_SIZE`] × [`LIGHT_GRID_SIZE`] columns and
//! the third (the *slab* axis) into [`LIGHT_GRID_SIZE`] slabs. Each column
//! and each slab holds one bit per light, set when the light's range can
//! reach it; a fragment's candidate lights are the bits of its column ANDed
//! with those of its slab, which is the light's range sphere bounded by a
//! cylinder and a slab. The shaders loop over the set bits, lowest first,
//! so the lights are added in the same order as without the grid.
//!
//! No depth, compute pass or camera is involved: the masks change only when
//! the frame's lights move, are added or removed, or change order (they are
//! sorted by distance to the camera), and are then rebuilt and uploaded.
//!
//! The masks are one `Rgba32Uint` texture at `@group(3) @binding(7)`:
//! `LIGHT_GRID_SIZE * texels` wide and `LIGHT_GRID_SIZE + 1` high, where
//! `texels` is the number of 128-light texels per cell (1, or 2 above 128
//! lights). Row `v` < `LIGHT_GRID_SIZE` holds the column `(u, v)` at texels
//! `u * texels ..`, the last row the slabs. `FrameGlobals::light_grid` maps
//! a world position to cell coordinates.
//!
//! # Why the culling changes no pixel
//!
//! A light adds exactly 0 to a fragment farther than its range grown by
//! 0.1% (`beyond_light_range` in the shaders rests on the same bound), so
//! it suffices that every light that can add something at a point has its
//! bit in that point's column and slab. The masks are built in `f64` from
//! the `f32` mapping the shaders use, for the range grown by a further
//! 0.01%, and every column and slab within [`GUARD`] of a cell of the
//! range's disc or interval is marked. The shaders compute a cell
//! coordinate `dot(row.xyz, p) + row.w` in `f32` (with fast maths, possibly
//! fused): for points inside the bounds the terms are at most
//! [`MAX_CELL_COORDINATE`] in size, so the result is off by less than
//! 1/64 of a cell, well inside the guard. When the scene is so far from
//! the origin (or the lights so small) that a coordinate could exceed that
//! size, the grid is not used. Points outside the bounds are reached by no
//! ranged light, and lights without a range are in every column and slab.

mod view;

use bytemuck::{Pod, Zeroable};
use engine_core::Projection;
use engine_core::glam::Mat4;

use crate::uniforms::{LocalLightRecord, MAX_TILED_LIGHTS};

/// Local light culling used by the forward renderer.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum ForwardLightingMode {
    /// The existing CPU world-space grid and light-selection setting.
    #[default]
    WorldGrid,
    /// Perspective tiles and logarithmic view-depth slices, built on the CPU.
    ViewCpu,
    /// The same view clusters with GPU-built masks.
    ViewGpu,
    /// Evaluate all selected lights, for visual controls and comparisons.
    Exhaustive,
}

impl ForwardLightingMode {
    pub(super) fn uses_view(self) -> bool {
        matches!(self, Self::ViewCpu | Self::ViewGpu)
    }
}

/// Why the requested light culling route was replaced on a frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ForwardLightingFallback {
    /// A custom shader, hook or visibility renderer needs the original grid interface.
    SharedShaderInterface,
    /// Clustering requires a finite, well-conditioned perspective camera.
    UnsupportedProjection,
    /// The view grid exceeded the bounded texture dimensions or memory budget.
    GridLimit,
    /// The device lacks the compute or storage texture limits for GPU masks.
    ComputeUnsupported,
    /// Scoped creation of a compute pipeline or its resources failed.
    ComputeCreation,
    /// Scoped creation of a CPU-built view mask texture failed.
    MaskCreation,
    /// There were no local lights to cluster.
    NoLocalLights,
    /// The existing grid declined the light distribution or count.
    WorldGridInapplicable,
}

/// Requested and effective local-light culling of the last encoded frame.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ForwardLightingReport {
    /// Requested mode.
    pub requested: ForwardLightingMode,
    /// Actual culling mode used by the recorded frame.
    pub effective: ForwardLightingMode,
    /// Primary reason a request could not take effect.
    pub fallback: Option<ForwardLightingFallback>,
    /// Number of local lights in the scene before selection.
    pub input_lights: u32,
    /// Number of selected lights in stable shading order.
    pub selected_lights: u32,
    /// Valid lights excluded by the selection cap, after frustum culling.
    pub excluded_by_cap: u32,
    /// Valid ranged lights rejected by the existing camera frustum culling.
    pub frustum_culled: u32,
    /// Logical clusters, including empty clusters, in the active view grid.
    pub view_cells: u32,
    /// Sum of candidate lights over all view clusters, including duplicates across cells.
    pub view_memberships: u32,
    /// Logical bytes in the active view mask texture.
    pub view_mask_bytes: u64,
    /// View mask or bounds data staged for this frame, excluding the tiled light records.
    pub view_upload_bytes: u64,
    /// The view bounds were rebuilt due to changed inputs or resource recreation.
    pub view_bounds_rebuilt: bool,
    /// Compute mask dispatches recorded for this frame.
    pub view_dispatches: u32,
}

pub(super) struct ViewRequest {
    pub(super) mode: ForwardLightingMode,
    pub(super) compatible: bool,
    pub(super) size: [u32; 2],
    pub(super) camera: Projection,
    pub(super) view: Mat4,
    pub(super) projection: Mat4,
}

/// Cells along each axis of the light grid (columns per side, slabs).
pub(crate) const LIGHT_GRID_SIZE: u32 = 64;
/// How far, in cells, around a light's disc or interval cells are marked.
const GUARD: f64 = 0.125;
/// The largest cell-coordinate term the shaders may compute.
const MAX_CELL_COORDINATE: f64 = 65536.0;
/// Fewest lights for which the grid is used.
const MIN_LIGHTS: usize = 3;
/// Largest average fraction of the grid's area a light may cover for the
/// grid to be used: above it, most lights reach most columns and the masks
/// would cost more than they save.
const MAX_FILL: f64 = 0.6;

/// The lights of tiled shading (`TiledLights` in WGSL): the frame's local
/// lights, nearest first, the first [`MAX_LOCAL_LIGHTS`](crate::MAX_LOCAL_LIGHTS)
/// in the same order as `FrameGlobals::local_lights`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct TiledLights {
    pub lights: [LocalLightRecord; MAX_TILED_LIGHTS],
}

/// How the shaders find a point's cells (`FrameGlobals::light_grid` and
/// `local_light_count.zw`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GridLayout {
    /// Rows u, v and slab: the cell coordinate of `p` along each is
    /// `dot(row.xyz, p) + row.w`.
    pub rows: [[f32; 4]; 3],
    /// 128-light texels per cell.
    pub texels: u32,
}

/// The masks of one frame's lights.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct GridMasks {
    pub layout: GridLayout,
    /// The texture's texels, row by row.
    pub texels: Vec<[u32; 4]>,
}

#[cfg(test)]
impl GridMasks {
    /// Texels per texture row.
    pub(crate) fn width(&self) -> u32 {
        LIGHT_GRID_SIZE * self.layout.texels
    }
}

/// The masks of `records` (in their order), or `None` when the grid would
/// not pay or could not be exact: fewer than three lights, no ranged light,
/// lights covering most of their bounds, or coordinates too large.
#[cfg(test)]
pub(crate) fn build(records: &[LocalLightRecord]) -> Option<GridMasks> {
    let mut texels = Vec::new();
    let layout = build_into(records, &mut texels)?;
    Some(GridMasks { layout, texels })
}

pub(super) fn build_into(
    records: &[LocalLightRecord],
    out: &mut Vec<[u32; 4]>,
) -> Option<GridLayout> {
    out.clear();
    let records = &records[..records.len().min(MAX_TILED_LIGHTS)];
    if records.len() < MIN_LIGHTS {
        return None;
    }
    let size = f64::from(LIGHT_GRID_SIZE);
    // Each light's centre and reach (None: no range, reaches everywhere).
    let lights = records.iter().map(|r| {
        let [x, y, z, range] = r.position_range.map(f64::from);
        (range > 0.0).then_some(([x, y, z], range * 1.001 * 1.0001))
    });
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for (c, reach) in lights.clone().flatten() {
        for a in 0..3 {
            lo[a] = lo[a].min(c[a] - reach);
            hi[a] = hi[a].max(c[a] + reach);
        }
    }
    if lo[0] > hi[0] {
        return None; // no ranged light
    }
    let extent = [0, 1, 2].map(|a| hi[a] - lo[a]);
    // The slab axis is the narrowest; the columns span the other two.
    let slab = (0..3).min_by(|&a, &b| extent[a].total_cmp(&extent[b]))?;
    let (u, v) = match slab {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let area = extent[u] * extent[v];
    let fill: f64 = lights
        .clone()
        .map(|l| {
            l.map_or(1.0, |(_, reach)| {
                (std::f64::consts::PI * reach * reach / area).min(1.0)
            })
        })
        .sum::<f64>()
        / records.len() as f64;
    if fill.is_nan() || fill > MAX_FILL {
        return None;
    }
    // The f32 mapping the shaders use, and its f64 value for the masks.
    let mut rows = [[0.0f32; 4]; 3];
    let mut map = [(0.0f64, 0.0f64); 3];
    for (row, axis) in [u, v, slab].into_iter().enumerate() {
        let scale = (size / extent[axis]) as f32;
        let offset = (-lo[axis] * f64::from(scale)) as f32;
        let (s, w) = (f64::from(scale), f64::from(offset));
        let largest = lo[axis].abs().max(hi[axis].abs()) * s;
        if !(scale > 0.0
            && scale.is_finite()
            && largest <= MAX_CELL_COORDINATE
            && w.abs() <= MAX_CELL_COORDINATE)
        {
            return None;
        }
        rows[row][axis] = scale;
        rows[row][3] = offset;
        map[row] = (s, w);
    }
    let texels = (records.len() as u32).div_ceil(128);
    let width = (LIGHT_GRID_SIZE * texels) as usize;
    let n = LIGHT_GRID_SIZE as usize;
    out.resize(width * (n + 1), [0; 4]);
    // The cells [first, last] covering [a, b] (cell coordinates), grown by
    // the guard and clamped to the grid.
    let span = |a: f64, b: f64| {
        let first = (a - GUARD).floor().clamp(0.0, size - 1.0) as usize;
        let last = (b + GUARD).floor().clamp(0.0, size - 1.0) as usize;
        (first, last)
    };
    for (i, light) in lights.enumerate() {
        let texel = i / 128;
        let word = (i / 32) % 4;
        let bit = 1u32 << (i % 32);
        let mut set =
            |x: usize, y: usize| out[y * width + x * texels as usize + texel][word] |= bit;
        let Some((c, reach)) = light else {
            for y in 0..=n {
                for x in 0..n {
                    set(x, y);
                }
            }
            continue;
        };
        let cell = |row: usize, axis: usize| c[axis] * map[row].0 + map[row].1;
        // Slabs.
        let centre = cell(2, slab);
        let radius = reach * map[2].0;
        let (first, last) = span(centre - radius, centre + radius);
        for x in first..=last {
            set(x, n);
        }
        // Columns: the disc is an ellipse in cell units.
        let (cu, cv) = (cell(0, u), cell(1, v));
        let (ru, rv) = (reach * map[0].0, reach * map[1].0);
        let (first_row, last_row) = span(cv - rv, cv + rv);
        for y in first_row..=last_row {
            // The row's extent, grown by the guard, and the disc's
            // distance from it.
            let (bottom, top) = (y as f64 - GUARD, y as f64 + 1.0 + GUARD);
            let dv = if cv < bottom {
                bottom - cv
            } else if cv > top {
                cv - top
            } else {
                0.0
            };
            if dv > rv {
                continue;
            }
            let half = ru * (1.0 - (dv / rv) * (dv / rv)).max(0.0).sqrt();
            let (first, last) = span(cu - half, cu + half);
            for x in first..=last {
                set(x, y);
            }
        }
    }
    Some(GridLayout { rows, texels })
}

/// The grid's texture.
struct GridTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    texels: u32,
    id: u64,
}

/// What a frame binds and tells the shaders.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FrameGrid {
    /// The grid's layout, when the frame culls with it.
    pub layout: Option<GridLayout>,
    /// The id of the bound grid texture (0: placeholder).
    pub texture: u64,
    /// The id of the bound tiled-lights buffer (0: placeholder).
    pub lights: u64,
    pub(super) report: ForwardLightingReport,
}

/// The grid's texture and the tiled lights, kept across frames.
#[derive(Default)]
pub(crate) struct LightGrid {
    texture: Option<GridTexture>,
    /// The lights beyond `FrameGlobals::local_lights` (`@group(3)
    /// @binding(8)`), and its id.
    lights: Option<(wgpu::Buffer, u64)>,
    /// The light positions and ranges the current masks were built from,
    /// and the layout (`None`: the grid was not used).
    built: Option<(Vec<[f32; 4]>, Option<GridLayout>)>,
    /// The records last staged into `lights`.
    staged: Vec<LocalLightRecord>,
    /// CPU storage reused when the masks are rebuilt and staged for upload.
    masks: Vec<[u32; 4]>,
    next_id: u64,
    view_grid: view::ViewGrid,
}

impl LightGrid {
    pub(super) fn plan_world_growth(
        &self,
        lights: usize,
        tiled: bool,
        mode: ForwardLightingMode,
    ) -> u64 {
        let uniform = if tiled && self.lights.is_none() {
            size_of::<TiledLights>() as u64
        } else {
            0
        };
        if mode == ForwardLightingMode::Exhaustive || lights < MIN_LIGHTS {
            return uniform;
        }
        let max = if tiled {
            MAX_TILED_LIGHTS
        } else {
            crate::MAX_LOCAL_LIGHTS
        };
        let max_texels = (lights.min(max) as u32).div_ceil(128);
        let current = self.texture.as_ref().map_or(0, |texture| texture.texels);
        let new_texels = (1..=max_texels)
            .rev()
            .find(|&texels| texels != current)
            .unwrap_or(0);
        uniform + u64::from(LIGHT_GRID_SIZE * (LIGHT_GRID_SIZE + 1) * new_texels * 16)
    }

    /// Builds and stages what a frame with `records` needs: the masks, when
    /// they changed, and with `tiled` (more than
    /// [`MAX_LOCAL_LIGHTS`](crate::MAX_LOCAL_LIGHTS) records), the tiled
    /// lights.
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        uploads: &mut crate::upload::UploadQueue,
        records: &[LocalLightRecord],
        tiled: bool,
        request: ViewRequest,
    ) -> Result<FrameGrid, crate::RenderError> {
        use ForwardLightingFallback as Fallback;
        use ForwardLightingMode as Mode;

        let mut frame = FrameGrid {
            report: ForwardLightingReport {
                requested: request.mode,
                effective: Mode::Exhaustive,
                ..ForwardLightingReport::default()
            },
            ..FrameGrid::default()
        };
        if tiled {
            let id = match &self.lights {
                Some((_, id)) => *id,
                None => {
                    self.next_id += 1;
                    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("engine tiled lights"),
                        size: std::mem::size_of::<TiledLights>() as u64,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    self.lights = Some((buffer, self.next_id));
                    self.staged.clear();
                    self.next_id
                }
            };
            let count = records.len().min(MAX_TILED_LIGHTS);
            if self.staged.as_slice() != &records[..count]
                && let Some((buffer, _)) = &self.lights
            {
                let mut lights = TiledLights::zeroed();
                lights.lights[..count].copy_from_slice(&records[..count]);
                uploads.stage_buffer(buffer, 0, bytemuck::bytes_of(&lights))?;
                self.staged.clear();
                self.staged.extend_from_slice(&records[..count]);
            }
            frame.lights = id;
        }
        if request.mode == Mode::Exhaustive {
            return Ok(frame);
        }
        if request.mode.uses_view() {
            let view = if !request.compatible {
                Err(Fallback::SharedShaderInterface)
            } else if records.is_empty() {
                Err(Fallback::NoLocalLights)
            } else {
                view::View::new(
                    request.view,
                    request.projection,
                    request.size,
                    request.camera,
                )
            };
            match view {
                Ok(view) => {
                    let modes: &[Mode] = if request.mode == Mode::ViewGpu {
                        &[Mode::ViewGpu, Mode::ViewCpu]
                    } else {
                        &[Mode::ViewCpu]
                    };
                    for &mode in modes {
                        match self.view_grid.prepare(
                            device,
                            uploads,
                            view,
                            records,
                            mode,
                            &mut self.next_id,
                            &mut self.masks,
                        )? {
                            Ok(prepared) => {
                                frame.layout = Some(prepared.layout);
                                frame.texture = prepared.texture;
                                frame.report.effective = mode;
                                frame.report.view_cells = prepared.cells;
                                frame.report.view_memberships = prepared.memberships;
                                frame.report.view_mask_bytes = prepared.bytes;
                                frame.report.view_upload_bytes = prepared.upload_bytes;
                                frame.report.view_bounds_rebuilt = prepared.bounds_rebuilt;
                                frame.report.view_dispatches = u32::from(prepared.dispatch);
                                return Ok(frame);
                            }
                            Err(reason) => {
                                frame.report.fallback.get_or_insert(reason);
                                if reason == Fallback::GridLimit {
                                    break;
                                }
                            }
                        }
                    }
                }
                Err(reason) => frame.report.fallback = Some(reason),
            }
        }
        let layout = match self.cached_layout(records) {
            Some(layout) => layout,
            None => {
                let layout = build_into(records, &mut self.masks);
                if let Some(layout) = layout {
                    self.upload(device, uploads, layout);
                }
                self.cache_layout(records, layout);
                layout
            }
        };
        if let (Some(layout), Some(texture)) = (layout, &self.texture) {
            frame.layout = Some(layout);
            frame.texture = texture.id;
            frame.report.effective = Mode::WorldGrid;
        } else {
            frame
                .report
                .fallback
                .get_or_insert(Fallback::WorldGridInapplicable);
        }
        Ok(frame)
    }

    /// Looks up the layout for these lights in their current order. A hit
    /// can also mean the grid was inapplicable.
    pub(super) fn cached_layout(&self, records: &[LocalLightRecord]) -> Option<Option<GridLayout>> {
        let (positions, layout) = self.built.as_ref()?;
        positions
            .iter()
            .eq(records
                .iter()
                .take(MAX_TILED_LIGHTS)
                .map(|r| &r.position_range))
            .then_some(*layout)
    }

    pub(super) fn cache_layout(
        &mut self,
        records: &[LocalLightRecord],
        layout: Option<GridLayout>,
    ) {
        let (positions, cached) = self.built.get_or_insert_with(|| (Vec::new(), None));
        positions.clear();
        positions.extend(
            records
                .iter()
                .take(MAX_TILED_LIGHTS)
                .map(|r| r.position_range),
        );
        *cached = layout;
    }

    pub(super) fn capacities(&self) -> [usize; 4] {
        [
            self.built
                .as_ref()
                .map_or(0, |(positions, _)| positions.capacity()),
            self.staged.capacity(),
            self.masks.capacity(),
            self.view_grid.capacity(),
        ]
    }

    /// Stages `masks` into the texture, made anew when its size changes.
    fn upload(
        &mut self,
        device: &wgpu::Device,
        uploads: &mut crate::upload::UploadQueue,
        layout: GridLayout,
    ) {
        let texels = layout.texels;
        let width = LIGHT_GRID_SIZE * texels;
        if self.texture.as_ref().is_none_or(|t| t.texels != texels) {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("engine light grid"),
                size: wgpu::Extent3d {
                    width,
                    height: LIGHT_GRID_SIZE + 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Uint,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            self.next_id += 1;
            self.texture = Some(GridTexture {
                view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
                texture,
                texels,
                id: self.next_id,
            });
        }
        if let Some(texture) = &self.texture {
            uploads.stage_texture(
                &texture.texture,
                crate::upload::TextureRegion {
                    mip_level: 0,
                    x: 0,
                    y: 0,
                    width,
                    height: LIGHT_GRID_SIZE + 1,
                },
                width * 16,
                bytemuck::cast_slice(&self.masks),
            );
        }
    }

    /// The grid texture's view, when a frame binds it.
    pub(crate) fn view(&self, frame: &FrameGrid) -> Option<&wgpu::TextureView> {
        self.view_grid.texture(frame.texture).or_else(|| {
            self.texture
                .as_ref()
                .filter(|t| frame.texture != 0 && t.id == frame.texture)
                .map(|t| &t.view)
        })
    }

    /// The tiled lights, when a frame binds them.
    pub(crate) fn lights(&self, frame: &FrameGrid) -> Option<&wgpu::Buffer> {
        self.lights
            .as_ref()
            .filter(|(_, id)| frame.lights != 0 && *id == frame.lights)
            .map(|(b, _)| b)
    }

    pub(super) fn start_frame(&mut self) {
        self.view_grid.start_frame();
    }

    pub(super) fn submitted(&mut self) {
        self.view_grid.submitted();
    }

    pub(super) fn encode_view(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        self.view_grid.encode(encoder, timestamps);
    }

    /// Drops the texture and the tiled lights (made anew on next need).
    pub(crate) fn trim(&mut self) {
        self.texture = None;
        self.lights = None;
        self.built = None;
        self.staged = Vec::new();
        self.masks = Vec::new();
        self.view_grid = view::ViewGrid::default();
    }
}

impl LightGrid {
    pub(super) fn inventory(&self, collector: &mut super::budget::Collector) {
        if let Some(grid) = &self.texture {
            collector.texture(super::budget::TextureOwner::Lighting, &grid.texture);
        }
        if let Some((lights, _)) = &self.lights {
            collector.buffer(lights);
        }
        if let Some((positions, _)) = &self.built {
            collector.vec(positions);
        }
        collector.vec(&self.staged);
        collector.vec(&self.masks);
        self.view_grid.inventory(collector);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn light(p: [f32; 3], range: f32) -> LocalLightRecord {
        LocalLightRecord {
            position_range: [p[0], p[1], p[2], range],
            ..LocalLightRecord::default()
        }
    }

    /// A small deterministic generator (xorshift).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 40) as f32 / (1u64 << 24) as f32
        }
        fn range(&mut self, a: f32, b: f32) -> f32 {
            a + (b - a) * self.next()
        }
    }

    /// The shader's cell index, in f32 as written (`fused`: with the
    /// product and sum fused), nudged by `ulps` ulps.
    fn cell(row: [f32; 4], p: [f32; 3], fused: bool, ulps: i32) -> usize {
        let dot = row[0] * p[0] + row[1] * p[1] + row[2] * p[2];
        let x = if fused {
            // One rounding: the axis term is exact in f64.
            (f64::from(row[0]) * f64::from(p[0])
                + f64::from(row[1]) * f64::from(p[1])
                + f64::from(row[2]) * f64::from(p[2])
                + f64::from(row[3])) as f32
        } else {
            dot + row[3]
        };
        let x = f32::from_bits((x.to_bits() as i64 + i64::from(ulps)).max(0) as u32);
        let size = LIGHT_GRID_SIZE as f32;
        x.clamp(0.0, size - 1.0) as usize
    }

    fn bits(masks: &GridMasks, p: [f32; 3], fused: bool, ulps: i32) -> Vec<u32> {
        let rows = masks.layout.rows;
        let (u, v, t) = (
            cell(rows[0], p, fused, ulps),
            cell(rows[1], p, fused, ulps),
            cell(rows[2], p, fused, ulps),
        );
        let width = masks.width() as usize;
        let n = LIGHT_GRID_SIZE as usize;
        let texels = masks.layout.texels as usize;
        (0..texels * 4)
            .map(|w| {
                let column = masks.texels[v * width + u * texels + w / 4][w % 4];
                let slab = masks.texels[n * width + t * texels + w / 4][w % 4];
                column & slab
            })
            .collect()
    }

    /// Checks, for points within reach of each light, that the light's bit
    /// is set wherever the shader could look.
    fn check_reachable(records: &[LocalLightRecord], rng: &mut Rng, points: usize) -> usize {
        let masks = build(records).expect("grid");
        let mut checked = 0;
        for (i, r) in records.iter().enumerate() {
            let [x, y, z, range] = r.position_range;
            let reach = if range > 0.0 { range * 1.001 } else { 50.0 };
            for k in 0..points {
                // Half on the sphere's surface, half inside.
                let (a, b) = (rng.range(0.0, std::f32::consts::TAU), rng.range(-1.0, 1.0));
                let s = (1.0 - b * b).sqrt();
                let radius = if k % 2 == 0 {
                    reach
                } else {
                    reach * rng.next()
                };
                let p = [
                    x + radius * s * a.cos(),
                    y + radius * b,
                    z + radius * s * a.sin(),
                ];
                for fused in [false, true] {
                    for ulps in [-4, 0, 4] {
                        let word = bits(&masks, p, fused, ulps)[i / 32];
                        assert!(
                            word & (1 << (i % 32)) != 0,
                            "light {i} at {p:?} (fused {fused}, {ulps} ulps) not in its cells"
                        );
                    }
                }
                checked += 1;
            }
        }
        checked
    }

    #[test]
    fn every_light_is_in_the_cells_it_reaches() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for case in 0..40 {
            let count = [3, 5, 16, 17, 64, 129, 256][case % 7];
            let spread = [2.0, 20.0, 300.0][case % 3];
            let centre = [0.0, 1000.0, -5000.0][case % 3];
            let records: Vec<_> = (0..count)
                .map(|i| {
                    let p = [
                        centre + rng.range(-spread, spread),
                        rng.range(-spread, spread) * [0.1, 1.0, 0.3][case % 3],
                        rng.range(-spread, spread),
                    ];
                    // Every 13th light unranged on some cases, the rest
                    // small enough to cull.
                    let range = if case % 4 == 1 && i % 13 == 0 {
                        0.0
                    } else {
                        rng.range(0.01, spread * 0.2)
                    };
                    light(p, range)
                })
                .collect();
            if build(&records).is_none() {
                continue;
            }
            assert!(check_reachable(&records, &mut rng, 24) > 0);
        }
    }

    #[test]
    fn lights_on_cell_borders_and_each_slab_axis() {
        let mut rng = Rng(7);
        for slab in 0..3 {
            // Lights on a lattice of whole numbers, so their spheres end on
            // cell borders, thin along `slab`.
            let records: Vec<_> = (0..16)
                .map(|i| {
                    let mut p = [(i % 4) as f32 * 4.0, (i / 4) as f32 * 4.0, 0.0];
                    p.rotate_right((slab + 1) % 3);
                    light(p, 1.0)
                })
                .collect();
            let masks = build(&records).expect("grid");
            assert!(masks.layout.rows[2][slab] > 0.0, "slab axis {slab}");
            check_reachable(&records, &mut rng, 64);
        }
    }

    #[test]
    fn the_masks_cull() {
        // S07-like: 16 lights of range 6.5 on rings above a ground.
        let records: Vec<_> = (0..16)
            .map(|i| {
                let a = i as f32 / 16.0 * std::f32::consts::TAU;
                let r = 2.0 + (i % 4) as f32 * 2.1;
                light([a.cos() * r, 1.6 + (i % 3) as f32 * 0.4, a.sin() * r], 6.5)
            })
            .collect();
        let masks = build(&records).expect("grid");
        assert_eq!(masks.layout.texels, 1);
        assert!(masks.layout.rows[2][1] > 0.0, "y is the slab axis");
        // Average candidates over ground points within the lights' bounds.
        let mut total = 0;
        let mut points = 0;
        for x in -11..=11 {
            for z in -11..=11 {
                total += bits(&masks, [x as f32, 0.0, z as f32], false, 0)[0].count_ones();
                points += 1;
            }
        }
        let average = total as f64 / points as f64;
        assert!(average < 9.0, "{average}");
        check_reachable(&records, &mut Rng(3), 64);
    }

    #[test]
    fn unranged_lights_are_everywhere() {
        let mut records: Vec<_> = (0..4)
            .map(|i| light([i as f32 * 10.0, 0.0, 0.0], 1.0))
            .collect();
        records.insert(2, light([5.0, 0.0, 0.0], 0.0));
        let masks = build(&records).expect("grid");
        for p in [
            [-1000.0, 5.0, 3.0],
            [15.0, 0.0, 0.0],
            [1e9, -1e9, 0.0],
            [f32::NAN; 3],
        ] {
            assert!(bits(&masks, p, false, 0)[0] & 0b100 != 0, "{p:?}");
        }
    }

    #[test]
    fn when_the_grid_is_not_used() {
        let ranged = |n: usize, range: f32, spacing: f32| -> Vec<_> {
            (0..n)
                .map(|i| light([i as f32 * spacing, 0.0, (i % 3) as f32 * spacing], range))
                .collect()
        };
        // Too few lights.
        assert!(build(&ranged(2, 1.0, 10.0)).is_none());
        assert!(build(&ranged(3, 1.0, 10.0)).is_some());
        // No ranged light.
        assert!(build(&ranged(4, 0.0, 10.0)).is_none());
        // Lights covering their whole bounds.
        assert!(build(&ranged(8, 100.0, 1.0)).is_none());
        // Coordinates too large for f32 cells.
        let far: Vec<_> = (0..4)
            .map(|i| light([1e7 + i as f32 * 4.0, 0.0, i as f32 * 4.0], 0.5))
            .collect();
        assert!(build(&far).is_none());
        // Up to 256 lights, two texels per cell above 128.
        assert_eq!(build(&ranged(129, 1.0, 10.0)).unwrap().layout.texels, 2);
        assert_eq!(build(&ranged(300, 1.0, 10.0)).unwrap().layout.texels, 2);
    }

    #[test]
    fn layout_matches_wgsl() {
        assert_eq!(std::mem::size_of::<TiledLights>(), 48 * MAX_TILED_LIGHTS);
    }
}
