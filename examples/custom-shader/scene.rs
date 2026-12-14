//! The custom-shader scene.
//!
//! Everything here is application code built on the engine's generic
//! plumbing:
//!
//! * an application WGSL material (`field.wgsl`, vertex + fragment);
//! * a mesh with two custom vertex attributes (`field`, `Float32x2` at
//!   location 5, and `tile`, `Uint32` at location 6);
//! * an application storage buffer (the displacement table) rewritten by
//!   the CPU every frame and read by the vertex shader;
//! * a compute pass ([`ComputeTask`], `lift.wgsl`) in
//!   [`FrameHooks::before_main_pass`] writing a second storage buffer that
//!   the same frame's draw reads;
//! * a post-processing pass ([`FullscreenPass`], `grade.wgsl`) in
//!   [`FrameHooks::after_main_pass`], toggled with `V`.

use std::cell::Cell;
use std::rc::Rc;

use bytemuck::{Pod, Zeroable};
use engine_core::glam::Vec3;
use engine_core::{Camera, Color, MeshBuilder, MeshData, OrbitController, VertexFormat};
use engine_render::shader::SHADER_PRELUDE;
use engine_render::{
    wgpu, BufferHandle, ComputeTask, Engine, FrameContext, FrameHooks, FullscreenPass,
    FullscreenPassDesc, Material, Node, RenderMode, Scene,
};
use examples_common::{style, Example, ExampleError, ExampleInfo, Key, Setup};

/// The material shader (the engine prelude is prepended at registration).
pub const FIELD_WGSL: &str = include_str!("field.wgsl");
/// The compute shader writing the per-tile lift.
pub const LIFT_WGSL: &str = include_str!("lift.wgsl");
/// The post-processing fragment shader.
pub const GRADE_WGSL: &str = include_str!("grade.wgsl");

/// Tiles per side of the field.
pub const TILES: u32 = 8;
/// Quads per side of one tile.
pub const TILE_QUADS: u32 = 16;
/// Distance between tile centres.
pub const TILE_PITCH: f32 = 1.0;
/// Edge length of one tile (the rest of the pitch is a gap).
pub const TILE_SIZE: f32 = 0.92;
/// Shader location of the `field` attribute.
pub const FIELD_LOCATION: u32 = 5;
/// Shader location of the `tile` attribute.
pub const TILE_LOCATION: u32 = 6;

/// One wave of the displacement table (mirrors `Wave` in the WGSL).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct WaveParams {
    /// xy = unit direction, z = amplitude, w = wavelength.
    pub shape: [f32; 4],
    /// x = speed, y = phase offset.
    pub motion: [f32; 4],
}

/// The displacement table (mirrors `DisplacementTable` in the WGSL).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct DisplacementTable {
    /// x = time, y = active waves, z = lift amplitude, w = lift speed.
    pub header: [f32; 4],
    /// x = tiles per side, y = tile pitch.
    pub grid: [f32; 4],
    /// Colour at the troughs (linear).
    pub low_color: [f32; 4],
    /// Colour at the crests (linear).
    pub high_color: [f32; 4],
    /// Colour added by the pulse glow (linear).
    pub glow_color: [f32; 4],
    /// The waves.
    pub waves: [WaveParams; 4],
}

impl DisplacementTable {
    /// The table at `time` seconds. `amplitude` scales every wave.
    pub fn at(time: f32, amplitude: f32) -> Self {
        let wave = |angle: f32, amp: f32, length: f32, speed: f32, phase: f32| {
            // The directions turn slowly, so the CPU really has new data
            // to upload every frame.
            let angle = angle + 0.07 * time;
            WaveParams {
                shape: [angle.cos(), angle.sin(), amp * amplitude, length],
                motion: [speed, phase, 0.0, 0.0],
            }
        };
        let color = |c: Color| c.to_array();
        Self {
            header: [time, 3.0, 0.22, 2.4],
            grid: [TILES as f32, TILE_PITCH, 0.0, 0.0],
            low_color: color(Color::from_srgb(0.06, 0.14, 0.36, 1.0)),
            high_color: color(Color::from_srgb(0.38, 0.78, 0.74, 1.0)),
            glow_color: color(Color::from_srgb(0.85, 0.42, 0.16, 1.0)),
            waves: [
                wave(0.3, 0.16, 3.1, 0.9, 0.0),
                wave(2.1, 0.10, 1.7, 1.3, 1.0),
                wave(4.0, 0.06, 0.9, 0.7, 2.0),
                WaveParams::default(),
            ],
        }
    }
}

/// The tiled field mesh: positions plus the two custom attributes.
pub fn field_mesh() -> Result<MeshData, ExampleError> {
    let side = TILE_QUADS + 1;
    let half = (TILES as f32 - 1.0) * TILE_PITCH * 0.5;
    let mut positions = Vec::new();
    let mut field = Vec::new();
    let mut tile_ids = Vec::new();
    let mut indices = Vec::new();
    for tile in 0..TILES * TILES {
        let centre_x = (tile % TILES) as f32 * TILE_PITCH - half;
        let centre_z = (tile / TILES) as f32 * TILE_PITCH - half;
        let first = positions.len() as u32;
        for j in 0..side {
            for i in 0..side {
                let u = i as f32 / TILE_QUADS as f32;
                let v = j as f32 / TILE_QUADS as f32;
                positions.push([
                    centre_x + (u - 0.5) * TILE_SIZE,
                    0.0,
                    centre_z + (v - 0.5) * TILE_SIZE,
                ]);
                field.push([u, v]);
                tile_ids.push(tile);
            }
        }
        for j in 0..TILE_QUADS {
            for i in 0..TILE_QUADS {
                let a = first + j * side + i;
                let b = a + side;
                // Counter-clockwise seen from above (+Y).
                indices.extend_from_slice(&[a, b, b + 1, a, b + 1, a + 1]);
            }
        }
    }
    Ok(MeshBuilder::new()
        .positions(&positions)
        .custom(
            0,
            VertexFormat::Float32x2,
            FIELD_LOCATION,
            bytemuck::cast_slice(&field),
        )
        .custom(
            1,
            VertexFormat::Uint32,
            TILE_LOCATION,
            bytemuck::cast_slice(&tile_ids),
        )
        .indices_u32(&indices)
        .build()?)
}

/// Switches shared between the example (keys) and its hooks.
#[derive(Debug)]
pub struct Toggles {
    /// Post-processing on/off (`V`).
    pub post: Cell<bool>,
    /// Compute pass on/off (`C`); when off the lift buffer keeps its last
    /// contents.
    pub compute: Cell<bool>,
}

/// The frame hooks: the compute pass before and the post-processing pass
/// after the main pass. They own device objects, created lazily from the
/// frame context.
pub struct FieldHooks {
    toggles: Rc<Toggles>,
    table: BufferHandle,
    lift: BufferHandle,
    compute: Option<ComputeTask>,
    post: Option<FullscreenPass>,
    sampler: Option<wgpu::Sampler>,
    failed: bool,
}

impl FieldHooks {
    fn report(&mut self, what: &str, error: &dyn std::fmt::Display) {
        if !self.failed {
            eprintln!("[custom-shader] {what} failed: {error}");
        }
        self.failed = true;
    }
}

/// The intermediate (scene colour) format used while post-processing:
/// linear, filterable, MSAA-resolvable.
pub const SCENE_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

impl FrameHooks for FieldHooks {
    fn intermediate_format(&self) -> Option<wgpu::TextureFormat> {
        (self.toggles.post.get() && !self.failed).then_some(SCENE_COLOR_FORMAT)
    }

    fn before_main_pass(&mut self, ctx: &mut FrameContext<'_>) {
        if !self.toggles.compute.get() {
            return;
        }
        if self.compute.is_none() {
            match ComputeTask::new(ctx.device, "lift", LIFT_WGSL, "update_lift", None) {
                Ok(task) => self.compute = Some(task),
                Err(e) => return self.report("compute pipeline", &e),
            }
        }
        let (Some(task), Some(table), Some(lift)) = (
            &self.compute,
            ctx.storage_buffer(self.table),
            ctx.storage_buffer(self.lift),
        ) else {
            return;
        };
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lift"),
            layout: &task.bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: table.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lift.as_entire_binding(),
                },
            ],
        });
        let tiles = TILES * TILES;
        task.dispatch(ctx.encoder, &[&group], [tiles.div_ceil(64), 1, 1]);
    }

    fn after_main_pass(&mut self, ctx: &mut FrameContext<'_>) {
        // The engine renders into the intermediate only when
        // `intermediate_format` said so; then this pass must write the
        // output.
        if ctx.scene_color_format != SCENE_COLOR_FORMAT {
            return;
        }
        if self.post.as_ref().map(FullscreenPass::format) != Some(ctx.output_format) {
            let source = format!(
                "const ENCODE_SRGB: bool = {};\n{GRADE_WGSL}",
                !ctx.output_format.is_srgb()
            );
            let desc = FullscreenPassDesc {
                label: "grade",
                fragment_wgsl: &source,
                fragment_entry: None,
                format: ctx.output_format,
                blend: None,
                bind_group_layouts: None,
            };
            match FullscreenPass::new(ctx.device, &desc) {
                Ok(pass) => self.post = Some(pass),
                Err(e) => return self.report("post-processing pipeline", &e),
            }
        }
        let sampler = self.sampler.get_or_insert_with(|| {
            ctx.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("grade"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            })
        });
        let Some(pass) = &self.post else {
            return;
        };
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grade"),
            layout: &pass.bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(ctx.scene_color),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        pass.draw(ctx.encoder, ctx.output_view, &[&group], None);
    }
}

/// Example state.
pub struct CustomShader {
    /// The displacement table (CPU-written storage buffer).
    pub table: BufferHandle,
    /// The per-tile lift (compute-written storage buffer).
    pub lift: BufferHandle,
    /// Hook switches.
    pub toggles: Rc<Toggles>,
    /// Wave amplitude scale (`+`/`-`).
    pub amplitude: f32,
    /// Mouse-driven camera.
    pub orbit: OrbitController,
}

impl CustomShader {
    /// Rewrites the displacement table for `time` (one storage-buffer
    /// upload).
    pub fn write_table(&self, scene: &mut Scene, time: f32) -> Result<(), ExampleError> {
        let table = DisplacementTable::at(time, self.amplitude);
        scene.update_buffer(self.table, 0, bytemuck::bytes_of(&table))?;
        Ok(())
    }
}

impl Example for CustomShader {
    fn info() -> ExampleInfo {
        ExampleInfo {
            controls: "V post-processing on/off, C compute pass on/off, +/- wave \
                       amplitude, left-drag orbit, right/shift-drag pan, scroll zoom, Esc quits",
            mode: RenderMode::Continuous,
            screenshot_time: 2.6,
            ..ExampleInfo::new("custom-shader", "custom shader — engine example")
        }
    }

    fn build(scene: &mut Scene, _setup: &Setup<'_>) -> Result<Self, ExampleError> {
        style::apply(scene);
        let shader = scene.add_shader("field", &format!("{SHADER_PRELUDE}\n{FIELD_WGSL}"))?;
        let table = scene.add_buffer(bytemuck::bytes_of(&DisplacementTable::at(0.0, 1.0)).to_vec());
        let lift = scene.add_buffer(vec![0; (TILES * TILES) as usize * 16]);
        let material = scene.add_material(
            Material::custom(shader)
                .with_buffer(table)
                .with_buffer(lift)
                .double_sided(),
        )?;
        let mesh = scene.add_mesh(field_mesh()?)?;
        scene.add_node(Node::new(mesh, material));
        scene.set_camera(Camera::perspective(38f32.to_radians(), 0.1, 200.0));
        let mut orbit = OrbitController::new(Vec3::new(0.0, -0.6, 0.4), 12.5);
        orbit.pitch = 0.62;
        orbit.yaw = 0.5;
        orbit.min_distance = 2.0;
        orbit.max_distance = 60.0;
        Ok(Self {
            table,
            lift,
            toggles: Rc::new(Toggles {
                post: Cell::new(true),
                compute: Cell::new(true),
            }),
            amplitude: 1.0,
            orbit,
        })
    }

    fn hooks(&mut self) -> Option<Box<dyn FrameHooks>> {
        Some(Box::new(FieldHooks {
            toggles: Rc::clone(&self.toggles),
            table: self.table,
            lift: self.lift,
            compute: None,
            post: None,
            sampler: None,
            failed: false,
        }))
    }

    fn orbit(&mut self) -> Option<&mut OrbitController> {
        Some(&mut self.orbit)
    }

    fn update(&mut self, engine: &mut Engine, time: f32) {
        if let Err(e) = self.write_table(engine.scene_mut(), time) {
            eprintln!("[custom-shader] table update failed: {e}");
        }
    }

    fn key(&mut self, key: Key, engine: &mut Engine) -> bool {
        match key {
            Key::Char('v') => {
                self.toggles.post.set(!self.toggles.post.get());
                println!(
                    "[custom-shader] post-processing {}",
                    on_off(self.toggles.post.get())
                );
            }
            Key::Char('c') => {
                self.toggles.compute.set(!self.toggles.compute.get());
                println!(
                    "[custom-shader] compute pass {}",
                    on_off(self.toggles.compute.get())
                );
            }
            Key::Char('+' | '=') => self.amplitude = (self.amplitude * 1.25).min(4.0),
            Key::Char('-') => self.amplitude = (self.amplitude / 1.25).max(0.1),
            _ => return false,
        }
        // Hook state is invisible to the scene: request a frame explicitly
        // (matters only if the example is switched to on-demand mode).
        engine.request_frame();
        true
    }
}

fn on_off(on: bool) -> &'static str {
    if on {
        "on"
    } else {
        "off"
    }
}
