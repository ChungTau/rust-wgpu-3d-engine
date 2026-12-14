//! The on-demand-rendering scene: a static arrangement of shapes that is
//! only re-rendered when something changes.

use engine_core::glam::{Mat4, Vec3};
use engine_core::{primitives, Camera, OrbitController};
use engine_render::{Engine, Material, MaterialHandle, Node, NodeHandle, RenderMode, Scene};
use examples_common::{style, Example, ExampleError, ExampleInfo, Key, Setup};

/// Rotation applied to the torus by one `R` press or one mutation.
pub const STEP: f32 = 15.0 * std::f32::consts::PI / 180.0;

/// Example state.
pub struct OnDemand {
    /// The torus that `R` (and `--idle-check`) rotates.
    pub torus: NodeHandle,
    /// Current torus rotation about Y.
    pub angle: f32,
    /// The sphere's material, recoloured by `C`.
    pub sphere_material: MaterialHandle,
    /// Index of the sphere's palette colour.
    pub color: usize,
    /// Mouse-driven camera.
    pub orbit: OrbitController,
    /// Time of the previous tick (continuous-mode spinning).
    last_time: Option<f32>,
}

impl OnDemand {
    /// The torus transform for `angle`.
    pub fn torus_transform(angle: f32) -> Mat4 {
        Mat4::from_translation(Vec3::new(1.3, 0.75, -0.4))
            * Mat4::from_rotation_y(angle)
            * Mat4::from_rotation_x(1.1)
    }

    /// Rotates the torus by `delta` radians (one scene mutation).
    pub fn rotate(&mut self, scene: &mut Scene, delta: f32) {
        self.angle += delta;
        let _ = scene.set_node_transform(self.torus, Self::torus_transform(self.angle));
    }
}

impl Example for OnDemand {
    fn info() -> ExampleInfo {
        ExampleInfo {
            controls: "R rotate the torus, C recolour the sphere, Space continuous/on-demand, \
                       P pause/resume, left-drag orbit, right/shift-drag pan, scroll zoom, \
                       Esc quits",
            mode: RenderMode::OnDemand,
            // Tick the engine at 60 Hz even when idle, so the statistics
            // show idle ticks that submit nothing.
            tick_hz: Some(60),
            stats_overlay: true,
            ..ExampleInfo::new(
                "on-demand-rendering",
                "on-demand rendering — engine example",
            )
        }
    }

    fn build(scene: &mut Scene, _setup: &Setup<'_>) -> Result<Self, ExampleError> {
        style::apply(scene);
        style::add_ground(scene, 9.0, 0.0)?;
        let lit =
            |scene: &mut Scene, i: usize| scene.add_material(Material::lit(style::palette(i)));

        let sphere = scene.add_mesh(primitives::uv_sphere(0.7, 64, 32))?;
        let sphere_material = lit(scene, 4)?;
        scene.add_node(
            Node::new(sphere, sphere_material)
                .with_transform(Mat4::from_translation(Vec3::new(-1.2, 0.7, 0.3))),
        );

        let torus = scene.add_mesh(primitives::torus(0.6, 0.22, 96, 48))?;
        let torus_material = lit(scene, 2)?;
        let torus = scene
            .add_node(Node::new(torus, torus_material).with_transform(Self::torus_transform(0.0)));

        let cube = scene.add_mesh(primitives::cube(0.8))?;
        let cube_material = lit(scene, 0)?;
        scene.add_node(Node::new(cube, cube_material).with_transform(
            Mat4::from_translation(Vec3::new(0.2, 0.4, 1.4)) * Mat4::from_rotation_y(0.5),
        ));

        let cylinder = scene.add_mesh(primitives::cylinder(0.35, 1.6, 48))?;
        let cylinder_material = lit(scene, 1)?;
        scene.add_node(
            Node::new(cylinder, cylinder_material)
                .with_transform(Mat4::from_translation(Vec3::new(-0.3, 0.8, -1.5))),
        );

        scene.set_camera(Camera::perspective(40f32.to_radians(), 0.1, 100.0));
        let mut orbit = OrbitController::new(Vec3::new(0.0, 0.5, 0.0), 7.0);
        orbit.pitch = 0.5;
        orbit.yaw = 0.45;
        orbit.min_distance = 2.0;
        orbit.max_distance = 40.0;
        Ok(Self {
            torus,
            angle: 0.0,
            sphere_material,
            color: 4,
            orbit,
            last_time: None,
        })
    }

    fn orbit(&mut self) -> Option<&mut OrbitController> {
        Some(&mut self.orbit)
    }

    fn update(&mut self, engine: &mut Engine, time: f32) {
        // Only continuous mode animates. In on-demand mode this must not
        // touch the scene, or every tick would request a frame.
        let previous = self.last_time.replace(time);
        if engine.scheduler().mode() == RenderMode::Continuous && !engine.scheduler().is_paused() {
            let dt = previous.map_or(0.0, |p| (time - p).max(0.0));
            self.rotate(engine.scene_mut(), dt * 1.2);
        }
    }

    fn key(&mut self, key: Key, engine: &mut Engine) -> bool {
        match key {
            Key::Char('r') => self.rotate(engine.scene_mut(), STEP),
            Key::Char('c') => {
                self.color = (self.color + 1) % 6;
                if let Some(material) = engine.scene_mut().material_mut(self.sphere_material) {
                    material.set_base_color(style::palette(self.color));
                }
            }
            Key::Space => {
                let mode = match engine.scheduler().mode() {
                    RenderMode::OnDemand => RenderMode::Continuous,
                    RenderMode::Continuous => RenderMode::OnDemand,
                };
                engine.set_render_mode(mode);
                println!("[on-demand-rendering] mode: {mode:?}");
            }
            Key::Char('p') => {
                if engine.scheduler().is_paused() {
                    engine.resume();
                    println!("[on-demand-rendering] resumed");
                } else {
                    engine.pause();
                    println!("[on-demand-rendering] paused");
                }
            }
            _ => return false,
        }
        true
    }

    fn mutate(&mut self, engine: &mut Engine) {
        self.rotate(engine.scene_mut(), STEP);
    }
}
