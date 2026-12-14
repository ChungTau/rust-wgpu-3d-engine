//! Mouse input mapped onto [`OrbitController`].
//!
//! The mapping is windowing-agnostic (plain positions, buttons and scroll
//! amounts) so it can be unit-tested; the runner feeds it winit events.
//!
//! * left drag: orbit;
//! * right drag, middle drag or shift + left drag: pan (content follows the
//!   pointer);
//! * scroll: zoom (perspective: distance; orthographic: view height).

use engine_core::glam::Vec2;
use engine_core::{Camera, OrbitController, Viewport};

/// A pointer button.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PointerButton {
    /// Primary button.
    Left,
    /// Secondary button.
    Right,
    /// Wheel button.
    Middle,
}

/// Drag and scroll state.
#[derive(Clone, Debug)]
pub struct OrbitInput {
    left: bool,
    right: bool,
    middle: bool,
    shift: bool,
    cursor: Option<Vec2>,
    /// Radians of orbit per pixel dragged.
    pub orbit_speed: f32,
    /// Zoom factor per scroll line (> 1).
    pub zoom_per_line: f32,
    /// Zoom factor per scrolled pixel (trackpads), as an exponent base.
    pub zoom_per_pixel: f32,
}

impl Default for OrbitInput {
    fn default() -> Self {
        Self {
            left: false,
            right: false,
            middle: false,
            shift: false,
            cursor: None,
            orbit_speed: 0.008,
            zoom_per_line: 1.12,
            zoom_per_pixel: 1.004,
        }
    }
}

impl OrbitInput {
    /// Idle input state with default speeds.
    pub fn new() -> Self {
        Self::default()
    }

    /// Updates the shift modifier.
    pub fn set_shift(&mut self, pressed: bool) {
        self.shift = pressed;
    }

    /// Records a button press or release.
    pub fn button(&mut self, button: PointerButton, pressed: bool) {
        match button {
            PointerButton::Left => self.left = pressed,
            PointerButton::Right => self.right = pressed,
            PointerButton::Middle => self.middle = pressed,
        }
    }

    /// Forgets the cursor (it left the window) and releases all buttons.
    pub fn reset(&mut self) {
        self.cursor = None;
        self.left = false;
        self.right = false;
        self.middle = false;
    }

    /// Whether a drag is in progress.
    pub fn is_dragging(&self) -> bool {
        self.left || self.right || self.middle
    }

    /// Handles a cursor move to `position` (pixels, y down). Returns `true`
    /// if `orbit` changed; apply it to the camera then.
    pub fn cursor_moved(
        &mut self,
        position: Vec2,
        orbit: &mut OrbitController,
        camera: &Camera,
        viewport: &Viewport,
    ) -> bool {
        let previous = self.cursor.replace(position);
        let Some(previous) = previous else {
            return false;
        };
        let delta = position - previous;
        if delta == Vec2::ZERO {
            return false;
        }
        let pan = self.right || self.middle || (self.left && self.shift);
        if pan {
            orbit.pan(delta, viewport, &camera.projection);
            true
        } else if self.left {
            orbit.orbit(-delta.x * self.orbit_speed, delta.y * self.orbit_speed);
            true
        } else {
            false
        }
    }

    /// Handles a scroll of `lines` lines (positive = away from the user,
    /// zooming in). Updates `orbit` and `camera`; returns `true` if
    /// anything changed.
    pub fn scroll_lines(
        &mut self,
        lines: f32,
        orbit: &mut OrbitController,
        camera: &mut Camera,
    ) -> bool {
        self.zoom(self.zoom_per_line.powf(lines), orbit, camera)
    }

    /// Handles a pixel-precise scroll (trackpads) of `pixels` pixels.
    pub fn scroll_pixels(
        &mut self,
        pixels: f32,
        orbit: &mut OrbitController,
        camera: &mut Camera,
    ) -> bool {
        self.zoom(self.zoom_per_pixel.powf(pixels), orbit, camera)
    }

    fn zoom(&mut self, factor: f32, orbit: &mut OrbitController, camera: &mut Camera) -> bool {
        if !factor.is_finite() || factor <= 0.0 || factor == 1.0 {
            return false;
        }
        let before = (*orbit, camera.projection);
        orbit.zoom_camera(camera, factor);
        before != (*orbit, camera.projection)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::glam::Vec3;

    fn setup() -> (OrbitController, Camera, Viewport) {
        let orbit = OrbitController::new(Vec3::ZERO, 5.0);
        let mut camera = Camera::perspective(1.0, 0.1, 100.0);
        orbit.apply(&mut camera);
        (orbit, camera, Viewport::from_size(800.0, 600.0))
    }

    #[test]
    fn left_drag_orbits_and_hover_does_nothing() {
        let (mut orbit, camera, viewport) = setup();
        let mut input = OrbitInput::new();
        assert!(!input.cursor_moved(Vec2::new(10.0, 10.0), &mut orbit, &camera, &viewport));
        assert!(!input.cursor_moved(Vec2::new(20.0, 10.0), &mut orbit, &camera, &viewport));
        input.button(PointerButton::Left, true);
        assert!(input.cursor_moved(Vec2::new(30.0, 20.0), &mut orbit, &camera, &viewport));
        assert!(orbit.yaw < 0.0, "dragging right turns the eye left");
        assert!(orbit.pitch > 0.0, "dragging down raises the eye");
        assert_eq!(orbit.target, Vec3::ZERO);
    }

    #[test]
    fn right_or_shift_drag_pans() {
        for shift in [false, true] {
            let (mut orbit, camera, viewport) = setup();
            let mut input = OrbitInput::new();
            input.set_shift(shift);
            let button = if shift {
                PointerButton::Left
            } else {
                PointerButton::Right
            };
            input.button(button, true);
            input.cursor_moved(Vec2::new(100.0, 100.0), &mut orbit, &camera, &viewport);
            assert!(input.cursor_moved(Vec2::new(150.0, 100.0), &mut orbit, &camera, &viewport));
            assert!(orbit.target.x < 0.0, "content follows the pointer");
            assert_eq!((orbit.yaw, orbit.pitch), (0.0, 0.0));
        }
    }

    #[test]
    fn scrolling_zooms_both_projections() {
        let (mut orbit, mut camera, _) = setup();
        let mut input = OrbitInput::new();
        assert!(input.scroll_lines(2.0, &mut orbit, &mut camera));
        assert!(orbit.distance < 5.0);
        assert!(!input.scroll_lines(0.0, &mut orbit, &mut camera));

        let mut ortho = Camera::orthographic(4.0, 0.1, 100.0);
        assert!(input.scroll_pixels(-50.0, &mut orbit, &mut ortho));
        match ortho.projection {
            engine_core::Projection::Orthographic { height, .. } => assert!(height > 4.0),
            engine_core::Projection::Perspective { .. } => unreachable!(),
        }
    }
}
