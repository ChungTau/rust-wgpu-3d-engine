import simd
import WGPU3DEngineFFI

// Camera, orbit controller, lights and background. The world is right-handed with +Y up; the
// camera looks down -Z; angles are radians; colours are linear.

extension Engine {
    // MARK: Projection and placement

    /// Perspective projection with a vertical field of view in radians.
    public func setPerspective(fovY: Float, near: Float, far: Float) throws {
        try mutate { w3d_camera_set_perspective(rawHandle, fovY, near, far) }
    }

    /// Orthographic projection. `height` is the visible vertical extent in world units.
    public func setOrthographic(height: Float, near: Float, far: Float) throws {
        try mutate { w3d_camera_set_orthographic(rawHandle, height, near, far) }
    }

    /// Places the camera directly. Leaves the orbit controller unchanged.
    public func lookAt(eye: SIMD3<Float>, target: SIMD3<Float>,
                       up: SIMD3<Float> = [0, 1, 0]) throws {
        try mutate {
            withFloats(eye) { eye in
                withFloats(target) { target in
                    withFloats(up) { up in w3d_camera_look_at(rawHandle, eye, target, up) }
                }
            }
        }
    }

    // MARK: Orbit controller

    /// Sets the orbit controller and applies it to the camera. With `yaw` and `pitch` 0 the eye
    /// is on the +Z side of the target; positive yaw moves it towards +X, positive pitch above
    /// the target.
    public func setOrbit(target: SIMD3<Float>, distance: Float, yaw: Float, pitch: Float) throws {
        try mutate {
            withFloats(target) { w3d_orbit_set(rawHandle, $0, distance, yaw, pitch) }
        }
    }

    /// Limits for the orbit controller's distance and pitch (radians).
    public func setOrbitLimits(minDistance: Float, maxDistance: Float, minPitch: Float,
                               maxPitch: Float) throws {
        try mutate {
            w3d_orbit_set_limits(rawHandle, minDistance, maxDistance, minPitch, maxPitch)
        }
    }

    /// Rotates around the target by the given angles (radians) and applies the result.
    public func orbitRotate(yaw deltaYaw: Float, pitch deltaPitch: Float) throws {
        try mutate { w3d_orbit_rotate(rawHandle, deltaYaw, deltaPitch) }
    }

    /// Moves the target so that it follows a drag of the given number of pixels on screen. Needs
    /// the view's size: throws ``EngineError/Code-swift.enum/refused`` before the first tick with
    /// a sized view.
    public func orbitPan(dxPixels: Float, dyPixels: Float) throws {
        try mutate { w3d_orbit_pan(rawHandle, dxPixels, dyPixels) }
    }

    /// Zooms by a factor: above 1 moves closer.
    public func orbitZoom(by factor: Float) throws {
        try mutate { w3d_orbit_zoom(rawHandle, factor) }
    }

    /// Frames a sphere so that it fills the view (with the aspect ratio of the last tick's size).
    public func frameSphere(center: SIMD3<Float>, radius: Float) throws {
        try mutate { withFloats(center) { w3d_orbit_frame_sphere(rawHandle, $0, radius) } }
    }

    /// The world-space ray through a pixel of the view (origin top-left, in pixels, as of the
    /// last tick's size). Use it for picking. Throws ``EngineError/Code-swift.enum/refused``
    /// before the first tick with a sized view.
    public func screenRay(atPixel pixel: SIMD2<Float>) throws -> Ray {
        var origin: (Float, Float, Float) = (0, 0, 0)
        var direction: (Float, Float, Float) = (0, 0, 0)
        try withUnsafeMutableBytes(of: &origin) { originBytes in
            try withUnsafeMutableBytes(of: &direction) { directionBytes in
                try check(w3d_camera_screen_ray(
                    rawHandle, pixel.x, pixel.y,
                    originBytes.baseAddress!.assumingMemoryBound(to: Float.self),
                    directionBytes.baseAddress!.assumingMemoryBound(to: Float.self)))
            }
        }
        return Ray(origin: [origin.0, origin.1, origin.2],
                   direction: [direction.0, direction.1, direction.2])
    }

    // MARK: Lights and background

    /// The directional light. `direction` is the direction the light travels; `color` is linear
    /// RGB.
    public func setDirectionalLight(direction: SIMD3<Float>, color: SIMD3<Float> = .one,
                                    intensity: Float = 1) throws {
        try mutate {
            withFloats(direction) { direction in
                withFloats(color) { color in
                    w3d_light_set_directional(rawHandle, direction, color, intensity)
                }
            }
        }
    }

    /// The ambient light (linear RGB).
    public func setAmbientLight(color: SIMD3<Float>, intensity: Float = 1) throws {
        try mutate { withFloats(color) { w3d_light_set_ambient(rawHandle, $0, intensity) } }
    }

    /// The clear colour (linear RGBA).
    public func setClearColor(_ color: SIMD4<Float>) throws {
        try mutate { withFloats(color) { w3d_scene_set_clear_color(rawHandle, $0) } }
    }
}
