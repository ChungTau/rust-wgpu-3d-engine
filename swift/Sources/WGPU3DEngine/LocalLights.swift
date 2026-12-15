import Foundation
import WGPU3DEngineFFI

/// A local light of an engine's scene: a point light or a spot light (`W3DLightDesc`). Add it
/// with ``Engine/makeLight(_:)``, change it with ``Engine/setLight(_:of:)``.
///
/// The light falls off with the inverse square of the distance and fades smoothly to zero at
/// ``range``, beyond which it lights nothing. Each frame shades with the 16 nearest lights whose
/// range reaches the view, or up to 256 with ``RenderFeatures/tiledLighting``
/// (``RenderStats/localLights`` counts them). Local lights cast no shadows through this package.
public struct LocalLight: Equatable, Sendable {
    /// The shape of the light.
    public enum Kind: Equatable, Sendable {
        /// Shines in every direction.
        case point
        /// Shines in a cone around `direction` (into the scene; non-zero, normalised by the
        /// engine): at full strength within `innerAngle` of it, dark beyond `outerAngle`, fading
        /// between. Half-angles in radians, `0 <= innerAngle <= outerAngle <= .pi / 2`.
        case spot(direction: SIMD3<Float>, innerAngle: Float, outerAngle: Float)
    }

    /// Point or spot.
    public var kind: Kind
    /// World-space position.
    public var position: SIMD3<Float>
    /// Linear RGB, not negative.
    public var color: SIMD3<Float>
    /// Strength at distance 1, in the units of the directional light's intensity. Not negative.
    public var intensity: Float
    /// Distance, in world units, at which the light has faded to zero. Positive.
    public var range: Float

    public init(kind: Kind, position: SIMD3<Float>, color: SIMD3<Float> = .one,
                intensity: Float = 1, range: Float) {
        self.kind = kind
        self.position = position
        self.color = color
        self.intensity = intensity
        self.range = range
    }

    /// A point light.
    public static func point(at position: SIMD3<Float>, color: SIMD3<Float> = .one,
                             intensity: Float = 1, range: Float) -> LocalLight {
        LocalLight(kind: .point, position: position, color: color, intensity: intensity,
                   range: range)
    }

    /// A spot light at `position` pointing in `direction`.
    public static func spot(at position: SIMD3<Float>, direction: SIMD3<Float>,
                            innerAngle: Float, outerAngle: Float, color: SIMD3<Float> = .one,
                            intensity: Float = 1, range: Float) -> LocalLight {
        LocalLight(kind: .spot(direction: direction, innerAngle: innerAngle,
                               outerAngle: outerAngle),
                   position: position, color: color, intensity: intensity, range: range)
    }

    var cValue: W3DLightDesc {
        var desc = W3DLightDesc()
        desc.position = (position.x, position.y, position.z)
        desc.color = (color.x, color.y, color.z)
        desc.intensity = intensity
        desc.range = range
        switch kind {
        case .point:
            desc.kind = W3D_LIGHT_KIND_POINT.rawValue
        case let .spot(direction, innerAngle, outerAngle):
            desc.kind = W3D_LIGHT_KIND_SPOT.rawValue
            desc.direction = (direction.x, direction.y, direction.z)
            desc.inner_angle = innerAngle
            desc.outer_angle = outerAngle
        }
        return desc
    }
}

extension Engine {
    /// Adds a local light to the scene. Throws ``EngineError/Code-swift.enum/invalidArgument``
    /// for a non-finite position, a negative or non-finite colour or intensity, a range that is
    /// not positive and finite, or a spot light with a zero direction or angles out of range.
    public func makeLight(_ light: LocalLight) throws -> Light {
        var desc = light.cValue
        var handle: W3DLight = 0
        try mutate { w3d_light_create(rawHandle, &desc, &handle) }
        return Light(rawValue: handle)
    }

    /// Replaces a local light (it may change kind), with the checks of ``makeLight(_:)``.
    public func setLight(_ light: LocalLight, of handle: Light) throws {
        var desc = light.cValue
        try mutate { w3d_light_update(rawHandle, handle.rawValue, &desc) }
    }

    /// Removes a local light.
    public func destroy(_ light: Light) throws {
        try mutate { w3d_light_destroy(rawHandle, light.rawValue) }
    }
}
