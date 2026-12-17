// Scene resource handles: small values that name a resource of one engine.
//
// A handle is only meaningful to the engine that created it. Using it with another engine, or
// after it was destroyed, throws `EngineError` with code `.invalidHandle`; it is never undefined
// behaviour. Destroying an engine destroys every resource it owns.

/// A mesh: vertices (with any layout), optional indices and a topology.
public struct Mesh: Hashable, Sendable, CustomStringConvertible {
    /// The C handle (`W3DMesh`).
    public let rawValue: UInt64
    /// Wraps a C handle, for interoperation with code that calls the C ABI directly.
    public init(rawValue: UInt64) { self.rawValue = rawValue }
    public var description: String { "mesh#\(rawValue)" }
}

/// A texture (RGBA8).
public struct Texture: Hashable, Sendable, CustomStringConvertible {
    /// The C handle (`W3DTexture`).
    public let rawValue: UInt64
    /// Wraps a C handle, for interoperation with code that calls the C ABI directly.
    public init(rawValue: UInt64) { self.rawValue = rawValue }
    public var description: String { "texture#\(rawValue)" }
}

/// A WGSL material shader, validated when it was created.
public struct Shader: Hashable, Sendable, CustomStringConvertible {
    /// The C handle (`W3DShader`).
    public let rawValue: UInt64
    /// Wraps a C handle, for interoperation with code that calls the C ABI directly.
    public init(rawValue: UInt64) { self.rawValue = rawValue }
    public var description: String { "shader#\(rawValue)" }

    /// The built-in unlit shader (colour x texture x vertex colour x tint). Every engine has it;
    /// it cannot be destroyed.
    public static let unlit = Shader(rawValue: 0xFFFF_FFFF_0000_0001)
    /// The built-in lit shader: Lambert with one directional light (optional cascaded shadows),
    /// ambient and environment diffuse light, and local point and spot lights (up to 16, or 256
    /// with tiled lighting), with optional shadows. Every engine has it; it cannot be destroyed.
    public static let standard = Shader(rawValue: 0xFFFF_FFFF_0000_0002)
}

/// An application storage buffer. The engine never interprets its contents; a custom shader
/// reads it as `var<storage, read>` in bind group 2.
public struct StorageBuffer: Hashable, Sendable, CustomStringConvertible {
    /// The C handle (`W3DBuffer`).
    public let rawValue: UInt64
    /// Wraps a C handle, for interoperation with code that calls the C ABI directly.
    public init(rawValue: UInt64) { self.rawValue = rawValue }
    public var description: String { "buffer#\(rawValue)" }
}

/// A material: a shader with its parameters, textures, buffers and fixed-function state.
public struct Material: Hashable, Sendable, CustomStringConvertible {
    /// The C handle (`W3DMaterial`).
    public let rawValue: UInt64
    /// Wraps a C handle, for interoperation with code that calls the C ABI directly.
    public init(rawValue: UInt64) { self.rawValue = rawValue }
    public var description: String { "material#\(rawValue)" }
}

/// A node: draws a mesh with a material, with a transform, a tint, visibility and optional
/// instances.
public struct Node: Hashable, Sendable, CustomStringConvertible {
    /// The C handle (`W3DNode`).
    public let rawValue: UInt64
    /// Wraps a C handle, for interoperation with code that calls the C ABI directly.
    public init(rawValue: UInt64) { self.rawValue = rawValue }
    public var description: String { "node#\(rawValue)" }
}

/// A local (point or spot) light of a scene. See ``LocalLight``.
public struct Light: Hashable, Sendable, CustomStringConvertible {
    /// The C handle (`W3DLight`).
    public let rawValue: UInt64
    /// Wraps a C handle, for interoperation with code that calls the C ABI directly.
    public init(rawValue: UInt64) { self.rawValue = rawValue }
    public var description: String { "light#\(rawValue)" }
}
