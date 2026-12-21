import Foundation
import simd
import WGPU3DEngineFFI

/// Engine settings.
public struct EngineConfiguration: Equatable, Sendable {
    /// MSAA sample count: 1, 2, 4 or 8. Clamped to what the device supports.
    public var sampleCount: Int
    /// Use a depth buffer.
    public var depthBuffer: Bool
    /// Free mesh and texture bytes after their first upload. Saves memory; such resources
    /// cannot be restored automatically after a device loss.
    public var releaseCPUCopies: Bool
    /// The optional passes of the renderer at the first frame (none by default). Change them
    /// later with ``Engine/setRenderFeatures(_:)``.
    public var renderFeatures: RenderFeatures
    /// Target for queued upload bytes per frame, off by default. `nil` and nonpositive values
    /// turn it off. Positive values round up to a multiple of 16 MiB, capped at 4,080 MiB.
    /// The renderer includes the command that reaches the target, so actual writes can exceed
    /// it. A large load can appear over several frames.
    public var uploadBudget: Int?

    public init(sampleCount: Int = 4, depthBuffer: Bool = true, releaseCPUCopies: Bool = false,
                renderFeatures: RenderFeatures = [], uploadBudget: Int? = nil) {
        self.sampleCount = sampleCount
        self.depthBuffer = depthBuffer
        self.releaseCPUCopies = releaseCPUCopies
        self.renderFeatures = renderFeatures
        self.uploadBudget = uploadBudget
    }

    var cValue: W3DEngineConfig {
        var config = W3DEngineConfig()
        config.sample_count = UInt32(clamping: max(sampleCount, 0))
        config.no_depth = !depthBuffer
        config.release_cpu_copies = releaseCPUCopies
        if let uploadBudget, uploadBudget > 0 {
            let unit = 16 * 1_024 * 1_024
            config.upload_budget_16mib = UInt8(clamping: (uploadBudget - 1) / unit + 1)
        }
        return config
    }
}

/// A procedural mesh in the standard vertex layout. Parameters left at their defaults take the
/// library's defaults.
public enum Primitive: Equatable, Sendable {
    /// A unit triangle with red, green and blue corners.
    case triangle
    /// A quad in the XY plane facing +Z.
    case quad(width: Float = 1, height: Float = 1)
    /// A plane in the XZ plane facing +Y.
    case plane(width: Float = 1, depth: Float = 1, subdivisions: Int = 1)
    /// A box centred on the origin.
    case box(width: Float = 1, height: Float = 1, depth: Float = 1)
    /// A UV sphere centred on the origin.
    case sphere(radius: Float = 0.5, segments: Int = 32, rings: Int = 16)
    /// A capped cylinder along Y, centred on the origin.
    case cylinder(radius: Float = 0.5, height: Float = 1, segments: Int = 32)
    /// A torus around Y.
    case torus(majorRadius: Float = 0.5, minorRadius: Float = 0.2, majorSegments: Int = 32,
               minorSegments: Int = 16)

    var cKind: W3DPrimitive {
        switch self {
        case .triangle: return W3D_PRIMITIVE_TRIANGLE
        case .quad: return W3D_PRIMITIVE_QUAD
        case .plane: return W3D_PRIMITIVE_PLANE
        case .box: return W3D_PRIMITIVE_CUBOID
        case .sphere: return W3D_PRIMITIVE_SPHERE
        case .cylinder: return W3D_PRIMITIVE_CYLINDER
        case .torus: return W3D_PRIMITIVE_TORUS
        }
    }

    var parameters: [Float] {
        switch self {
        case .triangle:
            return []
        case let .quad(width, height):
            return [width, height]
        case let .plane(width, depth, subdivisions):
            return [width, depth, Float(subdivisions)]
        case let .box(width, height, depth):
            return [width, height, depth]
        case let .sphere(radius, segments, rings):
            return [radius, Float(segments), Float(rings)]
        case let .cylinder(radius, height, segments):
            return [radius, height, Float(segments)]
        case let .torus(major, minor, majorSegments, minorSegments):
            return [major, minor, Float(majorSegments), Float(minorSegments)]
        }
    }
}

/// A vertex of the standard layout: locations 0 position, 1 normal, 2 uv, 3 colour.
public struct StandardVertex: Equatable, Sendable {
    public var position: SIMD3<Float>
    public var normal: SIMD3<Float>
    public var uv: SIMD2<Float>
    /// Linear RGBA.
    public var color: SIMD4<Float>

    public init(position: SIMD3<Float>, normal: SIMD3<Float> = [0, 1, 0],
                uv: SIMD2<Float> = .zero, color: SIMD4<Float> = .one) {
        self.position = position
        self.normal = normal
        self.uv = uv
        self.color = color
    }

    var cValue: W3DStandardVertex {
        W3DStandardVertex(
            position: (position.x, position.y, position.z),
            normal: (normal.x, normal.y, normal.z),
            uv: (uv.x, uv.y),
            color: (color.x, color.y, color.z, color.w))
    }
}

/// What a vertex attribute means. The engine only interprets the built-in semantics.
public enum VertexSemantic: Equatable, Hashable, Sendable {
    case position
    case normal
    case tangent
    /// Texture coordinate set `index`.
    case texcoord(Int = 0)
    /// Vertex colour set `index`.
    case color(Int = 0)
    /// Application-defined, with the application's own id. The engine attaches no meaning to it.
    case custom(id: Int)

    var cValue: (semantic: UInt32, index: UInt32) {
        switch self {
        case .position: return (W3D_VERTEX_SEMANTIC_POSITION.rawValue, 0)
        case .normal: return (W3D_VERTEX_SEMANTIC_NORMAL.rawValue, 0)
        case .tangent: return (W3D_VERTEX_SEMANTIC_TANGENT.rawValue, 0)
        case let .texcoord(index):
            return (W3D_VERTEX_SEMANTIC_TEXCOORD.rawValue, UInt32(clamping: index))
        case let .color(index):
            return (W3D_VERTEX_SEMANTIC_COLOR.rawValue, UInt32(clamping: index))
        case let .custom(id):
            return (W3D_VERTEX_SEMANTIC_CUSTOM.rawValue, UInt32(clamping: id))
        }
    }
}

/// The format of one vertex attribute (`W3DVertexFormat`).
public enum VertexFormat: UInt32, Sendable, CaseIterable {
    case float32 = 0, float32x2, float32x3, float32x4
    case uint8x4, unorm8x4, snorm8x4
    case uint16x2, uint16x4, unorm16x2, unorm16x4, sint16x2, sint16x4
    case uint32, uint32x2, uint32x3, uint32x4
    case sint32, sint32x2, sint32x3, sint32x4
    case float16x2, float16x4

    /// Size of one attribute in bytes.
    public var byteSize: Int {
        switch self {
        case .float32, .uint32, .sint32, .uint8x4, .unorm8x4, .snorm8x4, .uint16x2, .unorm16x2,
             .sint16x2, .float16x2:
            return 4
        case .float32x2, .uint32x2, .sint32x2, .uint16x4, .unorm16x4, .sint16x4, .float16x4:
            return 8
        case .float32x3, .uint32x3, .sint32x3:
            return 12
        case .float32x4, .uint32x4, .sint32x4:
            return 16
        }
    }
}

/// One attribute of an interleaved vertex layout.
public struct VertexAttribute: Equatable, Hashable, Sendable {
    public var semantic: VertexSemantic
    public var format: VertexFormat
    /// Byte offset inside one vertex.
    public var offset: Int
    /// `@location` in the vertex shader: 0...10 (11...15 are reserved for instance data).
    public var shaderLocation: Int

    public init(_ semantic: VertexSemantic, format: VertexFormat, offset: Int,
                shaderLocation: Int) {
        self.semantic = semantic
        self.format = format
        self.offset = offset
        self.shaderLocation = shaderLocation
    }

    var cValue: W3DVertexAttribute {
        let (semantic, index) = self.semantic.cValue
        return W3DVertexAttribute(
            semantic: semantic, semantic_index: index, format: format.rawValue,
            offset: UInt32(clamping: offset), shader_location: UInt32(clamping: shaderLocation))
    }
}

/// Index data of a mesh.
public enum IndexData: Equatable, Sendable {
    case uint16([UInt16])
    case uint32([UInt32])

    var count: Int {
        switch self {
        case let .uint16(values): return values.count
        case let .uint32(values): return values.count
        }
    }
}

/// How vertices form primitives.
public enum Topology: UInt32, Sendable, CaseIterable {
    case pointList = 0, lineList, lineStrip, triangleList, triangleStrip
}

/// Whether a mesh's vertices will be updated.
public enum MeshUsage: UInt32, Sendable, CaseIterable {
    /// Uploaded once.
    case `static` = 0
    /// Updated with ``Engine/updateVertices(of:startingAt:bytes:)``.
    case dynamic = 1

    var cValue: W3DMeshUsage { W3DMeshUsage(rawValue: rawValue) }
}

/// Texture filtering.
public enum TextureFilter: UInt32, Sendable, CaseIterable {
    case linear = 0, nearest
}

/// What a texture coordinate outside 0...1 samples.
public enum AddressMode: UInt32, Sendable, CaseIterable {
    case `repeat` = 0, clampToEdge, mirrorRepeat
}

/// How a texture is sampled and stored.
public struct TextureOptions: Equatable, Sendable {
    /// The bytes are sRGB-encoded colour (true for ordinary images; false for data such as
    /// normal maps).
    public var srgb: Bool
    /// Generate a full mip chain.
    public var mipmaps: Bool
    public var filter: TextureFilter
    public var addressMode: AddressMode

    public init(srgb: Bool = true, mipmaps: Bool = true, filter: TextureFilter = .linear,
                addressMode: AddressMode = .repeat) {
        self.srgb = srgb
        self.mipmaps = mipmaps
        self.filter = filter
        self.addressMode = addressMode
    }
}

/// How a material blends with what is behind it.
public enum BlendMode: UInt32, Sendable, CaseIterable {
    case opaque = 0, alpha, premultiplied, additive
    /// Experimental: no fixed-function blending; the shader computes the final colour, typically
    /// from the target's current colour read by an MSL fragment stage
    /// (``Engine/makeShader(wgsl:mslFragment:name:)``). Drawn after opaque draws, back to front.
    case programmable
}

/// Which faces are culled.
public enum CullMode: UInt32, Sendable, CaseIterable {
    case back = 0, none, front
}

/// A material: what to create with ``Engine/makeMaterial(_:)``.
public struct MaterialDescriptor: Equatable, Sendable {
    /// Which shader draws the material.
    public enum Kind: Equatable, Sendable {
        /// The built-in unlit shader.
        case unlit
        /// The built-in lit shader.
        case lit
        /// A shader created with ``Engine/makeShader(wgsl:name:)``. `parameters` is its uniform
        /// block (`@group(1) @binding(0)`): at most 256 bytes, a multiple of 16.
        case custom(shader: Shader, parameters: Data)
    }

    public var kind: Kind
    /// Built-in materials: linear RGBA base colour. Alpha below 1 needs a blend mode.
    public var baseColor: SIMD4<Float>
    /// Up to four textures. Built-in materials use the first as the base colour texture.
    public var textures: [Texture]
    /// Up to four application storage buffers, bound in bind group 2, bindings 0...3.
    public var buffers: [StorageBuffer]
    public var blend: BlendMode
    public var cull: CullMode
    public var depthTest: Bool
    public var depthWrite: Bool

    public init(kind: Kind, baseColor: SIMD4<Float> = .one, textures: [Texture] = [],
                buffers: [StorageBuffer] = [], blend: BlendMode = .opaque, cull: CullMode = .back,
                depthTest: Bool = true, depthWrite: Bool = true) {
        self.kind = kind
        self.baseColor = baseColor
        self.textures = textures
        self.buffers = buffers
        self.blend = blend
        self.cull = cull
        self.depthTest = depthTest
        self.depthWrite = depthWrite
    }

    /// The built-in unlit shader with a colour and an optional texture.
    public static func unlit(color: SIMD4<Float> = .one, texture: Texture? = nil)
        -> MaterialDescriptor {
        MaterialDescriptor(kind: .unlit, baseColor: color, textures: texture.map { [$0] } ?? [])
    }

    /// The built-in lit shader with a colour and an optional texture.
    public static func lit(color: SIMD4<Float> = .one, texture: Texture? = nil)
        -> MaterialDescriptor {
        MaterialDescriptor(kind: .lit, baseColor: color, textures: texture.map { [$0] } ?? [])
    }

    /// A custom shader with its uniform block given as raw bytes, every byte initialized
    /// (``PackedBytes/data`` is).
    public static func custom(shader: Shader, parameters: Data = Data(),
                              textures: [Texture] = [], buffers: [StorageBuffer] = [])
        -> MaterialDescriptor {
        MaterialDescriptor(kind: .custom(shader: shader, parameters: parameters),
                           textures: textures, buffers: buffers)
    }

    /// A custom shader with its uniform block given as a trivial value (for example a struct
    /// of `SIMD4<Float>` fields that mirrors the WGSL struct): its `MemoryLayout.size` bytes.
    ///
    /// Expert API: `Parameters` must have no internal padding (no gaps between fields, no
    /// `SIMD3` field). Otherwise build the block with ``PackedBytes`` and pass its
    /// ``PackedBytes/data`` as `parameters`.
    public static func custom<Parameters>(shader: Shader, parameters: Parameters,
                                          textures: [Texture] = [],
                                          buffers: [StorageBuffer] = [])
        -> MaterialDescriptor {
        custom(shader: shader, parameters: bytesOf(parameters), textures: textures,
               buffers: buffers)
    }
}

/// One instance of an instanced node.
public struct Instance: Equatable, Sendable {
    /// Relative to the node's transform.
    public var transform: simd_float4x4
    /// Linear RGBA multiplier.
    public var tint: SIMD4<Float>

    public init(transform: simd_float4x4 = matrix_identity_float4x4, tint: SIMD4<Float> = .one) {
        self.transform = transform
        self.tint = tint
    }

    var cValue: W3DInstance {
        var instance = W3DInstance()
        withUnsafeMutableBytes(of: &instance.transform) { target in
            withUnsafeBytes(of: transform) { target.copyMemory(from: $0) }
        }
        instance.tint = (tint.x, tint.y, tint.z, tint.w)
        return instance
    }
}

/// A ray in world space.
public struct Ray: Equatable, Sendable {
    public var origin: SIMD3<Float>
    /// Unit length.
    public var direction: SIMD3<Float>

    public init(origin: SIMD3<Float>, direction: SIMD3<Float>) {
        self.origin = origin
        self.direction = direction
    }

    /// The point at distance `t` along the ray.
    public func point(at t: Float) -> SIMD3<Float> { origin + direction * t }
}

/// The bytes of a trivial value.
func bytesOf<T>(_ value: T) -> Data {
    precondition(_isPOD(T.self), "\(T.self) must be a trivial type")
    return withUnsafeBytes(of: value) { Data($0) }
}

/// Calls `body` with a pointer to the 16 column-major floats of `matrix`.
func withFloats<R>(_ matrix: simd_float4x4, _ body: (UnsafePointer<Float>) throws -> R) rethrows
    -> R {
    try withUnsafeBytes(of: matrix) { try body($0.baseAddress!.assumingMemoryBound(to: Float.self)) }
}

/// Calls `body` with a pointer to the four floats of `vector`.
func withFloats<R>(_ vector: SIMD4<Float>, _ body: (UnsafePointer<Float>) throws -> R) rethrows
    -> R {
    try withUnsafeBytes(of: vector) { try body($0.baseAddress!.assumingMemoryBound(to: Float.self)) }
}

/// Calls `body` with a pointer to the three floats of `vector` (followed by padding).
func withFloats<R>(_ vector: SIMD3<Float>, _ body: (UnsafePointer<Float>) throws -> R) rethrows
    -> R {
    try withUnsafeBytes(of: vector) { try body($0.baseAddress!.assumingMemoryBound(to: Float.self)) }
}

/// A built-in metallic-roughness material with independently named texture slots.
public struct PBRMaterialDescriptor: Equatable, Sendable {
    public var baseColor: SIMD4<Float>
    public var emissive: SIMD3<Float> = .zero
    public var metallic: Float = 0
    public var roughness: Float = 0.5
    public var normalScale: Float = 1
    public var occlusionStrength: Float = 1
    /// Optional opaque alpha cutoff in (0, 1].
    public var alphaCutoff: Float?
    public var baseColorTexture: Texture?
    public var metallicRoughnessTexture: Texture?
    public var normalTexture: Texture?
    public var occlusionTexture: Texture?
    public var blend: BlendMode = .opaque
    public var cull: CullMode = .back
    public var depthTest = true
    public var depthWrite = true

    public init(baseColor: SIMD4<Float> = SIMD4(repeating: 1),
                metallic: Float = 0, roughness: Float = 0.5) {
        self.baseColor = baseColor
        self.metallic = metallic
        self.roughness = roughness
    }
}

/// A Standard opaque cutout. Colour and shadow passes use the same alpha cutoff.
public struct AlphaMaskMaterialDescriptor: Equatable, Sendable {
    public var baseColor: SIMD4<Float>
    public var alphaCutoff: Float
    public var texture: Texture?
    public var cull: CullMode = .back
    public var depthTest = true
    public var depthWrite = true

    public init(baseColor: SIMD4<Float> = SIMD4(repeating: 1),
                alphaCutoff: Float = 0.5, texture: Texture? = nil) {
        self.baseColor = baseColor
        self.alphaCutoff = alphaCutoff
        self.texture = texture
    }
}
