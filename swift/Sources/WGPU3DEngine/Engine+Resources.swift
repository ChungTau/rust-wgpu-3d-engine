import CoreGraphics
import Foundation
import simd
import WGPU3DEngineFFI

// Scene resources. The library copies every buffer it is given exactly once, before the call
// returns; nothing passed in needs to outlive the call.
//
// Raw inputs (vertex bytes, storage buffer bytes, material parameters, immediate data) must be
// initialized in every byte, padding included: the library reads all of them. Build them with
// `PackedBytes`, which starts zero-filled and writes fields at explicit offsets. The overloads
// generic over a trivial Swift type are an expert API: they zero each element's tail padding,
// but the type must have no internal padding (gaps between fields, or a `SIMD3`, whose fourth
// lane is padding) and its layout must match the shader's. Lengths and lifetimes are checked
// separately; they say nothing about initialization.

extension Engine {
    // MARK: Meshes

    /// Creates a procedural mesh in the standard vertex layout.
    public func makeMesh(_ primitive: Primitive) throws -> Mesh {
        let parameters = primitive.parameters
        let count = try uint32(parameters.count, "primitive parameters")
        var handle: W3DMesh = 0
        try mutate {
            parameters.withUnsafeBufferPointer {
                w3d_mesh_create_primitive(rawHandle, primitive.cKind, $0.baseAddress, count,
                                          &handle)
            }
        }
        return Mesh(rawValue: handle)
    }

    /// Creates a triangle-list mesh in the standard layout (locations 0 position, 1 normal,
    /// 2 uv, 3 colour), with optional 32-bit indices.
    public func makeMesh(vertices: [StandardVertex], indices: [UInt32]? = nil,
                         usage: MeshUsage = .static) throws -> Mesh {
        let converted = vertices.map(\.cValue)
        var handle: W3DMesh = 0
        try mutate {
            converted.withUnsafeBufferPointer { vertexPointer in
                withOptionalBuffer(indices) { indexPointer, indexCount in
                    w3d_mesh_create_standard(
                        rawHandle, vertexPointer.baseAddress, UInt32(clamping: vertexPointer.count),
                        indexPointer, UInt32(clamping: indexCount), usage.cValue, &handle)
                }
            }
        }
        return Mesh(rawValue: handle)
    }

    /// Creates a static triangle-list mesh for the built-in Unlit shader and returns its
    /// packed vertex stride in bytes (12, 20, 28 or 36).
    ///
    /// Pass fully initialized, native-endian float data with 48 bytes per vertex: position at
    /// byte 0, normal at 12, UV at 24 and RGBA color at 32. All components must be finite.
    /// The engine drops normals and omits UVs or colors when every vertex has the corresponding
    /// default (positive zero UVs or RGBA of 1). Pass `nil` for non-indexed triangles or a
    /// nonempty array of 32-bit indices. The input bytes can be released after the call.
    ///
    /// Nodes based on this mesh require built-in Unlit materials. This mesh can only be used as
    /// a level of detail on a node based on a mesh created by this method. For vertex updates
    /// or shaders that need normals, use the original vertex data with a regular mesh.
    public func makeStaticUnlitMesh(
        standardVertexData: Data, indices: [UInt32]? = nil
    ) throws -> (mesh: Mesh, vertexStride: Int) {
        guard indices?.isEmpty != true else {
            throw EngineError(.invalidArgument, "static Unlit mesh indices must be nonempty when supplied")
        }
        let indexCount = try uint32(indices?.count ?? 0, "indices")
        var handle: W3DMesh = 0
        var stride: UInt32 = 0
        try mutate {
            standardVertexData.withUnsafeBytes { vertices in
                withOptionalBuffer(indices) { indexPointer, _ in
                    w3d_mesh_create_static_unlit(
                        rawHandle, vertices.baseAddress, vertices.count, indexPointer, indexCount,
                        &handle, &stride)
                }
            }
        }
        return (mesh: Mesh(rawValue: handle), vertexStride: Int(stride))
    }

    /// Creates a mesh from interleaved vertices with an arbitrary layout.
    ///
    /// - Parameters:
    ///   - vertices: The vertex bytes: a whole number of vertices of `stride` bytes, every byte
    ///     initialized (padding included).
    ///   - stride: Bytes per vertex: a multiple of 4.
    ///   - attributes: The layout. A `.float32x3` position at location 0 is required; locations
    ///     0...10 are available, 11...15 belong to instance data.
    ///   - indices: Optional 16- or 32-bit indices.
    ///   - topology: How vertices form primitives.
    ///   - usage: `.dynamic` if the vertices will be updated.
    public func makeMesh(vertices: UnsafeRawBufferPointer, stride: Int,
                         attributes: [VertexAttribute], indices: IndexData? = nil,
                         topology: Topology = .triangleList,
                         usage: MeshUsage = .static) throws -> Mesh {
        guard stride > 0 else {
            throw EngineError(.invalidArgument, "the vertex stride must be positive")
        }
        let layout = attributes.map(\.cValue)
        var handle: W3DMesh = 0
        try mutate {
            layout.withUnsafeBufferPointer { layoutPointer in
                withIndices(indices) { indexPointer, indexCount, indexFormat in
                    var desc = W3DMeshDesc(
                        vertices: vertices.baseAddress, vertex_bytes: vertices.count,
                        vertex_stride: UInt32(clamping: stride),
                        attribute_count: UInt32(clamping: layoutPointer.count),
                        attributes: layoutPointer.baseAddress, indices: indexPointer,
                        index_count: UInt32(clamping: indexCount),
                        index_format: indexFormat.rawValue, topology: topology.rawValue,
                        usage: usage.rawValue)
                    return w3d_mesh_create(rawHandle, &desc, &handle)
                }
            }
        }
        return Mesh(rawValue: handle)
    }

    /// Creates a mesh from interleaved vertex bytes with an arbitrary layout, as
    /// `makeMesh(vertices:stride:attributes:indices:topology:usage:)` does for a raw buffer.
    public func makeMesh(vertexData: Data, stride: Int, attributes: [VertexAttribute],
                         indices: IndexData? = nil, topology: Topology = .triangleList,
                         usage: MeshUsage = .static) throws -> Mesh {
        try vertexData.withUnsafeBytes {
            try makeMesh(vertices: $0, stride: stride, attributes: attributes, indices: indices,
                         topology: topology, usage: usage)
        }
    }

    /// Creates a mesh from interleaved vertices packed field by field, with an arbitrary layout.
    /// The stride is `vertices.stride`; `attributes` give the offsets the fields were written at.
    public func makeMesh(packed vertices: PackedBytes, attributes: [VertexAttribute],
                         indices: IndexData? = nil, topology: Topology = .triangleList,
                         usage: MeshUsage = .static) throws -> Mesh {
        try vertices.withUnsafeBytes {
            try makeMesh(vertices: $0, stride: vertices.stride, attributes: attributes,
                         indices: indices, topology: topology, usage: usage)
        }
    }

    /// Creates a mesh from an array of trivial vertex structs with an arbitrary layout. The
    /// stride is `MemoryLayout<Vertex>.stride`; describe the fields' offsets in `attributes`
    /// (for example with `MemoryLayout<Vertex>.offset(of:)`).
    ///
    /// Expert API: `Vertex` must have no internal padding (no gaps between fields, no `SIMD3`
    /// field) and must match the layout in `attributes`. Its tail padding is sent as zeros.
    /// ``makeMesh(packed:attributes:indices:topology:usage:)`` has none of these requirements.
    public func makeMesh<Vertex>(vertices: [Vertex], attributes: [VertexAttribute],
                                 indices: IndexData? = nil, topology: Topology = .triangleList,
                                 usage: MeshUsage = .static) throws -> Mesh {
        try withInitializedBytes(of: vertices) {
            try makeMesh(vertices: $0, stride: MemoryLayout<Vertex>.stride,
                         attributes: attributes, indices: indices, topology: topology,
                         usage: usage)
        }
    }

    /// Overwrites vertices of a `.dynamic` mesh, starting at vertex `firstVertex`. `bytes` must
    /// be a whole number of vertices, initialized in every byte, and stay inside the mesh. Throws
    /// ``EngineError/Code-swift.enum/invalidArgument`` if `firstVertex` is negative or does not
    /// fit in 32 bits.
    public func updateVertices(of mesh: Mesh, startingAt firstVertex: Int = 0,
                               bytes: UnsafeRawBufferPointer) throws {
        guard let first = UInt32(exactly: firstVertex) else {
            throw EngineError(.invalidArgument,
                              "the first vertex \(firstVertex) is not in 0...\(UInt32.max)")
        }
        try mutate {
            w3d_mesh_update_vertices(rawHandle, mesh.rawValue, first, bytes.baseAddress,
                                     bytes.count)
        }
    }

    /// Overwrites vertices of a `.dynamic` mesh from bytes.
    public func updateVertices(of mesh: Mesh, startingAt firstVertex: Int = 0,
                               data: Data) throws {
        try data.withUnsafeBytes {
            try updateVertices(of: mesh, startingAt: firstVertex, bytes: $0)
        }
    }

    /// Overwrites vertices of a `.dynamic` mesh from vertices packed field by field (with the
    /// mesh's stride).
    public func updateVertices(of mesh: Mesh, startingAt firstVertex: Int = 0,
                               packed vertices: PackedBytes) throws {
        try vertices.withUnsafeBytes {
            try updateVertices(of: mesh, startingAt: firstVertex, bytes: $0)
        }
    }

    /// Overwrites vertices of a `.dynamic` mesh from an array of trivial vertex structs.
    ///
    /// Expert API, with the requirements of
    /// ``makeMesh(vertices:attributes:indices:topology:usage:)``: no internal padding in
    /// `Vertex`; its tail padding is sent as zeros.
    public func updateVertices<Vertex>(of mesh: Mesh, startingAt firstVertex: Int = 0,
                                       with vertices: [Vertex]) throws {
        try withInitializedBytes(of: vertices) {
            try updateVertices(of: mesh, startingAt: firstVertex, bytes: $0)
        }
    }

    /// Overwrites the vertices of a `.dynamic` standard-layout mesh.
    public func updateVertices(of mesh: Mesh, startingAt firstVertex: Int = 0,
                               with vertices: [StandardVertex]) throws {
        try updateVertices(of: mesh, startingAt: firstVertex, with: vertices.map(\.cValue))
    }

    /// Destroys a mesh. Nodes that draw it draw nothing.
    public func destroy(_ mesh: Mesh) throws {
        try mutate { w3d_mesh_destroy(rawHandle, mesh.rawValue) }
    }

    // MARK: Textures

    /// Creates a texture from RGBA8 pixels: rows top to bottom, 4 bytes per pixel, no padding.
    /// Each side must be 1 to 16384 pixels.
    public func makeTexture(rgba8 pixels: UnsafeRawBufferPointer, width: Int, height: Int,
                            options: TextureOptions = TextureOptions()) throws -> Texture {
        let expected = try Engine.rgba8ByteCount(width: width, height: height)
        guard pixels.count == expected, let base = pixels.baseAddress else {
            throw EngineError(.invalidData,
                              "\(width)x\(height) RGBA8 pixels need 4 bytes each, got \(pixels.count) bytes")
        }
        var desc = W3DTextureDesc()
        desc.pixels = base.assumingMemoryBound(to: UInt8.self)
        desc.width = UInt32(width)
        desc.height = UInt32(height)
        desc.srgb = options.srgb
        desc.mipmaps = options.mipmaps
        desc.filter = options.filter.rawValue
        desc.address_mode = options.addressMode.rawValue
        var handle: W3DTexture = 0
        try mutate { w3d_texture_create(rawHandle, &desc, &handle) }
        return Texture(rawValue: handle)
    }

    /// Creates a texture from RGBA8 pixel bytes: rows top to bottom, no padding.
    public func makeTexture(rgba8 pixels: Data, width: Int, height: Int,
                            options: TextureOptions = TextureOptions()) throws -> Texture {
        try pixels.withUnsafeBytes {
            try makeTexture(rgba8: $0, width: width, height: height, options: options)
        }
    }

    /// Creates a texture from an image, converted to RGBA8 in the sRGB colour space (straight
    /// alpha, rows top to bottom). `options.srgb` should stay true for ordinary images.
    ///
    /// The image's size is checked before it is converted: an image the library would refuse
    /// (more than 16384 pixels per side) throws ``EngineError/Code-swift.enum/invalidData``
    /// without allocating the converted pixels.
    public func makeTexture(cgImage: CGImage,
                            options: TextureOptions = TextureOptions()) throws -> Texture {
        _ = try Engine.rgba8ByteCount(width: cgImage.width, height: cgImage.height)
        guard let pixels = rgba8Pixels(of: cgImage) else {
            throw EngineError(.invalidData, "the image could not be converted to RGBA8")
        }
        return try makeTexture(rgba8: pixels, width: cgImage.width, height: cgImage.height,
                               options: options)
    }

    /// The largest texture width or height the library accepts: the mirror of `MAX_TEXTURE_SIZE`
    /// in `engine-ios`, which `w3d_texture_create` checks. The C header has no constant for it.
    static let maxTextureSide = 16_384

    /// The byte count of `width` x `height` RGBA8 pixels, after checking that each side is
    /// 1...``maxTextureSide``. Overflow-checked, so a size that does not fit `Int` throws instead
    /// of trapping.
    static func rgba8ByteCount(width: Int, height: Int) throws -> Int {
        guard (1...maxTextureSide).contains(width), (1...maxTextureSide).contains(height) else {
            throw EngineError(.invalidData,
                              "a texture needs a width and height of 1 to \(maxTextureSide) pixels, got \(width)x\(height)")
        }
        let (texels, texelsOverflow) = width.multipliedReportingOverflow(by: height)
        let (bytes, bytesOverflow) = texels.multipliedReportingOverflow(by: 4)
        guard !texelsOverflow, !bytesOverflow else {
            throw EngineError(.invalidData, "\(width)x\(height) RGBA8 pixels do not fit in memory")
        }
        return bytes
    }

    /// Destroys a texture. Materials that use it sample white.
    public func destroy(_ texture: Texture) throws {
        try mutate { w3d_texture_destroy(rawHandle, texture.rawValue) }
    }

    // MARK: Storage buffers

    /// Creates an application storage buffer. `bytes.count` must be a non-zero multiple of 4, and
    /// every byte must be initialized (padding included).
    public func makeStorageBuffer(bytes: UnsafeRawBufferPointer) throws -> StorageBuffer {
        var handle: W3DBuffer = 0
        try mutate { w3d_buffer_create(rawHandle, bytes.baseAddress, bytes.count, &handle) }
        return StorageBuffer(rawValue: handle)
    }

    /// Creates an application storage buffer from bytes.
    public func makeStorageBuffer(data: Data) throws -> StorageBuffer {
        try data.withUnsafeBytes { try makeStorageBuffer(bytes: $0) }
    }

    /// Creates an application storage buffer from elements packed field by field (for example at
    /// the offsets of a WGSL struct).
    public func makeStorageBuffer(packed elements: PackedBytes) throws -> StorageBuffer {
        try elements.withUnsafeBytes { try makeStorageBuffer(bytes: $0) }
    }

    /// Creates an application storage buffer from an array of trivial values (for example
    /// `SIMD4<Float>` or a struct that mirrors a WGSL struct with its padding).
    ///
    /// Expert API: `Element` must have no internal padding (spell the WGSL padding out as fields;
    /// no `SIMD3` field) and its layout must match the shader's. Its tail padding is sent as
    /// zeros. ``makeStorageBuffer(packed:)`` has none of these requirements.
    public func makeStorageBuffer<Element>(_ elements: [Element]) throws -> StorageBuffer {
        try withInitializedBytes(of: elements) { try makeStorageBuffer(bytes: $0) }
    }

    /// Overwrites part of a storage buffer. `offset` and `bytes.count` must be multiples of 4, and
    /// every byte must be initialized.
    public func updateStorageBuffer(_ buffer: StorageBuffer, offset: Int = 0,
                                    bytes: UnsafeRawBufferPointer) throws {
        try mutate {
            w3d_buffer_update(rawHandle, buffer.rawValue, offset, bytes.baseAddress, bytes.count)
        }
    }

    /// Overwrites part of a storage buffer from bytes.
    public func updateStorageBuffer(_ buffer: StorageBuffer, offset: Int = 0,
                                    data: Data) throws {
        try data.withUnsafeBytes { try updateStorageBuffer(buffer, offset: offset, bytes: $0) }
    }

    /// Overwrites part of a storage buffer from elements packed field by field. `offset` is in
    /// bytes.
    public func updateStorageBuffer(_ buffer: StorageBuffer, offset: Int = 0,
                                    packed elements: PackedBytes) throws {
        try elements.withUnsafeBytes {
            try updateStorageBuffer(buffer, offset: offset, bytes: $0)
        }
    }

    /// Overwrites part of a storage buffer from an array of trivial values. `offset` is in bytes.
    ///
    /// Expert API, with the requirements of ``makeStorageBuffer(_:)``.
    public func updateStorageBuffer<Element>(_ buffer: StorageBuffer, offset: Int = 0,
                                             with elements: [Element]) throws {
        try withInitializedBytes(of: elements) {
            try updateStorageBuffer(buffer, offset: offset, bytes: $0)
        }
    }

    /// Destroys a storage buffer.
    public func destroy(_ buffer: StorageBuffer) throws {
        try mutate { w3d_buffer_destroy(rawHandle, buffer.rawValue) }
    }

    // MARK: Shaders

    /// Validates WGSL source and registers it as a material shader. Validation happens before
    /// the call returns: invalid source throws ``EngineError/Code-swift.enum/shaderError`` with
    /// the diagnostic.
    ///
    /// The engine does not prepend anything: start the source with ``ShaderSource/prelude`` to
    /// get the frame globals, the instance inputs and the helpers that the built-in shaders use.
    public func makeShader(wgsl: String, name: String? = nil) throws -> Shader {
        var source = wgsl
        var handle: W3DShader = 0
        try mutate {
            source.withUTF8 { utf8 in
                let text = UnsafeRawPointer(utf8.baseAddress)?.assumingMemoryBound(to: CChar.self)
                if let name {
                    return name.withCString {
                        w3d_shader_create(rawHandle, $0, text, utf8.count, &handle)
                    }
                }
                return w3d_shader_create(rawHandle, nil, text, utf8.count, &handle)
            }
        }
        return Shader(rawValue: handle)
    }

    /// Experimental: registers a shader whose vertex stage and interface come from WGSL,
    /// validated as by ``makeShader(wgsl:name:)``, and whose fragment stage is Metal Shading
    /// Language, passed to Metal unchecked. The point is programmable blending: the MSL fragment
    /// function may read the target's current colour as `float4 dst [[color(0)]]`; use the
    /// material with ``BlendMode/programmable``.
    ///
    /// The MSL must define `fragment ... fs_main(...)` whose `[[stage_in]]` members are named
    /// `[[user(locN)]]` after the WGSL vertex outputs at `@location(N)`. Fragment resources:
    /// `buffer(0)` frame globals, `buffer(1)` material parameters, `texture(i)` and `sampler(i)`
    /// material texture `i`, `buffer(2 + i)` storage buffer `i`; if the WGSL declares
    /// `var<immediate>`, its block is `buffer(0)` and the buffers above move up by one.
    ///
    /// **Safety.** Two different things can go wrong:
    /// - *MSL that does not compile is not a safety violation.* It is not thrown here: Metal
    ///   compiles the fragment later, the failure arrives as a render error
    ///   (``drainErrors()``), and the material's nodes are skipped.
    /// - *MSL that compiles runs unchecked on the GPU*, so the caller must guarantee that the
    ///   `fs_main` entry point and its `[[stage_in]]` members match the WGSL vertex outputs and
    ///   the engine's resource slots above, that every resource access stays inside the range
    ///   bound to that slot, and that the source is trusted: registering it is the same as
    ///   running native GPU code. Breaking these can produce garbage, GPU errors or out-of-bounds
    ///   GPU memory access.
    ///
    /// **Availability.** Throws ``EngineError/Code-swift.enum/unsupported`` wherever the
    /// library lacks ``LibraryCapabilities/mslFragment``: in the iOS simulator, off Apple
    /// platforms and in a build without the `experimental-metal` feature. It is refused before
    /// the WGSL is validated, with nothing registered; check ``EngineHost/capabilities`` first
    /// and fall back to a WGSL-only shader (``makeShader(wgsl:name:)``).
    public func makeShader(wgsl: String, mslFragment: String, name: String? = nil) throws -> Shader {
        var source = wgsl
        var msl = mslFragment
        var handle: W3DShader = 0
        try mutate {
            source.withUTF8 { wgslUTF8 in
                msl.withUTF8 { mslUTF8 in
                    let text = UnsafeRawPointer(wgslUTF8.baseAddress)?
                        .assumingMemoryBound(to: CChar.self)
                    let fragment = UnsafeRawPointer(mslUTF8.baseAddress)?
                        .assumingMemoryBound(to: CChar.self)
                    let engine = rawHandle
                    let create = { (label: UnsafePointer<CChar>?) in
                        w3d_shader_create_with_msl_fragment(
                            engine, label, text, wgslUTF8.count, fragment, mslUTF8.count,
                            &handle)
                    }
                    if let name {
                        return name.withCString { create($0) }
                    }
                    return create(nil)
                }
            }
        }
        return Shader(rawValue: handle)
    }

    /// Destroys a shader created with ``makeShader(wgsl:name:)``.
    public func destroy(_ shader: Shader) throws {
        try mutate { w3d_shader_destroy(rawHandle, shader.rawValue) }
    }

    // MARK: Materials

    /// Creates a material.
    public func makeMaterial(_ descriptor: MaterialDescriptor) throws -> Material {
        guard descriptor.textures.count <= 4 else {
            throw EngineError(.invalidArgument, "a material has at most 4 textures")
        }
        guard descriptor.buffers.count <= 4 else {
            throw EngineError(.invalidArgument, "a material has at most 4 storage buffers")
        }
        var desc = W3DMaterialDesc()
        desc.blend = descriptor.blend.rawValue
        desc.cull = descriptor.cull.rawValue
        desc.buffer_count = try uint32(descriptor.buffers.count, "storage buffers")
        let color = descriptor.baseColor
        desc.base_color = (color.x, color.y, color.z, color.w)
        let textures = descriptor.textures.map(\.rawValue) + [UInt64](repeating: 0, count: 4)
        desc.textures = (textures[0], textures[1], textures[2], textures[3])
        let buffers = descriptor.buffers.map(\.rawValue) + [UInt64](repeating: 0, count: 4)
        desc.buffers = (buffers[0], buffers[1], buffers[2], buffers[3])
        desc.disable_depth_test = !descriptor.depthTest
        desc.disable_depth_write = !descriptor.depthWrite
        let parameters: Data
        switch descriptor.kind {
        case .unlit:
            desc.kind = W3D_MATERIAL_KIND_UNLIT.rawValue
            parameters = Data()
        case .lit:
            desc.kind = W3D_MATERIAL_KIND_LIT.rawValue
            parameters = Data()
        case let .custom(shader, block):
            desc.kind = W3D_MATERIAL_KIND_CUSTOM.rawValue
            desc.shader = shader.rawValue
            parameters = block
        }
        var handle: W3DMaterial = 0
        try mutate {
            parameters.withUnsafeBytes { block in
                desc.params = block.isEmpty ? nil : block.baseAddress
                desc.params_len = block.count
                return w3d_material_create(rawHandle, &desc, &handle)
            }
        }
        return Material(rawValue: handle)
    }

    /// Built-in materials: replaces the base colour (linear RGBA).
    public func setColor(_ color: SIMD4<Float>, of material: Material) throws {
        try mutate { withFloats(color) { w3d_material_set_color(rawHandle, material.rawValue, $0) } }
    }

    /// Custom materials: replaces the uniform block. Same size rules as at creation.
    public func setParameters(_ parameters: Data, of material: Material) throws {
        try mutate {
            parameters.withUnsafeBytes {
                w3d_material_set_params(rawHandle, material.rawValue, $0.baseAddress, $0.count)
            }
        }
    }

    /// Custom materials: replaces the uniform block with the bytes of a trivial value: its
    /// `MemoryLayout<Parameters>.size` bytes, no tail padding.
    ///
    /// Expert API: `Parameters` must have no internal padding (no gaps between fields, no `SIMD3`
    /// field) and must match the WGSL struct's layout. Otherwise build the block with
    /// ``PackedBytes`` and pass its ``PackedBytes/data``.
    public func setParameters<Parameters>(_ parameters: Parameters,
                                          of material: Material) throws {
        try setParameters(bytesOf(parameters), of: material)
    }

    /// Destroys a material. Nodes that use it draw nothing.
    public func destroy(_ material: Material) throws {
        try mutate { w3d_material_destroy(rawHandle, material.rawValue) }
    }

    // MARK: Nodes

    /// Creates a node that draws `mesh` with `material`.
    public func makeNode(mesh: Mesh, material: Material,
                         transform: simd_float4x4 = matrix_identity_float4x4) throws -> Node {
        var handle: W3DNode = 0
        try mutate {
            withFloats(transform) {
                w3d_node_create(rawHandle, mesh.rawValue, material.rawValue, $0, &handle)
            }
        }
        return Node(rawValue: handle)
    }

    /// Sets a node's model matrix.
    public func setTransform(_ transform: simd_float4x4, of node: Node) throws {
        try mutate {
            withFloats(transform) { w3d_node_set_transform(rawHandle, node.rawValue, $0) }
        }
    }

    /// Sets a node's tint (linear RGBA multiplier).
    public func setTint(_ tint: SIMD4<Float>, of node: Node) throws {
        try mutate { withFloats(tint) { w3d_node_set_tint(rawHandle, node.rawValue, $0) } }
    }

    /// Shows or hides a node.
    public func setVisible(_ visible: Bool, of node: Node) throws {
        try mutate { w3d_node_set_visible(rawHandle, node.rawValue, visible) }
    }

    /// Changes the material a node draws with.
    public func setMaterial(_ material: Material, of node: Node) throws {
        try mutate { w3d_node_set_material(rawHandle, node.rawValue, material.rawValue) }
    }

    /// Draws the node's mesh once per instance, each relative to the node's transform. An empty
    /// array returns the node to a single, non-instanced draw.
    public func setInstances(_ instances: [Instance], of node: Node) throws {
        let converted = instances.map(\.cValue)
        try mutate {
            converted.withUnsafeBufferPointer {
                w3d_node_set_instances(rawHandle, node.rawValue, $0.baseAddress,
                                       UInt32(clamping: $0.count))
            }
        }
    }

    /// Sets the bytes the node's shader reads from its `var<immediate>` block when the node is
    /// drawn: 4 to 256 bytes, a multiple of 4, every byte initialized; bytes past them read as
    /// zero. An empty buffer clears them. A node whose bytes are longer than its shader's block
    /// is not drawn. Needs
    /// ``HostConfiguration/immediateSize``.
    public func setImmediates(bytes: UnsafeRawBufferPointer, of node: Node) throws {
        try mutate {
            w3d_node_set_immediates(rawHandle, node.rawValue, bytes.baseAddress, bytes.count)
        }
    }

    /// Sets a node's immediate data from bytes packed field by field.
    public func setImmediates(packed bytes: PackedBytes, of node: Node) throws {
        try bytes.withUnsafeBytes { try setImmediates(bytes: $0, of: node) }
    }

    /// Sets a node's immediate data from a trivial value (for example `SIMD4<Float>` or a struct
    /// that mirrors the shader's `var<immediate>` struct with its padding): its
    /// `MemoryLayout<Value>.size` bytes, no tail padding, so the size must be a multiple of 4.
    ///
    /// Expert API: `Value` must have no internal padding (no gaps between fields, no `SIMD3`
    /// field). ``setImmediates(packed:of:)`` has no such requirement.
    public func setImmediates<Value>(_ value: Value, of node: Node) throws {
        precondition(_isPOD(Value.self), "\(Value.self) must be a trivial type")
        try withUnsafeBytes(of: value) { try setImmediates(bytes: $0, of: node) }
    }

    /// Clears a node's immediate data: its shader's `var<immediate>` block reads as zeros.
    public func clearImmediates(of node: Node) throws {
        try setImmediates(bytes: UnsafeRawBufferPointer(start: nil, count: 0), of: node)
    }

    /// Destroys a node.
    public func destroy(_ node: Node) throws {
        try mutate { w3d_node_destroy(rawHandle, node.rawValue) }
    }
}

/// Calls `body` with the base address and count of an optional array (nil, 0 if absent).
private func withOptionalBuffer<Element, R>(
    _ values: [Element]?, _ body: (UnsafePointer<Element>?, Int) -> R
) -> R {
    guard let values else { return body(nil, 0) }
    return values.withUnsafeBufferPointer { body($0.baseAddress, $0.count) }
}

/// Calls `body` with the pointer, count and format of optional index data.
private func withIndices<R>(
    _ indices: IndexData?, _ body: (UnsafeRawPointer?, Int, W3DIndexFormat) -> R
) -> R {
    switch indices {
    case .none:
        return body(nil, 0, W3D_INDEX_FORMAT_NONE)
    case let .uint16(values)?:
        return values.withUnsafeBufferPointer {
            body(UnsafeRawPointer($0.baseAddress), $0.count, W3D_INDEX_FORMAT_UINT16)
        }
    case let .uint32(values)?:
        return values.withUnsafeBufferPointer {
            body(UnsafeRawPointer($0.baseAddress), $0.count, W3D_INDEX_FORMAT_UINT32)
        }
    }
}

/// `value` as a `UInt32`, or ``EngineError/Code-swift.enum/invalidArgument`` naming `what`.
func uint32(_ value: Int, _ what: String) throws -> UInt32 {
    guard let converted = UInt32(exactly: value) else {
        throw EngineError(.invalidArgument, "\(value) \(what) do not fit in 32 bits")
    }
    return converted
}

extension Engine {
    /// Creates a built-in metallic-roughness material.
    public func makePBRMaterial(_ descriptor: PBRMaterialDescriptor) throws -> Material {
        var value = W3DPbrMaterialDesc()
        value.size = UInt32(MemoryLayout<W3DPbrMaterialDesc>.size)
        value.version = W3D_MOBILE_STRUCT_VERSION
        value.blend = descriptor.blend.rawValue
        value.cull = descriptor.cull.rawValue
        value.flags = typedMaterialFlags(depthTest: descriptor.depthTest, depthWrite: descriptor.depthWrite)
        let base = descriptor.baseColor
        let emissive = descriptor.emissive
        value.base_color = (base.x, base.y, base.z, base.w)
        value.emissive = (emissive.x, emissive.y, emissive.z)
        value.metallic = descriptor.metallic
        value.roughness = descriptor.roughness
        value.normal_scale = descriptor.normalScale
        value.occlusion_strength = descriptor.occlusionStrength
        if let cutoff = descriptor.alphaCutoff {
            value.flags |= W3D_TYPED_MATERIAL_ALPHA_MASK
            value.alpha_cutoff = cutoff
        }
        value.textures = (descriptor.baseColorTexture?.rawValue ?? 0,
                          descriptor.metallicRoughnessTexture?.rawValue ?? 0,
                          descriptor.normalTexture?.rawValue ?? 0,
                          descriptor.occlusionTexture?.rawValue ?? 0)
        var handle: W3DMaterial = 0
        try mutate { w3d_material_create_pbr(rawHandle, &value, &handle) }
        return Material(rawValue: handle)
    }

    /// Creates an opaque, alpha-tested Standard material.
    public func makeMaskMaterial(_ descriptor: AlphaMaskMaterialDescriptor) throws -> Material {
        var value = W3DMaskMaterialDesc()
        value.size = UInt32(MemoryLayout<W3DMaskMaterialDesc>.size)
        value.version = W3D_MOBILE_STRUCT_VERSION
        value.cull = descriptor.cull.rawValue
        value.flags = typedMaterialFlags(depthTest: descriptor.depthTest, depthWrite: descriptor.depthWrite)
        let base = descriptor.baseColor
        value.base_color = (base.x, base.y, base.z, base.w)
        value.alpha_cutoff = descriptor.alphaCutoff
        value.texture = descriptor.texture?.rawValue ?? 0
        var handle: W3DMaterial = 0
        try mutate { w3d_material_create_mask(rawHandle, &value, &handle) }
        return Material(rawValue: handle)
    }

    /// Sets whether this node casts directional and local shadows.
    public func setCastsShadows(_ casts: Bool, of node: Node) throws {
        try mutate { w3d_node_set_casts_shadows(rawHandle, node.rawValue, casts ? 1 : 0) }
    }
}

private func typedMaterialFlags(depthTest: Bool, depthWrite: Bool) -> UInt32 {
    (depthTest ? 0 : W3D_TYPED_MATERIAL_NO_DEPTH_TEST)
        | (depthWrite ? 0 : W3D_TYPED_MATERIAL_NO_DEPTH_WRITE)
}
