import CoreGraphics
import Foundation
import simd
import WGPU3DEngineFFI
import XCTest
@testable import WGPU3DEngine

@MainActor
final class EngineTests: XCTestCase {
    func testABIVersionMatchesHeader() throws {
        XCTAssertEqual(EngineHost.abiVersion, EngineHost.headerABIVersion)
        XCTAssertEqual(EngineHost.abiVersion, UInt32(W3D_ABI_VERSION))
        XCTAssertNoThrow(try EngineHost.verifyABI())
        XCTAssertFalse(EngineHost.version.isEmpty)
        XCTAssertGreaterThan(EngineHost.now, 0)
    }

    func testACustomShaderWrittenAgainstThePreludeValidates() throws {
        let engine = try Engine()
        let shader = try engine.makeShader(wgsl: testShaderSource, name: "prelude")
        try engine.destroy(shader)
        // Without the prelude the same body does not validate: it uses the prelude's names.
        let body = String(testShaderSource.dropFirst(ShaderSource.prelude.count))
        assertEngineError(.shaderError) { try engine.makeShader(wgsl: body, name: "bare") }
    }

    func testAnMSLFragmentStageCanDrawAProgrammableMaterial() throws {
        let engine = try Engine()
        let msl = """
            #include <metal_stdlib>
            using namespace metal;
            fragment float4 fs_main(float4 dst [[color(0)]]) { return float4(1.0 - dst.rgb, 1.0); }
            """
        #if targetEnvironment(simulator)
        // The simulator's GPU runs no MSL fragment stage: the library lacks
        // `LibraryCapabilities.mslFragment` there, and registration is refused before the WGSL
        // is validated.
        XCTAssertFalse(EngineHost.capabilities.contains(.mslFragment))
        assertEngineError(.unsupported) {
            try engine.makeShader(wgsl: testShaderSource, mslFragment: msl, name: "invert")
        }
        assertEngineError(.unsupported) {
            try engine.makeShader(wgsl: "fn broken( -> {", mslFragment: msl)
        }
        assertEngineError(.unsupported) {
            try engine.makeShader(wgsl: testShaderSource, mslFragment: "fragment void f() {}")
        }
        #else
        let shader = try engine.makeShader(wgsl: testShaderSource, mslFragment: msl, name: "invert")
        // The test shader reads one storage buffer in group 2.
        let buffer = try engine.makeStorageBuffer([SIMD4<Float>(1, 1, 1, 1)])
        var descriptor = MaterialDescriptor.custom(
            shader: shader, parameters: SIMD4<Float>(1, 1, 1, 1), buffers: [buffer])
        descriptor.blend = .programmable
        let material = try engine.makeMaterial(descriptor)
        try engine.destroy(material)
        try engine.destroy(shader)
        try engine.destroy(buffer)
        // The WGSL is still validated, and the MSL needs the fs_main entry point.
        assertEngineError(.shaderError) {
            try engine.makeShader(wgsl: "fn broken( -> {", mslFragment: msl)
        }
        assertEngineError(.shaderError) {
            try engine.makeShader(wgsl: testShaderSource, mslFragment: "fragment void f() {}")
        }
        #endif
        XCTAssertEqual(BlendMode.programmable.rawValue, UInt32(W3D_BLEND_MODE_PROGRAMMABLE.rawValue))
    }

    func testEngineCreateAndDestroy() throws {
        var engine: Engine? = try Engine(configuration: EngineConfiguration(sampleCount: 1))
        let raw = try XCTUnwrap(engine?.rawHandle)
        XCTAssertNotEqual(raw, 0)
        var stats = W3DEngineStats()
        XCTAssertEqual(w3d_engine_stats(raw, &stats), W3D_STATUS_OK)
        engine = nil
        // Released on the main thread with no surface: destroyed at once.
        XCTAssertEqual(w3d_engine_stats(raw, &stats), W3D_STATUS_INVALID_HANDLE)
    }

    func testUploadTelemetryStartsAtZeroForABudgetedEngine() throws {
        let engine = try Engine(configuration: EngineConfiguration(uploadBudget: 16 * 1_024 * 1_024))
        var raw = W3DRenderStats()
        XCTAssertEqual(w3d_engine_render_stats(engine.rawHandle, &raw), W3D_STATUS_OK)
        XCTAssertEqual(engine.renderStats.uploadPeakKiB, 0)
        XCTAssertEqual(engine.renderStats.deferredKiB, 0)
        XCTAssertEqual(engine.renderStats.deferredPeakKiB, 0)
    }

    func testRenderFeaturesAmbientOcclusionAndLevelsOfDetailAreChecked() throws {
        XCTAssertEqual(RenderFeatures.depthPrepass.rawValue, 1)
        XCTAssertEqual(RenderFeatures.orderIndependentTransparency.rawValue,
                       W3D_RENDER_FEATURE_ORDER_INDEPENDENT_TRANSPARENCY.rawValue)
        let engine = try Engine(configuration: EngineConfiguration(renderFeatures: .depthPrepass))
        XCTAssertEqual(engine.renderFeatures, .depthPrepass)
        try engine.setRenderFeatures([.occlusionCulling, .tiledLighting])
        XCTAssertEqual(engine.renderFeatures, [.occlusionCulling, .tiledLighting])
        assertEngineError(.invalidArgument) {
            try engine.setRenderFeatures(RenderFeatures(rawValue: 1 << 8))
        }
        XCTAssertEqual(engine.renderFeatures, [.occlusionCulling, .tiledLighting], "unchanged")
        XCTAssertEqual(engine.renderStats, .zero, "no frame yet")
        // Without a view no frame resolves the request: pending, echoed, nothing in effect.
        let report = engine.effectiveRenderFeatures
        XCTAssertTrue(report.isPending)
        XCTAssertEqual(report.requested, [.occlusionCulling, .tiledLighting])
        XCTAssertEqual(report.resolved, [])
        XCTAssertEqual(report.effective, [])
        XCTAssertEqual(report.frame, 0)
        XCTAssertEqual(report.requestedSampleCount, 4)
        XCTAssertEqual(report.sampleCount, 0)
        XCTAssertEqual(report.status(of: .occlusionCulling), .off, "the device decides")
        try engine.setRenderFeatures(.orderIndependentTransparency)
        let oit = engine.effectiveRenderFeatures
        XCTAssertEqual(oit.requested, .orderIndependentTransparency)
        XCTAssertEqual(oit.status(of: .orderIndependentTransparency),
                       EngineHost.capabilities.contains(.orderIndependentTransparency)
                           ? .off : .unsupportedBuild,
                       "the build alone decides")
        try engine.setRenderFeatures([.occlusionCulling, .tiledLighting])
        let shallow = try Engine(configuration: EngineConfiguration(
            depthBuffer: false, renderFeatures: .depthPrepass))
        XCTAssertEqual(shallow.effectiveRenderFeatures.status(of: .depthPrepass), .noDepthBuffer)
        XCTAssertTrue(shallow.effectiveRenderFeatures.isPending)

        try engine.setAmbientOcclusion(AmbientOcclusion(radius: 0.8, intensity: 2, bias: 0.05))
        try engine.setAmbientOcclusion(nil)
        assertEngineError(.invalidArgument) {
            try engine.setAmbientOcclusion(AmbientOcclusion(radius: 0))
        }
        assertEngineError(.invalidArgument) {
            try engine.setAmbientOcclusion(AmbientOcclusion(intensity: 5))
        }

        let fine = try engine.makeMesh(.sphere())
        let coarse = try engine.makeMesh(.sphere(radius: 0.5, segments: 8, rings: 4))
        let material = try engine.makeMaterial(.lit(color: [1, 1, 1, 1]))
        let node = try engine.makeNode(mesh: fine, material: material)
        try engine.setLevelsOfDetail([LevelOfDetail(mesh: coarse, distance: 10)],
                                     cullDistance: 50, of: node)
        try engine.setLevelsOfDetail([], cullDistance: 5, of: node)
        try engine.setLevelsOfDetail([LevelOfDetail(mesh: coarse, distance: 10)], hysteresis: 0,
                                     of: node)
        try engine.setLevelsOfDetail([LevelOfDetail(mesh: coarse, distance: 10)], hysteresis: 0.5,
                                     of: node)
        try engine.clearLevelsOfDetail(of: node)
        for hysteresis: Float in [-0.01, 0.51, .nan] {
            assertEngineError(.invalidArgument) {
                try engine.setLevelsOfDetail([LevelOfDetail(mesh: coarse, distance: 10)],
                                             hysteresis: hysteresis, of: node)
            }
        }
        try engine.setLODBias(2)
        try engine.setLODBias(1)
        for bias: Float in [0, -1, .nan, .infinity] {
            assertEngineError(.invalidArgument) { try engine.setLODBias(bias) }
        }
        assertEngineError(.invalidArgument) {
            try engine.setLevelsOfDetail([LevelOfDetail(mesh: coarse, distance: 10),
                                          LevelOfDetail(mesh: coarse, distance: 5)], of: node)
        }
        assertEngineError(.invalidArgument) {
            try engine.setLevelsOfDetail([LevelOfDetail(mesh: coarse, distance: 10)],
                                         cullDistance: 10, of: node)
        }
        assertEngineError(.invalidArgument) {
            try engine.setLevelsOfDetail([], cullDistance: 0, of: node)
        }
        let other = try Engine()
        let foreign = try other.makeMesh(.box())
        assertEngineError(.invalidHandle) {
            try engine.setLevelsOfDetail([LevelOfDetail(mesh: foreign, distance: 1)], of: node)
        }
        XCTAssertEqual(engine.drainErrors(), [])
    }

    func testLocalLightsAreCheckedUpdatedAndDestroyed() throws {
        let spot = LocalLight.spot(at: [0, 3, 0], direction: [0, -2, 0], innerAngle: 0.2,
                                   outerAngle: .pi / 2, color: [1, 0.9, 0.8], intensity: 4,
                                   range: 10)
        let desc = spot.cValue
        XCTAssertEqual(desc.kind, W3D_LIGHT_KIND_SPOT.rawValue)
        XCTAssertEqual(desc.direction.1, -2, "normalised by the engine, not here")
        XCTAssertEqual(desc.outer_angle, .pi / 2)
        XCTAssertEqual(LocalLight.point(at: .zero, range: 1).cValue.kind,
                       W3D_LIGHT_KIND_POINT.rawValue)

        let engine = try Engine()
        let point = LocalLight.point(at: [1, 2, 3], color: [1, 0.5, 0.25], intensity: 2,
                                     range: 6)
        let a = try engine.makeLight(point)
        let b = try engine.makeLight(spot)
        XCTAssertNotEqual(a, b)
        XCTAssertNotEqual(a.rawValue, 0)
        try engine.setLight(spot, of: a)
        try engine.setLight(point, of: b)

        let refused = [
            LocalLight.point(at: [.nan, 0, 0], range: 1),
            LocalLight.point(at: .zero, color: [-1, 0, 0], range: 1),
            LocalLight.point(at: .zero, intensity: -1, range: 1),
            LocalLight.point(at: .zero, range: 0),
            LocalLight.point(at: .zero, range: .infinity),
            LocalLight.spot(at: .zero, direction: .zero, innerAngle: 0, outerAngle: 0.5,
                            range: 1),
            LocalLight.spot(at: .zero, direction: [0, -1, 0], innerAngle: 0.6, outerAngle: 0.5,
                            range: 1),
            LocalLight.spot(at: .zero, direction: [0, -1, 0], innerAngle: 0, outerAngle: 1.6,
                            range: 1),
        ]
        for light in refused {
            assertEngineError(.invalidArgument) { _ = try engine.makeLight(light) }
            assertEngineError(.invalidArgument) { try engine.setLight(light, of: a) }
        }

        let other = try Engine()
        assertEngineError(.invalidHandle) { try other.setLight(point, of: a) }
        assertEngineError(.invalidHandle) { try other.destroy(a) }
        try engine.destroy(b)
        assertEngineError(.invalidHandle) { try engine.destroy(b) }
        assertEngineError(.invalidHandle) { try engine.setLight(point, of: b) }
        try engine.destroy(a)
        XCTAssertEqual(engine.drainErrors(), [])
    }

    func testEveryResourceKindCanBeCreatedAndDestroyed() throws {
        let engine = try Engine()
        let primitives: [Primitive] = [
            .triangle, .quad(), .plane(width: 4, depth: 4, subdivisions: 2), .box(),
            .sphere(radius: 1, segments: 16, rings: 8), .cylinder(), .torus(),
        ]
        let meshes = try primitives.map { try engine.makeMesh($0) }
        XCTAssertEqual(Set(meshes).count, meshes.count)

        let standard = try engine.makeMesh(
            vertices: [
                StandardVertex(position: [0, 0, 0]), StandardVertex(position: [1, 0, 0]),
                StandardVertex(position: [0, 1, 0]),
            ],
            indices: [0, 1, 2], usage: .dynamic)
        try engine.updateVertices(of: standard, with: [StandardVertex(position: [0, 0, 1])])

        let custom = try makeCustomMesh(engine)
        let pixels = Data(repeating: 255, count: 4 * 4 * 4)
        let texture = try engine.makeTexture(rgba8: pixels, width: 4, height: 4)
        let buffer = try engine.makeStorageBuffer([SIMD4<Float>(1, 1, 1, 1)])
        try engine.updateStorageBuffer(buffer, with: [SIMD4<Float>(0.5, 0.5, 0.5, 1)])
        let shader = try engine.makeShader(wgsl: testShaderSource, name: "test")
        let lit = try engine.makeMaterial(.lit(color: [1, 0, 0, 1], texture: texture))
        let unlit = try engine.makeMaterial(.unlit(color: [0, 1, 0, 1]))
        let customMaterial = try engine.makeMaterial(
            .custom(shader: shader, parameters: SIMD4<Float>(1, 1, 1, 1), buffers: [buffer]))
        try engine.setColor([0, 0, 1, 1], of: lit)
        try engine.setParameters(SIMD4<Float>(0.2, 0.4, 0.6, 1), of: customMaterial)

        let node = try engine.makeNode(mesh: meshes[3], material: lit)
        try engine.setTransform(matrix_identity_float4x4, of: node)
        try engine.setTint([1, 1, 1, 0.5], of: node)
        try engine.setVisible(false, of: node)
        try engine.setMaterial(unlit, of: node)
        try engine.setInstances((0..<8).map { _ in Instance() }, of: node)
        try engine.setInstances([], of: node)
        try engine.setImmediates(SIMD4<Float>(1, 0, 0, 1), of: node)
        assertEngineError(.invalidArgument) { try engine.setImmediates(UInt16(1), of: node) }
        try engine.clearImmediates(of: node)
        let customNode = try engine.makeNode(mesh: custom, material: customMaterial)

        try engine.destroy(customNode)
        try engine.destroy(node)
        try engine.destroy(customMaterial)
        try engine.destroy(unlit)
        try engine.destroy(lit)
        try engine.destroy(shader)
        try engine.destroy(buffer)
        try engine.destroy(texture)
        try engine.destroy(custom)
        try engine.destroy(standard)
        for mesh in meshes { try engine.destroy(mesh) }
        XCTAssertEqual(engine.drainErrors(), [])
    }

    func testStaleHandlesAreRejected() throws {
        let engine = try Engine()
        let mesh = try engine.makeMesh(.box())
        let material = try engine.makeMaterial(.lit())
        let node = try engine.makeNode(mesh: mesh, material: material)
        try engine.destroy(node)
        assertEngineError(.invalidHandle) { try engine.destroy(node) }
        assertEngineError(.invalidHandle) { try engine.setTransform(matrix_identity_float4x4, of: node) }
        try engine.destroy(mesh)
        assertEngineError(.invalidHandle) { try engine.makeNode(mesh: mesh, material: material) }
        assertEngineError(.invalidHandle) { try engine.destroy(Texture(rawValue: 0)) }
        assertEngineError(.invalidHandle) { try engine.destroy(Node(rawValue: 0xDEAD_BEEF)) }
    }

    func testForeignHandlesAreRejected() throws {
        let first = try Engine()
        let second = try Engine()
        let mesh = try first.makeMesh(.sphere())
        let material = try second.makeMaterial(.unlit())
        assertEngineError(.invalidHandle) { try second.makeNode(mesh: mesh, material: material) }
        assertEngineError(.invalidHandle) { try second.destroy(mesh) }
        try first.destroy(mesh)
    }

    func testInvalidMeshDataThrowsWithAMessage() throws {
        let engine = try Engine()
        let position = VertexAttribute(.position, format: .float32x3, offset: 0, shaderLocation: 0)
        // Not a whole number of vertices.
        XCTAssertThrowsError(try engine.makeMesh(vertexData: Data(count: 10), stride: 12,
                                                 attributes: [position])) { error in
            let error = error as? EngineError
            XCTAssertNotNil(error)
            XCTAssertFalse(error?.message.isEmpty ?? true)
        }
        // No position attribute.
        let color = VertexAttribute(.color(), format: .float32x4, offset: 0, shaderLocation: 3)
        XCTAssertThrowsError(try engine.makeMesh(vertexData: Data(count: 48), stride: 16,
                                                 attributes: [color])) { error in
            XCTAssertFalse((error as? EngineError)?.message.isEmpty ?? true)
        }
        // Indices out of range.
        XCTAssertThrowsError(try engine.makeMesh(
            vertices: [StandardVertex(position: .zero)], indices: [0, 1, 2])) { error in
            XCTAssertFalse((error as? EngineError)?.message.isEmpty ?? true)
        }
        // Texture bytes that do not match the size (checked before the library is called).
        assertEngineError(.invalidData) {
            try engine.makeTexture(rgba8: Data(count: 15), width: 2, height: 2)
        }
        // Too many textures.
        let texture = try engine.makeTexture(rgba8: Data(count: 4), width: 1, height: 1)
        assertEngineError(.invalidArgument) {
            try engine.makeMaterial(MaterialDescriptor(kind: .lit,
                                                       textures: Array(repeating: texture, count: 5)))
        }
    }

    func testMakeTextureWithHugeSizeThrows() throws {
        let engine = try Engine()
        let huge = Int(UInt32.max)
        // The byte count overflows `Int`: reported, not trapped (also not in the message).
        assertEngineError(.invalidData) {
            try engine.makeTexture(rgba8: Data(), width: huge, height: huge)
        }
    }

    // The library refuses a side above 16384; Swift refuses it before calling it (review H2).
    func testMakeTextureAboveMaxSideThrows() throws {
        let engine = try Engine()
        assertEngineError(.invalidData) {
            try engine.makeTexture(rgba8: Data(count: 16_385 * 4), width: 16_385, height: 1)
        }
        assertEngineError(.invalidData) {
            try engine.makeTexture(rgba8: Data(count: 16_385 * 4), width: 1, height: 16_385)
        }
    }

    // An image the library would refuse is not converted (review H2). The test image is
    // 1 bit per pixel, so it is about 2 KiB; converted to RGBA8 it would be 64 KiB.
    func testMakeTextureFromOversizedCGImageThrows() throws {
        let engine = try Engine()
        let width = 16_385
        let rowBytes = (width + 7) / 8
        let provider = try XCTUnwrap(CGDataProvider(data: Data(count: rowBytes) as CFData))
        let image = try XCTUnwrap(CGImage(
            width: width, height: 1, bitsPerComponent: 1, bitsPerPixel: 1, bytesPerRow: rowBytes,
            space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGBitmapInfo(rawValue: 0),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
        assertEngineError(.invalidData) { try engine.makeTexture(cgImage: image) }
    }

    func testRGBA8ByteCountChecksSidesAndOverflow() throws {
        XCTAssertEqual(try Engine.rgba8ByteCount(width: 1, height: 1), 4)
        XCTAssertEqual(try Engine.rgba8ByteCount(width: 16_384, height: 16_384), 1 << 30)
        for (width, height) in [(0, 1), (1, 0), (-1, 1), (16_385, 1), (Int.max, Int.max)] {
            assertEngineError(.invalidData) { try Engine.rgba8ByteCount(width: width, height: height) }
        }
    }

    func testNegativeFirstVertexThrows() throws {
        let engine = try Engine()
        let mesh = try engine.makeMesh(
            vertices: [
                StandardVertex(position: [0, 0, 0]), StandardVertex(position: [1, 0, 0]),
                StandardVertex(position: [0, 1, 0]),
            ],
            indices: [0, 1, 2], usage: .dynamic)
        let replacement = [StandardVertex(position: [0, 0, 1])]
        // Neither is clamped onto the first or the last vertex.
        assertEngineError(.invalidArgument) {
            try engine.updateVertices(of: mesh, startingAt: -1, with: replacement)
        }
        assertEngineError(.invalidArgument) {
            try engine.updateVertices(of: mesh, startingAt: Int(UInt32.max) + 1, with: replacement)
        }
        try engine.updateVertices(of: mesh, startingAt: 2, with: replacement)
        try engine.destroy(mesh)
    }

    func testSettleIntervalConversionNeverTraps() throws {
        for interval in [Double.nan, .infinity, -.infinity] {
            assertEngineError(.invalidArgument) { try EngineHost.settleNanoseconds(interval) }
        }
        XCTAssertEqual(try EngineHost.settleNanoseconds(1e300), UInt64.max)
        XCTAssertEqual(try EngineHost.settleNanoseconds(2e10), UInt64.max)
        XCTAssertEqual(try EngineHost.settleNanoseconds(1.8e10), 18_000_000_000_000_000_000)
        XCTAssertEqual(try EngineHost.settleNanoseconds(-1), 0)
        XCTAssertEqual(try EngineHost.settleNanoseconds(0), 0)
        XCTAssertEqual(try EngineHost.settleNanoseconds(0.05), 50_000_000)
    }

    func testInvalidWGSLThrowsShaderError() throws {
        let engine = try Engine()
        assertEngineError(.shaderError) {
            try engine.makeShader(wgsl: "fn broken( -> {", name: "broken")
        }
        assertEngineError(.shaderError) {
            // Valid WGSL without the vertex and fragment stages of a material shader.
            try engine.makeShader(wgsl: "fn helper() -> f32 { return 1.0; }")
        }
    }

    func testCameraAndOrbitCalls() throws {
        let engine = try Engine()
        try engine.setPerspective(fovY: .pi / 3, near: 0.1, far: 100)
        try engine.setOrthographic(height: 10, near: 0.1, far: 100)
        try engine.setPerspective(fovY: .pi / 3, near: 0.1, far: 100)
        try engine.lookAt(eye: [0, 2, 5], target: .zero)
        try engine.setOrbit(target: .zero, distance: 5, yaw: 0, pitch: 0.3)
        try engine.setOrbitLimits(minDistance: 1, maxDistance: 50, minPitch: -1.2, maxPitch: 1.2)
        try engine.orbitRotate(yaw: 0.5, pitch: 0.1)
        // Panning and picking need the view's size, which only a tick provides.
        assertEngineError(.refused) { try engine.orbitPan(dxPixels: 10, dyPixels: -5) }
        assertEngineError(.refused) { try engine.screenRay(atPixel: [1, 1]) }
        try engine.orbitZoom(by: 1.5)
        try engine.frameSphere(center: [0, 1, 0], radius: 2)
        try engine.setDirectionalLight(direction: [-0.3, -1, -0.2], color: [1, 1, 1], intensity: 2)
        try engine.setAmbientLight(color: [0.2, 0.2, 0.3], intensity: 1)
        try engine.setClearColor([0.1, 0.1, 0.12, 1])
        engine.requestFrame()
        XCTAssertEqual(engine.drainErrors(), [])
    }

    func testOffMainThreadCallFailsWithWrongThread() throws {
        // The main thread calls first, so it is the UI thread on every platform.
        let engine = try Engine()
        let raw = engine.rawHandle
        let status = Box<UInt32>(UInt32.max)
        let message = Box<String>("")
        let done = DispatchSemaphore(value: 0)
        let thread = Thread {
            status.value = w3d_engine_request_frame(raw).rawValue
            message.value = EngineError.lastErrorMessage() ?? ""
            done.signal()
        }
        // The main thread waits for it: same QoS, no priority inversion.
        thread.qualityOfService = .userInteractive
        thread.start()
        XCTAssertEqual(done.wait(timeout: .now() + 5), .success)
        XCTAssertEqual(status.value, W3D_STATUS_WRONG_THREAD.rawValue)
        XCTAssertFalse(message.value.isEmpty)
        // Still usable from the UI thread.
        XCTAssertEqual(w3d_engine_request_frame(raw), W3D_STATUS_OK)
    }

    func testTextureFromCGImage() throws {
        let engine = try Engine()
        let image = try XCTUnwrap(makeImage(width: 8, height: 4))
        let texture = try engine.makeTexture(cgImage: image)
        try engine.destroy(texture)
    }

    private func makeCustomMesh(_ engine: Engine) throws -> Mesh {
        struct Vertex {
            var x: Float, y: Float, z: Float
            var weight: Float
        }
        let vertices = [
            Vertex(x: 0, y: 0, z: 0, weight: 1), Vertex(x: 1, y: 0, z: 0, weight: 0.5),
            Vertex(x: 0, y: 1, z: 0, weight: 0.25),
        ]
        let attributes = [
            VertexAttribute(.position, format: .float32x3, offset: 0, shaderLocation: 0),
            VertexAttribute(.custom(id: 1), format: .float32, offset: 12, shaderLocation: 5),
        ]
        let mesh = try engine.makeMesh(vertices: vertices, attributes: attributes,
                                       indices: .uint16([0, 1, 2]), usage: .dynamic)
        try engine.updateVertices(of: mesh, startingAt: 1,
                                  with: [Vertex(x: 2, y: 0, z: 0, weight: 0.75)])
        return mesh
    }
}

/// An image whose top row is red and every other row blue, opaque.
func makeImage(width: Int, height: Int) -> CGImage? {
    var bytes = [UInt8](repeating: 0, count: width * height * 4)
    for y in 0..<height {
        for x in 0..<width {
            let i = (y * width + x) * 4
            bytes[i] = y == 0 ? 255 : 0
            bytes[i + 2] = y == 0 ? 0 : 255
            bytes[i + 3] = 255
        }
    }
    guard let provider = CGDataProvider(data: Data(bytes) as CFData),
          let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
    return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                   bytesPerRow: width * 4, space: space,
                   bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                   provider: provider, decode: nil, shouldInterpolate: false,
                   intent: .defaultIntent)
}
