import Foundation
import QuartzCore
import WGPU3DEngineFFI
import XCTest
@testable import WGPU3DEngine

@MainActor
final class StaticUnlitMeshTests: XCTestCase {
    func testReportsFourPackedStridesAndAcceptsUnalignedData() throws {
        let engine = try Engine()
        let paths: [(uv: SIMD2<Float>, color: SIMD4<Float>, stride: Int)] = [
            (.zero, SIMD4(repeating: 1), 12),
            ([0.5, 1], SIMD4(repeating: 1), 20),
            (.zero, [1, 1, 1, 0.5], 28),
            ([-Float.zero, 0], [2, 1, 1, 1], 36),
        ]
        for path in paths {
            var storage = Data([0])
            storage.append(triangle(uv: path.uv, color: path.color))
            let source = storage.dropFirst()
            source.withUnsafeBytes { bytes in
                XCTAssertEqual(Int(bitPattern: bytes.baseAddress) % MemoryLayout<Float>.alignment, 1)
            }
            let result = try engine.makeStaticUnlitMesh(standardVertexData: source)
            XCTAssertEqual(result.vertexStride, path.stride)
            try engine.destroy(result.mesh)
        }
    }

    func testRejectsMalformedBytesAndIndicesWithoutWakingTheView() throws {
        let engine = try Engine()
        let target = SceneWakeCounter()
        engine.addTickTarget(target)
        let vertices = triangle()
        for bytes in [Data(), vertices.dropLast()] {
            assertEngineError(.invalidArgument) {
                try engine.makeStaticUnlitMesh(standardVertexData: bytes)
            }
        }
        assertEngineError(.invalidArgument) {
            try engine.makeStaticUnlitMesh(standardVertexData: vertices, indices: [])
        }
        assertEngineError(.invalidData) {
            try engine.makeStaticUnlitMesh(standardVertexData: vertices, indices: [0, 1])
        }
        assertEngineError(.invalidData) {
            try engine.makeStaticUnlitMesh(standardVertexData: vertices, indices: [0, 1, 3])
        }
        assertEngineError(.invalidData) {
            try engine.makeStaticUnlitMesh(standardVertexData: vertices.dropLast(48))
        }
        assertEngineError(.invalidData) {
            try engine.makeStaticUnlitMesh(standardVertexData: triangle(normal: [0, .nan, 1]))
        }
        XCTAssertEqual(target.sceneWakes, 0)

        let result = try engine.makeStaticUnlitMesh(standardVertexData: vertices, indices: [2, 0, 1])
        XCTAssertEqual(result.vertexStride, 12)
        XCTAssertEqual(target.sceneWakes, 1)
        try engine.destroy(result.mesh)
    }

    func testMeshRestrictionsAndCompatibilityWithExistingMeshes() throws {
        let engine = try Engine()
        let foreign = try Engine()
        let vertices = triangle()
        let packed = try engine.makeStaticUnlitMesh(standardVertexData: vertices).mesh
        let ordinary = try engine.makeMesh(vertices: [
            StandardVertex(position: [-1, -1, 0]), StandardVertex(position: [1, -1, 0]),
            StandardVertex(position: [0, 1, 0]),
        ], usage: .dynamic)
        let unlit = try engine.makeMaterial(.unlit())
        let anotherUnlit = try engine.makeMaterial(.unlit(color: [0, 1, 0, 1]))
        let lit = try engine.makeMaterial(.lit())
        let pbr = try engine.makePBRMaterial(PBRMaterialDescriptor())
        let mask = try engine.makeMaskMaterial(AlphaMaskMaterialDescriptor())
        let shader = try engine.makeShader(wgsl: testShaderSource)
        let buffer = try engine.makeStorageBuffer([SIMD4<Float>(repeating: 1)])
        let custom = try engine.makeMaterial(
            .custom(shader: shader, parameters: SIMD4<Float>(repeating: 1), buffers: [buffer]))
        let packedNode = try engine.makeNode(mesh: packed, material: unlit)

        for material in [lit, pbr, mask, custom] {
            assertEngineError(.invalidArgument) {
                try engine.makeNode(mesh: packed, material: material)
            }
            assertEngineError(.invalidArgument) {
                try engine.setMaterial(material, of: packedNode)
            }
        }
        let foreignUnlit = try foreign.makeMaterial(.unlit())
        assertEngineError(.invalidHandle) {
            try foreign.makeNode(mesh: packed, material: foreignUnlit)
        }
        assertEngineError(.invalidArgument) {
            try engine.updateVertices(of: packed, startingAt: -1, data: Data())
        }
        assertEngineError(.invalidArgument) {
            try engine.updateVertices(of: packed, data: Data())
        }

        let ordinaryNode = try engine.makeNode(mesh: ordinary, material: unlit)
        assertEngineError(.invalidArgument) {
            try engine.setLevelsOfDetail([LevelOfDetail(mesh: packed, distance: 5)], of: ordinaryNode)
        }
        try engine.setLevelsOfDetail([LevelOfDetail(mesh: ordinary, distance: 5)], of: packedNode)
        try engine.clearLevelsOfDetail(of: packedNode)
        try engine.setMaterial(anotherUnlit, of: packedNode)
        try engine.setMaterial(lit, of: ordinaryNode)
        try engine.updateVertices(of: ordinary, with: [StandardVertex(position: [-1, -1, 0])])
        XCTAssertEqual(engine.drainErrors(), [])
    }

    func testABICallOffMainThreadRejectsWithoutWritingOutputs() throws {
        // Engine is main-actor isolated. Verify the thread check at the imported C entry point.
        let engine = try Engine()
        let raw = engine.rawHandle
        let vertices = triangle()
        let result = Box<(status: UInt32, mesh: UInt64, stride: UInt32)?>(nil)
        let done = DispatchSemaphore(value: 0)
        let thread = Thread {
            var mesh: W3DMesh = 123
            var stride: UInt32 = 456
            let status = vertices.withUnsafeBytes { bytes in
                w3d_mesh_create_static_unlit(raw, bytes.baseAddress, bytes.count, nil, 0, &mesh, &stride)
            }
            result.value = (status.rawValue, mesh, stride)
            done.signal()
        }
        thread.qualityOfService = .userInteractive
        thread.start()
        XCTAssertEqual(done.wait(timeout: .now() + 5), .success)
        let rejected = try XCTUnwrap(result.value)
        XCTAssertEqual(rejected.status, W3D_STATUS_WRONG_THREAD.rawValue)
        XCTAssertEqual(rejected.mesh, 123)
        XCTAssertEqual(rejected.stride, 456)

        let accepted = try engine.makeStaticUnlitMesh(standardVertexData: vertices)
        XCTAssertEqual(accepted.vertexStride, 12)
        try engine.destroy(accepted.mesh)
    }

    func testPresentsAfterSourceDataIsReleased() throws {
        EngineHost.setAppPhase(.active)
        EngineHost.renderMode = .continuous
        let engine = try Engine(configuration: EngineConfiguration(sampleCount: 1))
        let released = Box(false)
        let mesh = try autoreleasepool {
            let bytes = triangle()
            let allocation = UnsafeMutableRawPointer.allocate(
                byteCount: bytes.count, alignment: MemoryLayout<Float>.alignment)
            bytes.copyBytes(to: allocation.assumingMemoryBound(to: UInt8.self), count: bytes.count)
            let input = Data(bytesNoCopy: allocation, count: bytes.count, deallocator: .custom { pointer, _ in
                pointer.deallocate()
                released.value = true
            })
            let result = try engine.makeStaticUnlitMesh(standardVertexData: input, indices: [0, 1, 2])
            XCTAssertEqual(result.vertexStride, 12)
            return result.mesh
        }
        XCTAssertTrue(released.value)
        let material = try engine.makeMaterial(.unlit(color: [1, 0, 0, 1]))
        _ = try engine.makeNode(mesh: mesh, material: material)
        try engine.setOrbit(target: .zero, distance: 5, yaw: 0, pitch: 0)

        let layer = CAMetalLayer()
        layer.frame = CGRect(x: 0, y: 0, width: 128, height: 128)
        let view = ViewState(widthPixels: 128, heightPixels: 128, scale: 1,
                             inWindow: true, hidden: false)
        let initialPresented = EngineHost.status.presented
        var surface: SurfaceHandle?
        defer {
            if let surface {
                EngineHost.detach(surface)
                let retired = pump(timeout: 10) {
                    (try? EngineHost.destroy(surface)) == .retired
                }
                XCTAssertTrue(retired, "the packed mesh surface never retired")
            }
        }

        let presented = try pump(timeout: 15) {
            let tick = try engine.tick(layer: layer, view: view)
            if let opened = tick.opened { surface = opened }
            return EngineHost.status.presented > initialPresented && engine.stats.triangles == 1
        }
        XCTAssertTrue(presented, "expected a presented triangle after releasing the Swift input")
        XCTAssertEqual(engine.stats.nodesDrawn, 1)
        XCTAssertEqual(engine.drainErrors(), [])
    }

    private func triangle(uv: SIMD2<Float> = .zero, color: SIMD4<Float> = SIMD4(repeating: 1),
                          normal: SIMD3<Float> = [0, 0, 1]) -> Data {
        let positions: [SIMD3<Float>] = [[-1, -1, 0], [1, -1, 0], [0, 1, 0]]
        var vertices = PackedBytes(count: positions.count, stride: 48)
        for (i, position) in positions.enumerated() {
            vertices.write(position, element: i, offset: 0)
            vertices.write(normal, element: i, offset: 12)
            vertices.write(uv, element: i, offset: 24)
            vertices.write(color, element: i, offset: 32)
        }
        return vertices.data
    }
}

@MainActor
private final class SceneWakeCounter: TickTarget {
    private(set) var sceneWakes = 0

    func setNeedsTick() {}
    func sceneNeedsTick() { sceneWakes += 1 }
}
