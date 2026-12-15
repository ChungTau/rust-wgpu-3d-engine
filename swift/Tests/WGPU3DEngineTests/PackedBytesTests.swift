import Foundation
import simd
import XCTest
@testable import WGPU3DEngine

/// The initialized-byte contract of raw inputs (review M7): `PackedBytes` writes declared fields
/// into zero-filled bytes at explicit offsets, and the generic trivial-type overloads zero each
/// element's tail padding.
@MainActor
final class PackedBytesTests: XCTestCase {
    /// 17 bytes of fields, 32 bytes of stride: 15 bytes of tail padding per element.
    private struct TailPadded {
        var vector: SIMD4<Float>
        var tag: UInt8
    }

    /// An array of `TailPadded` whose padding bytes hold 0xAB, as uninitialized memory might.
    private func dirtyElements(_ count: Int) -> [TailPadded] {
        let stride = MemoryLayout<TailPadded>.stride
        return [TailPadded](unsafeUninitializedCapacity: count) { buffer, initialized in
            UnsafeMutableRawBufferPointer(buffer).initializeMemory(as: UInt8.self,
                                                                   repeating: 0xAB)
            for index in 0..<count {
                buffer[index].vector = SIMD4<Float>(repeating: Float(index + 1))
                buffer[index].tag = UInt8(index + 1)
            }
            initialized = count
            XCTAssertEqual(UnsafeMutableRawBufferPointer(buffer).count, count * stride)
        }
    }

    func testTailPaddingIsZeroed() throws {
        let size = MemoryLayout<TailPadded>.size
        let stride = MemoryLayout<TailPadded>.stride
        XCTAssertEqual(size, 17)
        XCTAssertEqual(stride, 32)
        let elements = dirtyElements(3)
        // The array's own storage really does carry the dirty padding.
        elements.withUnsafeBytes { raw in
            XCTAssertEqual(raw[size], 0xAB)
        }

        let sent = withInitializedBytes(of: elements) { [UInt8]($0) }
        XCTAssertEqual(sent.count, 3 * stride)
        for index in 0..<3 {
            let start = index * stride
            XCTAssertEqual(Array(sent[(start + size)..<(start + stride)]),
                           [UInt8](repeating: 0, count: stride - size), "tail of element \(index)")
            XCTAssertEqual(sent[start + 16], UInt8(index + 1), "tag of element \(index)")
            let vector = sent[start..<(start + 16)].withUnsafeBytes {
                $0.loadUnaligned(as: SIMD4<Float>.self)
            }
            XCTAssertEqual(vector, SIMD4<Float>(repeating: Float(index + 1)))
        }

        // The generic overloads go through it, and the engine takes the result.
        let engine = try Engine()
        let buffer = try engine.makeStorageBuffer(elements)
        try engine.updateStorageBuffer(buffer, with: Array(elements.prefix(1)))
        try engine.destroy(buffer)
    }

    func testTypesWithoutTailPaddingPassTheirOwnBytes() {
        let elements = [SIMD4<Float>(1, 2, 3, 4), SIMD4<Float>(5, 6, 7, 8)]
        let sent = withInitializedBytes(of: elements) { [UInt8]($0) }
        let own = elements.withUnsafeBytes { [UInt8]($0) }
        XCTAssertEqual(sent, own)
        XCTAssertTrue(withInitializedBytes(of: [SIMD4<Float>]()) { $0.isEmpty })
    }

    func testSIMD3WritesTwelveBytes() {
        var packed = PackedBytes(count: 1, stride: 16)
        packed.write(Float(9), offset: 12)
        packed.write(SIMD3<Float>(1, 2, 3), offset: 0)
        let floats = packed.bytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        XCTAssertEqual(floats, [1, 2, 3, 9], "a SIMD3 overwrote the field after it")

        // A SIMD3 fits in the last 12 bytes of a 16-byte element.
        var shifted = PackedBytes(count: 1, stride: 16)
        shifted.write(SIMD3<Float>(4, 5, 6), offset: 4)
        let shiftedFloats = shifted.bytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        XCTAssertEqual(shiftedFloats, [0, 4, 5, 6])

        var integers = PackedBytes(count: 1, stride: 16)
        integers.write(SIMD3<UInt32>(1, 2, 3), offset: 0)
        XCTAssertEqual(integers.bytes, [1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0])
    }

    func testOffsetsMatchVertexAttributes() throws {
        // position (float32x3) at 0, 4 unused bytes, weight (float32) at 16, colour (unorm8x4)
        // at 20: stride 24.
        let stride = 24
        let attributes = [
            VertexAttribute(.position, format: .float32x3, offset: 0, shaderLocation: 0),
            VertexAttribute(.custom(id: 1), format: .float32, offset: 16, shaderLocation: 5),
            VertexAttribute(.color(), format: .unorm8x4, offset: 20, shaderLocation: 3),
        ]
        for attribute in attributes {
            XCTAssertLessThanOrEqual(attribute.offset + attribute.format.byteSize, stride)
        }
        let positions: [SIMD3<Float>] = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        var vertices = PackedBytes(count: positions.count, stride: stride)
        for (index, position) in positions.enumerated() {
            vertices.write(position, element: index, offset: attributes[0].offset)
            vertices.write(Float(index) * 0.5, element: index, offset: attributes[1].offset)
            vertices.write(UInt32(0xFF00_00FF), element: index, offset: attributes[2].offset)
        }
        XCTAssertEqual(vertices.bytes.count, positions.count * stride)
        for (index, position) in positions.enumerated() {
            let base = index * stride
            XCTAssertEqual(vertices.byteRange(element: index, offset: attributes[1].offset,
                                              size: 4),
                           (base + 16)..<(base + 20))
            let read = vertices.bytes.withUnsafeBytes { raw in
                (raw.loadUnaligned(fromByteOffset: base, as: Float.self),
                 raw.loadUnaligned(fromByteOffset: base + 4, as: Float.self),
                 raw.loadUnaligned(fromByteOffset: base + 8, as: Float.self),
                 raw.loadUnaligned(fromByteOffset: base + 16, as: Float.self))
            }
            XCTAssertEqual(SIMD3(read.0, read.1, read.2), position)
            XCTAssertEqual(read.3, Float(index) * 0.5)
            XCTAssertEqual(Array(vertices.bytes[(base + 12)..<(base + 16)]), [0, 0, 0, 0],
                           "the unused bytes of vertex \(index)")
            XCTAssertEqual(Array(vertices.bytes[(base + 20)..<(base + 24)]), [0xFF, 0, 0, 0xFF],
                           "colour of vertex \(index)")
        }

        // The engine takes the packed vertices with that stride and layout.
        let engine = try Engine()
        let mesh = try engine.makeMesh(packed: vertices, attributes: attributes,
                                       indices: .uint16([0, 1, 2]), usage: .dynamic)
        var replacement = PackedBytes(count: 1, stride: stride)
        replacement.write(SIMD3<Float>(2, 0, 0), offset: 0)
        try engine.updateVertices(of: mesh, startingAt: 1, packed: replacement)
        // A packer with another stride is not a whole number of this mesh's vertices.
        assertEngineError(.invalidArgument) {
            try engine.updateVertices(of: mesh, packed: PackedBytes(count: 1, stride: 20))
        }
        try engine.destroy(mesh)
    }

    func testInternalPaddingStaysZeroWithPacker() throws {
        // WGSL `struct { position: vec3<f32>, color: vec4<f32> }`: color is 16-aligned, so bytes
        // 12..<16 are padding; the struct is 32 bytes.
        var elements = PackedBytes(count: 2, stride: 32)
        for index in 0..<2 {
            elements.write(SIMD3<Float>(repeating: 1), element: index, offset: 0)
            elements.write(SIMD4<Float>(1, 0, 0, 1), element: index, offset: 16)
        }
        for index in 0..<2 {
            let base = index * 32
            XCTAssertEqual(Array(elements.bytes[(base + 12)..<(base + 16)]), [0, 0, 0, 0])
        }
        XCTAssertEqual(elements.data, Data(elements.bytes))

        let engine = try Engine()
        let buffer = try engine.makeStorageBuffer(packed: elements)
        var first = PackedBytes(count: 1, stride: 32)
        first.write(SIMD4<Float>(0, 1, 0, 1), offset: 16)
        try engine.updateStorageBuffer(buffer, offset: 32, packed: first)
        try engine.destroy(buffer)

        // A uniform block (one element) for a custom material.
        var block = PackedBytes(size: 16)
        block.write(SIMD4<Float>(1, 1, 1, 1), offset: 0)
        let shader = try engine.makeShader(wgsl: testShaderSource, name: "packed")
        let data = try engine.makeStorageBuffer([SIMD4<Float>(1, 1, 1, 1)])
        let material = try engine.makeMaterial(
            .custom(shader: shader, parameters: block.data, buffers: [data]))
        try engine.setParameters(block.data, of: material)
        try engine.destroy(material)
    }

    func testIntegersMatricesAndLittleEndian() {
        var packed = PackedBytes(size: 72)
        packed.write(UInt16(0x0102), offset: 0)
        packed.write(Int32(-2), offset: 4)
        XCTAssertEqual(Array(packed.bytes[0..<8]), [0x02, 0x01, 0, 0, 0xFE, 0xFF, 0xFF, 0xFF])
        let matrix = simd_float4x4(columns: ([1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12],
                                             [13, 14, 15, 16]))
        packed.write(matrix, offset: 8)
        let floats = packed.bytes[8..<72].withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        XCTAssertEqual(floats, (1...16).map(Float.init), "column-major")
    }

    // Writes that do not fit trap; `byteRange` is the check they make.
    func testOutOfRangeWritesAreRejected() {
        let packed = PackedBytes(count: 2, stride: 16)
        XCTAssertEqual(packed.byteRange(element: 1, offset: 4, size: 12), 20..<32)
        XCTAssertEqual(packed.byteRange(element: 0, offset: 16, size: 0), 16..<16)
        XCTAssertNil(packed.byteRange(element: -1, offset: 0, size: 4), "negative element")
        XCTAssertNil(packed.byteRange(element: 2, offset: 0, size: 4), "element past the end")
        XCTAssertNil(packed.byteRange(element: 0, offset: -4, size: 4), "negative offset")
        XCTAssertNil(packed.byteRange(element: 0, offset: 8, size: 12), "field past the stride")
        XCTAssertNil(packed.byteRange(element: 0, offset: 20, size: 0), "offset past the stride")
        XCTAssertNil(packed.byteRange(element: 0, offset: 4, size: Int.max), "huge field")
        XCTAssertNil(packed.byteRange(element: 0, offset: Int.max, size: 4), "huge offset")
        XCTAssertNil(packed.byteRange(element: 0, offset: 0, size: -1), "negative size")
        XCTAssertEqual(PackedBytes(count: 0, stride: 4).bytes, [])
    }
}
