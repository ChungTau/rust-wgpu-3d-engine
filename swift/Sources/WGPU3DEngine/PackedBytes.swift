import Foundation
import simd

// Raw inputs and initialized bytes.
//
// The library reads every byte of a buffer it is given (vertices, storage buffers, material
// parameters, immediate data), padding included, so every one of those bytes must be
// initialized. A Swift value's padding is not guaranteed to be: neither the bytes after the last
// field (tail padding) nor the gaps between fields (internal padding, including the fourth lane
// of a `SIMD3`).
//
// `PackedBytes` is the safe way to build such a buffer: it starts zero-filled and writes only the
// declared fields at explicit offsets. The generic overloads that take arrays of trivial values
// (`makeMesh(vertices:attributes:...)`, `makeStorageBuffer(_:)` and so on) are an expert API:
// they zero the tail padding of every element, but copy the rest of each value as it is in
// memory.

/// A zero-filled array of fixed-size elements, each written field by field at explicit byte
/// offsets: vertices in an interleaved layout, storage buffer elements, a uniform or immediate
/// block.
///
/// Every byte that no `write` call sets stays zero, so every byte handed to the engine is
/// initialized. A `SIMD3` is written as its three scalars (12 bytes for `SIMD3<Float>`), never
/// as the 16 bytes of its in-memory representation. Values are stored little-endian, as the GPU
/// reads them.
///
/// ```swift
/// // position (float32x3) at 0, uv (float32x2) at 12: stride 20.
/// var vertices = PackedBytes(count: 3, stride: 20)
/// for (i, vertex) in triangle.enumerated() {
///     vertices.write(vertex.position, element: i, offset: 0)
///     vertices.write(vertex.uv, element: i, offset: 12)
/// }
/// let mesh = try engine.makeMesh(packed: vertices, attributes: [
///     VertexAttribute(.position, format: .float32x3, offset: 0, shaderLocation: 0),
///     VertexAttribute(.texcoord(), format: .float32x2, offset: 12, shaderLocation: 2),
/// ])
/// ```
///
/// A write outside the buffer (a negative or too large element, or a field that does not fit in
/// `stride` bytes at `offset`) is a programming error and traps.
public struct PackedBytes: Equatable, Hashable, Sendable {
    /// Number of elements.
    public let count: Int
    /// Bytes per element.
    public let stride: Int
    /// All bytes: `count * stride`, element `i` at `i * stride`.
    public private(set) var bytes: [UInt8]

    /// `count` zero-filled elements of `stride` bytes each. `count` must not be negative,
    /// `stride` must be positive, and `count * stride` must not overflow.
    public init(count: Int, stride: Int) {
        precondition(count >= 0, "the element count must not be negative, got \(count)")
        precondition(stride > 0, "the stride must be positive, got \(stride)")
        let (total, overflow) = count.multipliedReportingOverflow(by: stride)
        precondition(!overflow, "\(count) elements of \(stride) bytes do not fit in memory")
        self.count = count
        self.stride = stride
        bytes = [UInt8](repeating: 0, count: total)
    }

    /// One zero-filled element of `size` bytes: a uniform block or an immediate block.
    public init(size: Int) {
        self.init(count: 1, stride: size)
    }

    /// The bytes as `Data`.
    public var data: Data { Data(bytes) }

    /// Calls `body` with the bytes.
    public func withUnsafeBytes<R>(_ body: (UnsafeRawBufferPointer) throws -> R) rethrows -> R {
        try bytes.withUnsafeBytes(body)
    }

    // MARK: Writing

    /// Writes an integer (`size` bytes, little-endian) into element `element` at byte `offset`.
    public mutating func write<Value: FixedWidthInteger>(_ value: Value, element: Int = 0,
                                                         offset: Int) {
        let start = checkedStart(element: element, offset: offset,
                                 size: MemoryLayout<Value>.size)
        store(value, at: start)
    }

    /// Writes a `Float` (4 bytes, little-endian) into element `element` at byte `offset`.
    public mutating func write(_ value: Float, element: Int = 0, offset: Int) {
        write(value.bitPattern, element: element, offset: offset)
    }

    /// Writes the scalars of a float vector one after another (4 bytes each) into element
    /// `element` at byte `offset`. A `SIMD3<Float>` takes 12 bytes; the bytes after it are left
    /// as they are.
    public mutating func write<Vector: SIMD>(_ vector: Vector, element: Int = 0, offset: Int)
        where Vector.Scalar == Float {
        let size = MemoryLayout<Float>.size
        let start = checkedStart(element: element, offset: offset,
                                 size: vector.scalarCount * size)
        for lane in vector.indices {
            store(vector[lane].bitPattern, at: start + lane * size)
        }
    }

    /// Writes the scalars of an integer vector one after another (little-endian) into element
    /// `element` at byte `offset`. A `SIMD3<UInt32>` takes 12 bytes.
    public mutating func write<Vector: SIMD>(_ vector: Vector, element: Int = 0, offset: Int)
        where Vector.Scalar: FixedWidthInteger {
        let size = MemoryLayout<Vector.Scalar>.size
        let start = checkedStart(element: element, offset: offset,
                                 size: vector.scalarCount * size)
        for lane in vector.indices {
            store(vector[lane], at: start + lane * size)
        }
    }

    /// Writes a 4x4 matrix as 16 floats in column-major order (64 bytes, WGSL `mat4x4<f32>`)
    /// into element `element` at byte `offset`.
    public mutating func write(_ matrix: simd_float4x4, element: Int = 0, offset: Int) {
        let start = checkedStart(element: element, offset: offset, size: 64)
        for column in 0..<4 {
            for row in 0..<4 {
                store(matrix[column][row].bitPattern, at: start + (column * 4 + row) * 4)
            }
        }
    }

    /// The bytes a write of `size` bytes into element `element` at byte `offset` covers, or nil
    /// if it does not fit inside that element (writes trap then).
    public func byteRange(element: Int, offset: Int, size: Int) -> Range<Int>? {
        guard element >= 0, element < count, offset >= 0, size >= 0, offset <= stride,
              size <= stride - offset
        else { return nil }
        let start = element * stride + offset
        return start..<(start + size)
    }

    private func checkedStart(element: Int, offset: Int, size: Int) -> Int {
        guard let range = byteRange(element: element, offset: offset, size: size) else {
            preconditionFailure(
                "a \(size)-byte write at offset \(offset) of element \(element) does not fit in "
                    + "\(count) elements of \(stride) bytes")
        }
        return range.lowerBound
    }

    private mutating func store<Value: FixedWidthInteger>(_ value: Value, at start: Int) {
        var little = value.littleEndian
        Swift.withUnsafeBytes(of: &little) { source in
            for (index, byte) in source.enumerated() {
                bytes[start + index] = byte
            }
        }
    }
}

// MARK: Generic trivial values (expert API)

/// Calls `body` with the bytes of `elements`, each element's tail padding (the bytes from
/// `MemoryLayout<Element>.size` to its stride) set to zero. Without tail padding the array's own
/// storage is passed; otherwise the elements are copied into a zero-filled buffer.
///
/// Internal padding (gaps between fields, the fourth lane of a `SIMD3`) is copied as it is: it is
/// the caller's to avoid, which is why the generic overloads are an expert API.
func withInitializedBytes<Element, R>(
    of elements: [Element], _ body: (UnsafeRawBufferPointer) throws -> R
) rethrows -> R {
    precondition(_isPOD(Element.self), "\(Element.self) must be a trivial type")
    let size = MemoryLayout<Element>.size
    let stride = MemoryLayout<Element>.stride
    guard size != stride else {
        return try elements.withUnsafeBytes(body)
    }
    var packed = [UInt8](repeating: 0, count: stride * elements.count)
    packed.withUnsafeMutableBytes { target in
        elements.withUnsafeBytes { source in
            for start in Swift.stride(from: 0, to: source.count, by: stride) {
                let field = start..<(start + size)
                UnsafeMutableRawBufferPointer(rebasing: target[field])
                    .copyMemory(from: UnsafeRawBufferPointer(rebasing: source[field]))
            }
        }
    }
    return try packed.withUnsafeBytes(body)
}
