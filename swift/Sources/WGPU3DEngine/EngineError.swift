import WGPU3DEngineFFI

/// An error reported by the engine: the C ABI's status code and the library's description.
///
/// Every throwing method of ``Engine`` and ``EngineHost`` throws this type. The message comes
/// from `w3d_last_error_message` on the calling thread, read immediately after the failing call,
/// or is written by the Swift layer for problems it detects itself before calling the library.
public struct EngineError: Error, Equatable, Hashable, Sendable, CustomStringConvertible {
    /// The kind of failure, mirroring `W3DStatus`.
    public enum Code: UInt32, Sendable, CaseIterable, CustomStringConvertible {
        /// A handle is zero, stale, or belongs to another engine.
        case invalidHandle = 1
        /// A pointer is null, a size is inconsistent, or a value is out of range.
        case invalidArgument = 2
        /// Called from a thread other than the UI thread. Nothing was changed.
        case wrongThread = 3
        /// Not available on this platform or in this build.
        case unsupported = 4
        /// The request is valid but cannot be honoured now.
        case refused = 5
        /// WGSL source failed validation. The message has the diagnostic.
        case shaderError = 6
        /// Mesh, image or material data failed validation.
        case invalidData = 7
        /// A panic was caught at the boundary. The host is in a failed state.
        case panic = 8
        /// An unexpected internal failure, or a status code this package does not know.
        case `internal` = 9

        /// The code for a raw `W3DStatus` value other than `W3D_STATUS_OK`.
        init(status: W3DStatus) {
            self = Code(rawValue: status.rawValue) ?? .internal
        }

        public var description: String {
            switch self {
            case .invalidHandle: return "invalid handle"
            case .invalidArgument: return "invalid argument"
            case .wrongThread: return "wrong thread"
            case .unsupported: return "unsupported"
            case .refused: return "refused"
            case .shaderError: return "shader error"
            case .invalidData: return "invalid data"
            case .panic: return "panic"
            case .internal: return "internal error"
            }
        }
    }

    /// The kind of failure.
    public let code: Code
    /// The library's description of the failure. May be empty if the library gave none.
    public let message: String
    /// The raw `W3DStatus` value returned by the library (0 for errors raised by the Swift layer
    /// before any call).
    public let rawStatus: UInt32

    /// Creates an error. Used by the Swift layer for problems it detects before calling the
    /// library, and available to applications that wrap the engine further.
    public init(_ code: Code, _ message: String) {
        self.code = code
        self.message = message
        self.rawStatus = code.rawValue
    }

    /// The error for a failed call, with the calling thread's last error message.
    init(status: W3DStatus) {
        self.code = Code(status: status)
        self.rawStatus = status.rawValue
        self.message = EngineError.lastErrorMessage() ?? ""
    }

    public var description: String {
        message.isEmpty ? "\(code)" : "\(code): \(message)"
    }

    /// The calling thread's most recent failure description, if any. Any thread.
    static func lastErrorMessage() -> String? {
        readCString { buffer, capacity in w3d_last_error_message(buffer, capacity) }
    }
}

/// Throws the ``EngineError`` for `status` unless it is `W3D_STATUS_OK`.
@inline(__always)
func check(_ status: W3DStatus) throws {
    if status != W3D_STATUS_OK {
        throw EngineError(status: status)
    }
}

/// Reads a string through the library's `(buffer, capacity) -> full length` convention.
/// Returns nil when the length is 0.
func readCString(_ read: (UnsafeMutablePointer<CChar>?, Int) -> Int) -> String? {
    let length = read(nil, 0)
    guard length > 0 else { return nil }
    var buffer = [CChar](repeating: 0, count: length + 1)
    let written = buffer.withUnsafeMutableBufferPointer { read($0.baseAddress, $0.count) }
    guard written > 0 else { return nil }
    return decodeCString(buffer)
}

/// Decodes a NUL-terminated (or full) buffer as UTF-8, replacing invalid sequences.
func decodeCString(_ buffer: [CChar]) -> String {
    let bytes = buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
    return String(decoding: bytes, as: UTF8.self)
}
