import Foundation
import QuartzCore
import XCTest
@testable import WGPU3DEngine

/// A value written by one thread and read by another after a semaphore.
final class Box<Value>: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: Value

    init(_ value: Value) { stored = value }

    var value: Value {
        get { lock.lock(); defer { lock.unlock() }; return stored }
        set { lock.lock(); stored = newValue; lock.unlock() }
    }
}

/// Runs the main run loop in short slices, calling `body` before each slice, until `body`
/// returns true or `timeout` seconds pass. Returns whether `body` returned true.
@MainActor
@discardableResult
func pump(timeout: TimeInterval, slice: TimeInterval = 0.008,
          _ body: () throws -> Bool) rethrows -> Bool {
    let deadline = Date().addingTimeInterval(timeout)
    while Date() < deadline {
        if try body() { return true }
        RunLoop.current.run(until: Date().addingTimeInterval(slice))
    }
    return try body()
}

/// The repository root, found from this file's path; nil if the sources are not on disk.
func repositoryRoot(file: String = #filePath) -> URL? {
    var url = URL(fileURLWithPath: file)
    for _ in 0..<4 { url.deleteLastPathComponent() }
    let marker = url.appendingPathComponent("Package.swift")
    return FileManager.default.fileExists(atPath: marker.path) ? url : nil
}

/// Asserts that `body` throws an ``EngineError`` with `code` and a non-empty message.
@MainActor
func assertEngineError<T>(_ code: EngineError.Code, file: StaticString = #filePath,
                          line: UInt = #line, _ body: () throws -> T) {
    do {
        _ = try body()
        XCTFail("expected \(code), nothing was thrown", file: file, line: line)
    } catch let error as EngineError {
        XCTAssertEqual(error.code, code, "\(error)", file: file, line: line)
        XCTAssertFalse(error.message.isEmpty, "the error has no message", file: file, line: line)
    } catch {
        XCTFail("unexpected error \(error)", file: file, line: line)
    }
}

/// A minimal custom shader: position only, colour from the parameter block and from the first
/// storage buffer.
let testShaderSource = ShaderSource.prelude + """

struct Params {
    color: vec4<f32>,
};

@group(1) @binding(0) var<uniform> params: Params;
@group(2) @binding(0) var<storage, read> data: array<vec4<f32>>;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(5) weight: f32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) weight: f32,
};

@vertex
fn vs_main(vertex: VertexInput, instance: InstanceInput) -> VertexOutput {
    var out: VertexOutput;
    let world = instance_model(instance) * vec4<f32>(vertex.position, 1.0);
    out.clip_position = frame.view_proj * world;
    out.weight = vertex.weight;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return encode_output(params.color * data[0] * in.weight);
}
"""
