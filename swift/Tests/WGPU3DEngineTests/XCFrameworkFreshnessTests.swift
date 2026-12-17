#if os(macOS)
import Foundation
import XCTest

/// Fails when the locally built `build/WGPU3DEngineFFI.xcframework` is older than the Rust
/// sources, so that a stale binary is reported by name instead of as unrelated test failures.
/// The check is `tools/build/check-xcframework.sh`, which compares the stamp that
/// `tools/build/build-xcframework.sh` writes beside the XCFramework with the sources, then
/// checks that every slice's library carries the same source fingerprint, so a slice linked
/// from another checkout's output is reported too.
///
/// Skipped where there is no local XCFramework (a release tag, whose binary is downloaded).
/// With `W3D_ALLOW_STALE_XCFRAMEWORK=1` a stale build is a skip instead of a failure, for work
/// that changes only Rust comments or Rust tests.
final class XCFrameworkFreshnessTests: XCTestCase {
    func testTheLocalXCFrameworkMatchesTheRustSources() throws {
        // swift/Tests/WGPU3DEngineTests/<this file> -> the repository root.
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let xcframework = root.appendingPathComponent("build/WGPU3DEngineFFI.xcframework")
        let script = root.appendingPathComponent("tools/build/check-xcframework.sh")
        guard FileManager.default.fileExists(atPath: xcframework.path) else {
            throw XCTSkip("No local \(xcframework.path); the binary target is downloaded.")
        }
        guard FileManager.default.fileExists(atPath: script.path) else {
            throw XCTSkip("No \(script.path) in this checkout.")
        }

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/bash")
        process.arguments = [script.path]
        process.currentDirectoryURL = root
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        try process.run()
        let output = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(),
                            as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        process.waitUntilExit()

        switch process.terminationStatus {
        case 0:
            break
        case 1:
            if ProcessInfo.processInfo.environment["W3D_ALLOW_STALE_XCFRAMEWORK"] == "1" {
                throw XCTSkip("W3D_ALLOW_STALE_XCFRAMEWORK=1: \(output)")
            }
            XCTFail(output)
        case 2:
            throw XCTSkip(output)
        default:
            XCTFail("tools/build/check-xcframework.sh exited with \(process.terminationStatus): "
                    + output)
        }
    }
}
#endif
