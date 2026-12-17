import CoreGraphics
import Foundation
import simd
import WGPU3DEngineFFI
import XCTest
@testable import WGPU3DEngine

final class TypesTests: XCTestCase {
    func testStatusCodesMirrorTheHeader() {
        let pairs: [(W3DStatus, EngineError.Code)] = [
            (W3D_STATUS_INVALID_HANDLE, .invalidHandle),
            (W3D_STATUS_INVALID_ARGUMENT, .invalidArgument),
            (W3D_STATUS_WRONG_THREAD, .wrongThread),
            (W3D_STATUS_UNSUPPORTED, .unsupported),
            (W3D_STATUS_REFUSED, .refused),
            (W3D_STATUS_SHADER_ERROR, .shaderError),
            (W3D_STATUS_INVALID_DATA, .invalidData),
            (W3D_STATUS_PANIC, .panic),
            (W3D_STATUS_INTERNAL, .internal),
        ]
        for (status, code) in pairs {
            XCTAssertEqual(EngineError.Code(status: status), code)
        }
        XCTAssertEqual(EngineError.Code(status: W3DStatus(rawValue: 1234)), .internal)
    }

    func testLifecycleEnumsMirrorTheHeader() {
        XCTAssertEqual(SurfaceState(cValue: W3D_SURFACE_STATE_RUNNING.rawValue), .running)
        XCTAssertEqual(SurfaceState(cValue: W3D_SURFACE_STATE_RETAINED.rawValue), .retained)
        XCTAssertEqual(SurfaceState(cValue: 99), .none)
        XCTAssertEqual(Halt(cValue: W3D_HALT_NONE.rawValue), .none)
        XCTAssertEqual(Halt(cValue: W3D_HALT_POISONED.rawValue), .poisoned)
        XCTAssertEqual(Halt(cValue: 99), .failed)
        XCTAssertLessThan(Halt.quarantined, Halt.retained)
        XCTAssertEqual(Refusal(cValue: W3D_REFUSAL_UNSETTLED.rawValue), .unsettled)
        XCTAssertEqual(Refusal(cValue: W3D_REFUSAL_SURFACE_RETRY.rawValue), .surfaceRetry)
        XCTAssertEqual(RetireResult(cValue: W3D_DESTROY_RETIRED_WITH_ERROR.rawValue),
                       .retiredWithError)
        XCTAssertEqual(EpochCloseReason(diagnosticsValue: 0), nil)
        XCTAssertEqual(EpochCloseReason(diagnosticsValue: 2), .background)
        XCTAssertEqual(EpochCloseReason(diagnosticsValue: 3), .detach)
        XCTAssertEqual(RenderMode.onDemand.cValue, W3D_RENDER_MODE_ON_DEMAND)
        XCTAssertEqual(HostConfiguration().renderMode, .onDemand, "the default from the next release (was .continuous up to 0.1.x)")
        XCTAssertEqual(MeshUsage.dynamic.cValue, W3D_MESH_USAGE_DYNAMIC)
        XCTAssertEqual(VertexFormat.float16x4.rawValue, W3D_VERTEX_FORMAT_FLOAT16X4.rawValue)
        XCTAssertEqual(Topology.triangleStrip.rawValue, W3D_TOPOLOGY_TRIANGLE_STRIP.rawValue)
        XCTAssertEqual(CullMode.front.rawValue, W3D_CULL_MODE_FRONT.rawValue)
        XCTAssertEqual(BlendMode.additive.rawValue, W3D_BLEND_MODE_ADDITIVE.rawValue)
        XCTAssertEqual(AddressMode.mirrorRepeat.rawValue, W3D_ADDRESS_MODE_MIRROR_REPEAT.rawValue)
        XCTAssertEqual(TextureFilter.nearest.rawValue, W3D_FILTER_NEAREST.rawValue)
    }

    func testStructLayoutsMatchTheHeader() {
        XCTAssertEqual(MemoryLayout<W3DStandardVertex>.size, 48)
        XCTAssertEqual(MemoryLayout<W3DInstance>.size, 80)
        XCTAssertEqual(MemoryLayout<W3DVertexAttribute>.size, 20)
        XCTAssertEqual(MemoryLayout<W3DLodLevel>.size, 16)
        XCTAssertEqual(MemoryLayout<W3DRenderStats>.size, 64)
        XCTAssertEqual(MemoryLayout<W3DLightDesc>.size, 72)
        XCTAssertEqual(MemoryLayout<W3DRenderFeatureReport>.size, 104)
        XCTAssertEqual(MemoryLayout<W3DRenderFeatureReport>.alignment, 8)
        XCTAssertEqual(MemoryLayout<W3DRenderFeatureReport>.offset(of: \.status), 24)
        XCTAssertEqual(MemoryLayout<W3DRenderFeatureReport>.offset(of: \.tone_mapping), 72)
        let instance = Instance(transform: simd_float4x4(diagonal: [1, 2, 3, 4]), tint: [5, 6, 7, 8])
            .cValue
        XCTAssertEqual(instance.transform.0, 1)
        XCTAssertEqual(instance.transform.5, 2)
        XCTAssertEqual(instance.transform.15, 4)
        XCTAssertEqual(instance.tint.3, 8)
    }

    func testHostStatusConvertsStartupMarksToOptionalSeconds() {
        let empty = HostStatus(W3DHostStatus())
        XCTAssertNil(empty.startupOpened)
        XCTAssertNil(empty.startupDevice)
        XCTAssertNil(empty.startupPresented)
        XCTAssertNil(HostStatus.unavailable.startupOpened)
        XCTAssertNil(HostStatus.unavailable.startupDevice)
        XCTAssertNil(HostStatus.unavailable.startupPresented)

        var raw = W3DHostStatus()
        raw.startup_opened_ms = 1
        let opening = HostStatus(raw)
        XCTAssertEqual(opening.startupOpened, 0.001)
        XCTAssertNil(opening.startupDevice)
        XCTAssertNil(opening.startupPresented)

        raw.startup_device_ms = 1234
        raw.startup_presented_ms = .max
        let status = HostStatus(raw)
        XCTAssertEqual(status.startupOpened, 0.001)
        XCTAssertEqual(status.startupDevice, 1.234)
        XCTAssertEqual(status.startupPresented, 65.535)
    }

    func testHostStatusStartupMarksRoundTripAndDecodeFromLegacyJSON() throws {
        var raw = W3DHostStatus()
        raw.startup_opened_ms = 27
        raw.startup_device_ms = 63
        raw.startup_presented_ms = 198
        let status = HostStatus(raw)
        let decoder = JSONDecoder()
        XCTAssertEqual(try decoder.decode(HostStatus.self, from: Data(status.jsonString.utf8)), status)

        let legacy = Data("""
            {"surface":42,"presented":12,"lastPresentNanoseconds":15000,
             "state":"running","halt":"none","live":true,"drawableUnavailable":false}
            """.utf8)
        let decoded = try decoder.decode(HostStatus.self, from: legacy)
        XCTAssertEqual(decoded.surface?.rawValue, 42)
        XCTAssertEqual(decoded.presented, 12)
        XCTAssertEqual(decoded.state, .running)
        XCTAssertNil(decoded.startupOpened)
        XCTAssertNil(decoded.startupDevice)
        XCTAssertNil(decoded.startupPresented)
    }

    func testRenderFeatureStatusesMirrorTheHeader() {
        let pairs: [(W3DFeatureStatus, RenderFeatureStatus)] = [
            (W3D_FEATURE_STATUS_OFF, .off),
            (W3D_FEATURE_STATUS_ON, .on),
            (W3D_FEATURE_STATUS_IMPLIED, .implied),
            (W3D_FEATURE_STATUS_UNSUPPORTED_BUILD, .unsupportedBuild),
            (W3D_FEATURE_STATUS_UNSUPPORTED_DEVICE, .unsupportedDevice),
            (W3D_FEATURE_STATUS_NO_DEPTH_BUFFER, .noDepthBuffer),
            (W3D_FEATURE_STATUS_OVERRIDDEN, .overridden),
            (W3D_FEATURE_STATUS_MISSING_PREREQUISITE, .missingPrerequisite),
        ]
        for (status, swift) in pairs {
            XCTAssertEqual(swift.rawValue, status.rawValue)
            XCTAssertEqual(RenderFeatureStatus(code: status.rawValue), swift)
            XCTAssertEqual(swift.isEffective, swift == .on || swift == .implied)
        }
        // A reason a later library adds reads as requested, not in effect (the header's
        // wording), not as off (not requested), and keeps its value.
        let later = RenderFeatureStatus(code: 99)
        XCTAssertEqual(later, .unknown(99))
        XCTAssertNotEqual(later, .off)
        XCTAssertFalse(later.isEffective)
        XCTAssertTrue(later.isRefused)
        XCTAssertEqual(later.rawValue, 99)
        XCTAssertEqual(RenderFeatureStatus(rawValue: 99), later)
        XCTAssertFalse(RenderFeatureStatus.off.isRefused)
        XCTAssertFalse(RenderFeatureStatus.implied.isRefused)
        XCTAssertTrue(RenderFeatureStatus.noDepthBuffer.isRefused)
    }

    func testAFeatureReportMapsFieldForField() {
        var report = W3DRenderFeatureReport()
        report.frame = 12
        report.requested = 2 | 8
        report.resolved = 2 | 8
        report.effective = 1 | 2
        report.pending = 0
        report.status = (W3D_FEATURE_STATUS_IMPLIED.rawValue, W3D_FEATURE_STATUS_ON.rawValue,
                         W3D_FEATURE_STATUS_OFF.rawValue,
                         W3D_FEATURE_STATUS_UNSUPPORTED_DEVICE.rawValue, 0, 0, 0, 0)
        report.requested_sample_count = 4
        report.sample_count = 2
        report.ambient_occlusion = W3D_FEATURE_STATUS_ON.rawValue
        let features = EffectiveRenderFeatures(report)
        XCTAssertEqual(features.requested, [.occlusionCulling, .orderIndependentTransparency])
        XCTAssertEqual(features.resolved, features.requested)
        XCTAssertEqual(features.effective, [.depthPrepass, .occlusionCulling])
        XCTAssertFalse(features.isPending)
        XCTAssertEqual(features.frame, 12)
        XCTAssertEqual(features.status(of: .depthPrepass), .implied)
        XCTAssertEqual(features.status(of: .occlusionCulling), .on)
        XCTAssertEqual(features.status(of: .tiledLighting), .off)
        XCTAssertEqual(features.status(of: .orderIndependentTransparency), .unsupportedDevice)
        XCTAssertEqual(features.status(of: [.depthPrepass, .tiledLighting]), .off, "not one")
        XCTAssertEqual(features.ambientOcclusion, .on)
        XCTAssertEqual(features.bloom, .off)
        XCTAssertEqual(features.toneMapping, .off)
        XCTAssertEqual(features.requestedSampleCount, 4)
        XCTAssertEqual(features.sampleCount, 2)
        XCTAssertTrue(features.isSampleCountLowered)
        XCTAssertTrue(EffectiveRenderFeatures.pending.isPending)
        XCTAssertEqual(EffectiveRenderFeatures.pending.effective, [])
        XCTAssertFalse(EffectiveRenderFeatures.pending.isSampleCountLowered)
    }

    func testUploadBudgetRoundsUpAndClampsToTheCField() {
        XCTAssertNil(EngineConfiguration().uploadBudget)
        XCTAssertEqual(EngineConfiguration().cValue.upload_budget_16mib, 0)

        let unit = 16 * 1_024 * 1_024
        let cases: [(Int?, UInt8)] = [
            (nil, 0), (.min, 0), (-1, 0), (0, 0), (1, 1),
            (unit - 1, 1), (unit, 1), (unit + 1, 2),
            (254 * unit + 1, 255), (255 * unit, 255), (255 * unit + 1, 255), (.max, 255),
        ]
        for (bytes, expected) in cases {
            let config = EngineConfiguration(uploadBudget: bytes)
            XCTAssertEqual(config.uploadBudget, bytes)
            XCTAssertEqual(config.cValue.upload_budget_16mib, expected, "bytes: \(String(describing: bytes))")
        }
    }

    func testRenderStatsTimingsAndUploadsRoundTripThroughJSON() throws {
        var raw = W3DRenderStats()
        raw.prepass_draw_calls = 3
        raw.frame_cpu_p50_us = 101
        raw.frame_cpu_p95_us = 202
        raw.frame_gpu_p50_us = 303
        raw.frame_gpu_p95_us = 404
        raw.upload_peak_kib = 505
        raw.deferred_kib = 606
        raw.deferred_peak_kib = 707
        let stats = RenderStats(raw)
        XCTAssertEqual(stats.frameCPUMicrosecondsP50, 101)
        XCTAssertEqual(stats.frameCPUMicrosecondsP95, 202)
        XCTAssertEqual(stats.frameGPUMicrosecondsP50, 303)
        XCTAssertEqual(stats.frameGPUMicrosecondsP95, 404)
        XCTAssertEqual(stats.uploadPeakKiB, 505)
        XCTAssertEqual(stats.deferredKiB, 606)
        XCTAssertEqual(stats.deferredPeakKiB, 707)

        let data = Data(stats.jsonString.utf8)
        XCTAssertEqual(try JSONDecoder().decode(RenderStats.self, from: data), stats)
        var fields = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let timings = [
            "frameCPUMicrosecondsP50": 101, "frameCPUMicrosecondsP95": 202,
            "frameGPUMicrosecondsP50": 303, "frameGPUMicrosecondsP95": 404,
        ]
        let uploads = ["uploadPeakKiB": 505, "deferredKiB": 606, "deferredPeakKiB": 707]
        let zeroData = Data(RenderStats.zero.jsonString.utf8)
        let zeroFields = try XCTUnwrap(JSONSerialization.jsonObject(with: zeroData) as? [String: Any])
        for (key, value) in timings {
            XCTAssertEqual(fields.removeValue(forKey: key) as? Int, value, key)
            XCTAssertEqual(zeroFields[key] as? Int, 0, key)
        }

        for (key, value) in uploads {
            XCTAssertEqual(fields.removeValue(forKey: key) as? Int, value, key)
            XCTAssertEqual(zeroFields[key] as? Int, 0, key)
        }

        let phaseOneFields = fields.merging(timings) { _, timing in timing }
        let phaseOneData = try JSONSerialization.data(withJSONObject: phaseOneFields)
        raw.upload_peak_kib = 0
        raw.deferred_kib = 0
        raw.deferred_peak_kib = 0
        XCTAssertEqual(try JSONDecoder().decode(RenderStats.self, from: phaseOneData),
                       RenderStats(raw))

        let legacyData = try JSONSerialization.data(withJSONObject: fields)
        raw.frame_cpu_p50_us = 0
        raw.frame_cpu_p95_us = 0
        raw.frame_gpu_p50_us = 0
        raw.frame_gpu_p95_us = 0
        let legacy = try JSONDecoder().decode(RenderStats.self, from: legacyData)
        XCTAssertEqual(legacy, RenderStats(raw))
        XCTAssertNotEqual(legacy, stats)
    }

    func testDiagnosticsRoundTripThroughJSON() throws {
        var diagnostics = Diagnostics.zero
        diagnostics.buffersCommitted = 42
        diagnostics.lastCloseReason = .background
        diagnostics.lastScheduledAfterBackground = true
        let json = diagnostics.jsonString
        XCTAssertFalse(json.contains("\n"))
        XCTAssertTrue(json.contains("\"buffersCommitted\":42"))
        let decoded = try JSONDecoder().decode(Diagnostics.self, from: Data(json.utf8))
        XCTAssertEqual(decoded, diagnostics)
        XCTAssertEqual(Diagnostics.zero.halt, .none)
    }

    func testImageConversionIsRGBA8TopToBottomStraightAlpha() throws {
        let image = try XCTUnwrap(makeImage(width: 3, height: 2))
        let pixels = try XCTUnwrap(rgba8Pixels(of: image))
        XCTAssertEqual(pixels.count, 3 * 2 * 4)
        let bytes = [UInt8](pixels)
        XCTAssertEqual(Array(bytes[0..<4]), [255, 0, 0, 255], "the first row is the top row")
        XCTAssertEqual(Array(bytes[12..<16]), [0, 0, 255, 255])

        // A half-transparent pixel keeps its straight colour.
        let translucent: [UInt8] = [200, 100, 50, 128]
        let provider = try XCTUnwrap(CGDataProvider(data: Data(translucent) as CFData))
        let space = try XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB))
        let single = try XCTUnwrap(CGImage(
            width: 1, height: 1, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 4,
            space: space, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
        let converted = [UInt8](try XCTUnwrap(rgba8Pixels(of: single)))
        XCTAssertEqual(converted[3], 128)
        for channel in 0..<3 {
            XCTAssertEqual(Int(converted[channel]), Int(translucent[channel]), accuracy: 2)
        }
    }

    func testMatrixFromTupleKeepsColumns() {
        let tuple: (Float, Float, Float, Float, Float, Float, Float, Float,
                    Float, Float, Float, Float, Float, Float, Float, Float) =
            (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
        let converted = matrix(tuple)
        for column in 0..<4 {
            for row in 0..<4 {
                XCTAssertEqual(converted[column][row], Float(column * 4 + row),
                               "column \(column), row \(row)")
            }
        }
    }

    func testPreludeComesFromTheLibrary() {
        let prelude = ShaderSource.prelude
        XCTAssertFalse(prelude.isEmpty)
        XCTAssertEqual(prelude.utf8.count, w3d_shader_prelude(nil, 0))
        XCTAssertEqual(prelude, readCString { w3d_shader_prelude($0, $1) })
        for declaration in ["var<uniform> frame: FrameGlobals", "struct InstanceInput",
                            "fn instance_model", "fn encode_output"] {
            XCTAssertTrue(prelude.contains(declaration), declaration)
        }
    }

    func testPrimitiveParameters() {
        XCTAssertEqual(Primitive.triangle.parameters, [])
        XCTAssertEqual(Primitive.torus(majorRadius: 2, minorRadius: 0.5, majorSegments: 48,
                                       minorSegments: 12).parameters, [2, 0.5, 48, 12])
        XCTAssertEqual(Primitive.box(width: 1, height: 2, depth: 3).cKind, W3D_PRIMITIVE_CUBOID)
    }
}
