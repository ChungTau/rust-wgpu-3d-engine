import WGPU3DEngineFFI
import XCTest
@testable import WGPU3DEngine

@MainActor
final class PostProcessingTests: XCTestCase {
    private final class WakeProbe: TickTarget {
        var requests = 0

        func sceneNeedsTick() { requests += 1 }
        func setNeedsTick() {}
    }

    func testPostSettingsUsePresenceAndVersionedStorage() {
        let defaults = PostProcessingSettings()
        let absent = defaults.cValue
        XCTAssertEqual(absent.size, UInt32(MemoryLayout<W3DPostSettings>.size))
        XCTAssertEqual(absent.version, W3D_MOBILE_STRUCT_VERSION)
        XCTAssertEqual(absent.flags, 0)
        XCTAssertEqual(absent.reserved, 0)
        XCTAssertEqual(absent.bloom_radius, 0)
        XCTAssertEqual(absent.bloom_intensity, 0)
        XCTAssertEqual(absent.bloom_knee, 0)
        XCTAssertEqual(absent.bloom_threshold, 0)
        XCTAssertEqual(absent.bloom_max_levels, 7)
        XCTAssertEqual(absent.exposure, 1)
        XCTAssertEqual(absent.ssao_resolution, W3D_POST_SSAO_FULL)
        XCTAssertEqual(PostProcessingSettings(absent), defaults)

        let settings = PostProcessingSettings(ambientOcclusionResolution: .half, bloomMaxLevels: 2,
                                              bloom: BloomSettings(intensity: 0, threshold: 2, knee: 0.3,
                                                                   radius: 1.25), exposure: 0)
        let present = settings.cValue
        XCTAssertEqual(present.flags, W3D_POST_SETTINGS_BLOOM)
        XCTAssertEqual(present.ssao_resolution, W3D_POST_SSAO_HALF)
        XCTAssertEqual(PostProcessingSettings(present), settings)

        var unrecognized = present
        unrecognized.ssao_resolution = 9
        XCTAssertEqual(PostProcessingSettings(unrecognized).ambientOcclusionResolution, .unknown(9))
    }

    func testSnapshotKeepsProfileAndRecordedWorkAtTheSameRevision() throws {
        var raw = W3DPostDiagnostics()
        XCTAssertNil(PostDiagnostics(raw))
        raw.profile.requested = RendererProfile().cValue
        raw.profile.flags = W3D_PROFILE_REPORT_AVAILABLE | W3D_PROFILE_REPORT_FRAME
        raw.profile.requested_revision = 4
        raw.profile.applied_revision = 4
        raw.profile.frame_stage = W3D_PROFILE_FRAME_ADMITTED
        raw.flags = W3D_POST_REPORT_REQUESTED | W3D_POST_REPORT_AO | W3D_POST_REPORT_BLOOM
        raw.requested_post = PostProcessingSettings(ambientOcclusionResolution: .half, exposure: 0.5).cValue
        raw.configured_exposure = 0.5
        raw.ao_resolution = W3D_POST_SSAO_HALF
        raw.ao_depth_extent = (97, 65)
        raw.ao_raw_extent = (49, 33)
        raw.ao_output_extent = (97, 65)
        raw.bloom_base_extent = (48, 32)
        raw.bloom_levels = 2

        let report = try XCTUnwrap(PostDiagnostics(raw))
        XCTAssertEqual(report.profile.appliedRevision, 4)
        XCTAssertEqual(report.profile.frame?.stage, .admitted)
        XCTAssertEqual(report.frame?.configuredExposure, 0.5)
        XCTAssertEqual(report.frame?.ambientOcclusion?.resolution, .half)
        XCTAssertEqual(report.frame?.ambientOcclusion?.depthExtent, SIMD2(97, 65))
        XCTAssertEqual(report.frame?.ambientOcclusion?.rawExtent, SIMD2(49, 33))
        XCTAssertEqual(report.frame?.ambientOcclusion?.outputExtent, SIMD2(97, 65))
        XCTAssertEqual(report.frame?.bloom?.baseExtent, SIMD2(48, 32))
        XCTAssertEqual(report.frame?.bloom?.levels, 2)

        raw.flags = W3D_POST_REPORT_REQUESTED
        XCTAssertNil(PostDiagnostics(raw)?.frame?.ambientOcclusion)
        XCTAssertNil(PostDiagnostics(raw)?.frame?.bloom)
        XCTAssertEqual(PostDiagnostics(raw)?.frame?.configuredExposure, 0.5)

        raw.profile.applied_revision = 3
        raw.profile.flags |= W3D_PROFILE_REPORT_PENDING
        XCTAssertNotNil(PostDiagnostics(raw)?.requested)
        XCTAssertNil(PostDiagnostics(raw)?.frame)
        raw.profile.flags &= ~W3D_PROFILE_REPORT_PENDING
        raw.profile.refusal = W3D_PROFILE_REFUSAL_GPU_RETIREMENT
        XCTAssertEqual(PostDiagnostics(raw)?.profile.refusal, .gpuRetirement)
        XCTAssertNil(PostDiagnostics(raw)?.frame)
    }

    func testPostRequestHasOneRevisionAndWakesOnlyOnSuccess() throws {
        let engine = try Engine()
        let probe = WakeProbe()
        engine.addTickTarget(probe)
        XCTAssertNil(engine.postDiagnostics)

        var post = PostProcessingSettings(ambientOcclusionResolution: .half, bloomMaxLevels: 2,
                                          bloom: BloomSettings(), exposure: 0.75)
        let revision = try engine.setRendererProfile(RendererProfile(), post: post)
        XCTAssertEqual(probe.requests, 1)
        let report = try XCTUnwrap(engine.postDiagnostics)
        XCTAssertEqual(report.profile.requestedRevision, revision)
        XCTAssertEqual(report.requested, post)
        XCTAssertTrue(report.profile.isPending)
        XCTAssertNil(report.frame)

        post.bloomMaxLevels = 0
        assertEngineError(.invalidArgument) { try engine.setRendererProfile(RendererProfile(), post: post) }
        post.bloomMaxLevels = 2
        post.exposure = .nan
        assertEngineError(.invalidArgument) { try engine.setRendererProfile(RendererProfile(), post: post) }
        XCTAssertEqual(probe.requests, 1)
        XCTAssertEqual(engine.postDiagnostics?.profile.requestedRevision, revision)
        XCTAssertEqual(engine.postDiagnostics?.requested, report.requested)

        let restored = try engine.setRendererProfile(RendererProfile())
        XCTAssertEqual(restored, revision + 1)
        XCTAssertEqual(probe.requests, 2)
        XCTAssertNil(engine.postDiagnostics?.requested)
    }
}
