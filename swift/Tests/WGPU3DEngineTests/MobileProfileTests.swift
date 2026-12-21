import Foundation
import WGPU3DEngineFFI
import XCTest
@testable import WGPU3DEngine

@MainActor
final class MobileProfileTests: XCTestCase {
    func testProfileMapsBudgetPresenceAndTypedValuesToABI() throws {
        var profile = RendererProfile()
        profile.policy.sampleCount = 1
        profile.policy.depthFormat = .depth24PlusStencil8
        profile.policy.frustumCulling = false
        profile.policy.features = [.depthPrepass, .tiledLighting]
        profile.policy.toneMapping = .aces
        profile.lighting = .viewGPU
        profile.shadows.directionalMapSize = 512
        profile.shadows.localMapSize = 256
        profile.shadows.distance = 15
        profile.budget.sceneCPUBytes = 0
        profile.budget.rendererGPUBytes = 16_384
        profile.streaming.uploadBudget = 4096
        profile.streaming.deferredLimit = 0

        let raw = profile.cValue
        XCTAssertEqual(raw.size, UInt32(MemoryLayout<W3DRendererProfile>.size))
        XCTAssertEqual(raw.version, W3D_MOBILE_STRUCT_VERSION)
        XCTAssertEqual(raw.reserved, 0)
        XCTAssertEqual(raw.depth_format, W3D_PROFILE_DEPTH_DEPTH24_PLUS_STENCIL8)
        XCTAssertEqual(raw.tone_mapping, W3D_PROFILE_TONE_ACES)
        XCTAssertEqual(raw.forward_lighting, W3D_PROFILE_LIGHTING_VIEW_GPU)
        XCTAssertEqual(raw.budget_flags, W3D_PROFILE_BUDGET_SCENE_CPU | W3D_PROFILE_BUDGET_RENDERER_GPU)
        XCTAssertEqual(raw.streaming_flags, W3D_PROFILE_STREAM_UPLOAD_BUDGET | W3D_PROFILE_STREAM_DEFERRED_LIMIT)
        XCTAssertEqual(RendererProfile(raw), profile)

        var unknown = raw
        unknown.depth_format = UInt32.max
        XCTAssertNil(RendererProfile(unknown))
    }

    func testOnlyRevisionMatchedFramesProvideEffectiveObservations() throws {
        var raw = W3DRenderDiagnostics()
        XCTAssertNil(RenderDiagnostics(raw))
        raw.flags = W3D_PROFILE_REPORT_AVAILABLE | W3D_PROFILE_REPORT_FRAME | W3D_PROFILE_REPORT_PENDING
        raw.requested_revision = 9
        raw.applied_revision = 8
        raw.requested = RendererProfile().cValue
        raw.actual_presentation_ns = 123
        raw.frame_stage = W3D_PROFILE_FRAME_SUBMITTED
        raw.sample_count = 1
        raw.shadows.0.state = W3D_PROFILE_SHADOW_RECORDED
        raw.shadows.0.requested_size = 512
        raw.shadows.0.recorded_size = 512
        raw.shadows.0.draw_calls = 7

        let pending = try XCTUnwrap(RenderDiagnostics(raw))
        XCTAssertTrue(pending.isPending)
        XCTAssertEqual(pending.requestedRevision, 9)
        XCTAssertEqual(pending.appliedRevision, 8)
        XCTAssertNil(pending.frame)

        raw.flags &= ~W3D_PROFILE_REPORT_PENDING
        raw.applied_revision = 9
        let frame = try XCTUnwrap(RenderDiagnostics(raw)?.frame)
        XCTAssertEqual(frame.stage, .submitted)
        XCTAssertEqual(frame.sampleCount, 1)
        XCTAssertEqual(frame.directionalShadow.state, .recorded)
        XCTAssertEqual(frame.directionalShadow.drawCalls, 7)
        XCTAssertNil(frame.actualPresentationNanoseconds)
        XCTAssertNil(frame.features)
        XCTAssertNil(frame.lighting)
        XCTAssertFalse(frame.streamingAttached)

        raw.flags = W3D_PROFILE_REPORT_AVAILABLE | W3D_PROFILE_REPORT_BUDGET_VIOLATION
            | W3D_PROFILE_REPORT_BUDGET_CAP
        raw.refusal = W3D_PROFILE_REFUSAL_GPU_RETIREMENT
        raw.budget_limit = W3D_PROFILE_LIMIT_RENDERER_GPU
        let refusal = try XCTUnwrap(RenderDiagnostics(raw))
        XCTAssertEqual(refusal.refusal, .gpuRetirement)
        XCTAssertEqual(refusal.budgetViolation?.limit, .rendererGPU)
        XCTAssertEqual(refusal.budgetViolation?.cap, 0)
        XCTAssertNil(refusal.budgetViolation?.required)
        XCTAssertNil(refusal.frame)
    }

    func testTimedTickUsesSignedOffsetsAndRejectsUnrepresentableSamples() {
        let sample = DisplayLinkTiming(hostSample: 5, applicationSample: 10, timestamp: 9.99,
                                       targetTimestamp: 10.02, period: 0.03)
        let tick = CadenceTick(policy: CadencePolicy(.saver30, adaptation: .adaptive),
                               power: CadencePower(lowPower: true, thermal: .serious), timing: sample)
        let raw = tick.cValue
        XCTAssertEqual(raw.host_sample_ns, 5)
        XCTAssertEqual(raw.timestamp_offset_ns, -10_000_000)
        XCTAssertEqual(raw.target_offset_ns, 20_000_000)
        XCTAssertEqual(raw.period_ns, 30_000_000)
        XCTAssertEqual(raw.profile, W3D_CADENCE_PROFILE_SAVER_30)
        XCTAssertEqual(raw.adaptation, W3D_CADENCE_ADAPTATION_ADAPTIVE)
        XCTAssertEqual(raw.thermal, W3D_CADENCE_THERMAL_SERIOUS)
        XCTAssertEqual(raw.low_power, 1)

        for time: TimeInterval in [.nan, -.infinity, .greatestFiniteMagnitude] {
            let invalid = DisplayLinkTiming(hostSample: 5, applicationSample: 10, timestamp: time,
                                            targetTimestamp: 10.02, period: 0.03)
            XCTAssertEqual(invalid.periodNanoseconds, 0)
        }
        XCTAssertEqual(DisplayLinkTiming(hostSample: 5, applicationSample: 10, timestamp: 10,
                                         targetTimestamp: 11, period: -1).periodNanoseconds, 0)
    }

    func testCadenceRequestAndObservationAreIndependent() throws {
        var raw = W3DCadenceStatus()
        XCTAssertNil(CadenceStatus(raw))
        raw.flags = W3D_CADENCE_REPORT_AVAILABLE | W3D_CADENCE_REPORT_EFFECTIVE
        raw.surface = 56
        raw.requested_profile = W3D_CADENCE_PROFILE_BALANCED_60
        raw.effective_profile = W3D_CADENCE_PROFILE_SAVER_30
        raw.adaptation = W3D_CADENCE_ADAPTATION_ADAPTIVE
        raw.reason = W3D_CADENCE_REASON_LOW_POWER
        raw.low_power = 1
        raw.target_fps = 30
        raw.admitted = 10
        raw.submitted = 9
        raw.completed = 7
        raw.present_calls = 8
        raw.actual_presentation = 6
        let status = try XCTUnwrap(CadenceStatus(raw))
        XCTAssertEqual(status.surface?.rawValue, 56)
        XCTAssertEqual(status.effective?.requested, .balanced60)
        XCTAssertEqual(status.effective?.profile, .saver30)
        XCTAssertEqual(status.effective?.reason, .lowPower)
        XCTAssertEqual(status.effective?.targetFramesPerSecond, 30)
        XCTAssertEqual(status.admitted, 10)
        XCTAssertEqual(status.submitted, 9)
        XCTAssertEqual(status.completed, 7)
        XCTAssertEqual(status.presentCalls, 8)
        XCTAssertNil(status.actualPresentation)

        raw.flags |= W3D_CADENCE_REPORT_PRESENTATION
        XCTAssertEqual(CadenceStatus(raw)?.actualPresentation, 6)
    }

    func testProfileRequestReturnsPendingAndInvalidInputPreservesRevision() throws {
        let engine = try Engine()
        XCTAssertNil(engine.rendererCapabilities)
        XCTAssertNil(engine.renderDiagnostics)
        var profile = RendererProfile()
        profile.policy.sampleCount = 1
        profile.policy.features = .depthPrepass
        let revision = try engine.setRendererProfile(profile)
        let pending = try XCTUnwrap(engine.renderDiagnostics)
        XCTAssertEqual(pending.requestedRevision, revision)
        XCTAssertEqual(pending.requested, profile)
        XCTAssertTrue(pending.isPending)
        if let applied = pending.appliedRevision { XCTAssertEqual(applied, revision) }
        XCTAssertNil(pending.frame)
        XCTAssertEqual(engine.renderFeatures, [])

        profile.policy.sampleCount = 3
        assertEngineError(.invalidArgument) { try engine.setRendererProfile(profile) }
        XCTAssertEqual(engine.renderDiagnostics?.requestedRevision, revision)
        XCTAssertEqual(engine.renderDiagnostics?.requested, pending.requested)
        profile.policy.sampleCount = 1
        profile.streaming.uploadBudget = 0
        assertEngineError(.invalidArgument) { try engine.setRendererProfile(profile) }
        XCTAssertEqual(engine.renderDiagnostics?.requestedRevision, revision)
        XCTAssertEqual(engine.renderDiagnostics?.requested, pending.requested)
    }

    func testTypedMaterialBuildersValidateFactorsAndEngineHandles() throws {
        let engine = try Engine()
        let mesh = try engine.makeMesh(.box())
        let texture = try engine.makeTexture(rgba8: Data([255, 255, 255, 128]), width: 1, height: 1)
        var pbr = PBRMaterialDescriptor(baseColor: [0.4, 0.2, 0.6, 1], metallic: 0.7, roughness: 0.25)
        pbr.occlusionTexture = texture
        pbr.alphaCutoff = 0.5
        let material = try engine.makePBRMaterial(pbr)
        let mask = try engine.makeMaskMaterial(AlphaMaskMaterialDescriptor(texture: texture))
        let node = try engine.makeNode(mesh: mesh, material: material)
        try engine.setCastsShadows(false, of: node)
        try engine.setMaterial(mask, of: node)
        try engine.setCastsShadows(true, of: node)
        assertEngineError(.invalidArgument) {
            try engine.makeMaskMaterial(AlphaMaskMaterialDescriptor(alphaCutoff: 0))
        }
        pbr.roughness = .nan
        assertEngineError(.invalidArgument) { try engine.makePBRMaterial(pbr) }
        let unrelated = try Engine()
        assertEngineError(.invalidHandle) {
            try unrelated.makeMaskMaterial(AlphaMaskMaterialDescriptor(texture: texture))
        }
        assertEngineError(.invalidHandle) { try unrelated.setCastsShadows(true, of: node) }
    }
}
