import Foundation
import Metal
import QuartzCore
import simd
import WGPU3DEngineFFI
import XCTest
@testable import WGPU3DEngine

/// Native Metal work for the test: a render pass that loads and stores the scene after the main
/// pass, counted. Its state is behind a lock: every call comes from the render thread, and the
/// test reads it on the main thread.
final class CountingNativeHooks: NativeMetalHooks, @unchecked Sendable {
    private let lock = NSLock()
    private var counts = (ready: 0, encoded: 0, encoders: 0, family: 0)
    private var onDeinit: () -> Void

    init(onDeinit: @escaping () -> Void) {
        self.onDeinit = onDeinit
    }

    deinit {
        onDeinit()
    }

    var snapshot: (ready: Int, encoded: Int, encoders: Int, family: Int) {
        lock.withLock { counts }
    }

    func stages() -> NativeStages { .afterMainPass }

    func deviceReady(_ info: NativeDeviceInfo) {
        lock.withLock {
            counts.ready += 1
            counts.family = info.appleGPUFamily
        }
    }

    func encode(_ frame: NativeFrameInfo, pass: NativePass) -> Bool {
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = frame.sceneColor
        descriptor.colorAttachments[0].loadAction = .load
        descriptor.colorAttachments[0].storeAction = .store
        let encoder = pass.renderEncoder(descriptor: descriptor)
        lock.withLock {
            counts.encoded += 1
            if encoder != nil { counts.encoders += 1 }
        }
        return encoder != nil
    }
}

/// Drives the process-wide host with a window-less `CAMetalLayer`: open, present, idle in
/// on-demand mode, one requested frame, detach, retire. The only test that opens a surface
/// through `Engine.tick` directly.
@MainActor
final class HostLifecycleTests: XCTestCase {
    func testWindowlessLayerOpensPresentsIdlesAndRetires() throws {
        // The application is active (the lifecycle observer may have reported another phase).
        EngineHost.setAppPhase(.active)
        EngineHost.renderMode = .continuous

        let engine = try Engine(configuration: EngineConfiguration(sampleCount: 1))
        let mesh = try engine.makeMesh(.box())
        let material = try engine.makeMaterial(.lit(color: [0.8, 0.3, 0.2, 1]))
        let node = try engine.makeNode(mesh: mesh, material: material)
        try engine.setPerspective(fovY: .pi / 3, near: 0.1, far: 100)
        try engine.setOrbit(target: .zero, distance: 5, yaw: 0, pitch: 0)
        try engine.setClearColor([0.1, 0.1, 0.1, 1])

        let layer = CAMetalLayer()
        layer.frame = CGRect(x: 0, y: 0, width: 256, height: 256)
        let shown = ViewState(widthPixels: 256, heightPixels: 256, scale: 1, inWindow: true,
                              hidden: false)
        var surface: SurfaceHandle?
        var last: TickResult?

        // Open on an eligible tick and present.
        let running = try pump(timeout: 15) {
            let result = try engine.tick(layer: layer, view: shown)
            last = result
            if let opened = result.opened { surface = opened }
            let status = EngineHost.status
            return status.state == .running && status.presented >= 60
        }
        XCTAssertTrue(running, "never presented 60 frames: \(String(describing: last)), \(EngineHost.status)")
        let opened = try XCTUnwrap(surface)
        let firstStatus = EngineHost.status
        XCTAssertEqual(firstStatus.surface, opened)
        XCTAssertEqual(firstStatus.halt, .none)
        let startupOpened = try XCTUnwrap(firstStatus.startupOpened)
        let startupDevice = try XCTUnwrap(firstStatus.startupDevice)
        let startupPresented = try XCTUnwrap(firstStatus.startupPresented)
        XCTAssertGreaterThan(startupOpened, 0)
        XCTAssertLessThanOrEqual(startupOpened, startupDevice)
        XCTAssertLessThanOrEqual(startupDevice, startupPresented)
        XCTAssertGreaterThan(engine.stats.framesEncoded, 0)
        XCTAssertGreaterThan(engine.stats.drawCalls, 0)

        // Native Metal hooks: encoded on the render thread into every frame, then removed and
        // released there.
        var released = false
        var hooks: CountingNativeHooks? = CountingNativeHooks { released = true }
        try engine.setNativeHooks(hooks)
        let counted = try pump(timeout: 5) {
            _ = try engine.tick(layer: layer, view: shown)
            return (hooks?.snapshot.encoders ?? 0) >= 10
        }
        let seen = try XCTUnwrap(hooks?.snapshot)
        XCTAssertTrue(counted, "native stages: \(seen)")
        XCTAssertEqual(seen.ready, 1)
        XCTAssertEqual(seen.encoded, seen.encoders)
        XCTAssertGreaterThan(seen.family, 0)
        try engine.setNativeHooks(nil)
        hooks = nil
        let gone = try pump(timeout: 5) {
            _ = try engine.tick(layer: layer, view: shown)
            return released
        }
        XCTAssertTrue(gone, "the hooks were never released")
        XCTAssertEqual(engine.drainErrors(), [])

        // The optional passes, switched on while frames run and off again: their counters follow.
        let coarse = try engine.makeMesh(.sphere(radius: 0.5, segments: 8, rings: 4))
        var glassDescriptor = MaterialDescriptor.lit(color: [0.2, 0.6, 1, 0.5])
        glassDescriptor.blend = .alpha
        let glass = try engine.makeMaterial(glassDescriptor)
        let pane = try engine.makeNode(
            mesh: coarse, material: glass,
            transform: simd_float4x4(columns: ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0],
                                               [0.3, 0.2, 1, 1])))
        try engine.setLevelsOfDetail([LevelOfDetail(mesh: coarse, distance: 0.01)], of: node)
        try engine.setAmbientOcclusion(AmbientOcclusion())
        let lights = try [
            LocalLight.point(at: [1.5, 1, 1.5], color: [1, 0.4, 0.2], intensity: 3, range: 20),
            LocalLight.point(at: [-1.5, 1, 1.5], color: [0.2, 0.5, 1], intensity: 3, range: 20),
            LocalLight.spot(at: [0, 2.5, 0.5], direction: [0, -1, 0], innerAngle: 0.3,
                            outerAngle: 0.7, intensity: 5, range: 20),
        ].map { try engine.makeLight($0) }
        let all: RenderFeatures = [.depthPrepass, .occlusionCulling, .tiledLighting,
                                   .orderIndependentTransparency]
        try engine.setRenderFeatures(all)
        XCTAssertEqual(engine.renderFeatures, all)
        let passesOn = try pump(timeout: 5) {
            _ = try engine.tick(layer: layer, view: shown)
            let r = engine.renderStats
            return r.prepassDrawCalls > 0 && r.ambientOcclusionPasses == 2
                && r.nodesLODReduced == 1 && r.occlusionCulledDraws > 0
                && r.localLights == 3
        }
        let on = engine.renderStats
        XCTAssertTrue(passesOn, "optional passes: \(on)")
        XCTAssertGreaterThanOrEqual(on.occlusionTestedInstances, on.occlusionCulledDraws)
        XCTAssertEqual(on.localLights, 3)
        // The light grid (64 x 64 columns) is used only where it culls; lights of range 20
        // cover the whole scene, so it is not.
        XCTAssertTrue(on.lightTiles == 0 || on.lightTiles == 4096, "\(on)")
        #if targetEnvironment(simulator)
        // The simulator's GPU has no framebuffer fetch: the feature is ignored.
        XCTAssertEqual(on.transparencyDrawCalls, 0)
        #elseif os(macOS) && arch(arm64)
        XCTAssertGreaterThan(on.transparencyDrawCalls, 0, "\(on)")
        #endif
        // The frames resolved the request, and the report agrees with the counters.
        let resolved = try pump(timeout: 5) {
            _ = try engine.tick(layer: layer, view: shown)
            return !engine.effectiveRenderFeatures.isPending
        }
        let report = engine.effectiveRenderFeatures
        XCTAssertTrue(resolved, "\(report)")
        XCTAssertEqual(report.requested, all)
        XCTAssertEqual(report.resolved, all)
        XCTAssertTrue(report.effective.contains([.depthPrepass, .occlusionCulling, .tiledLighting]),
                      "\(report)")
        XCTAssertEqual(report.ambientOcclusion, .on)
        XCTAssertGreaterThan(report.frame, 0)
        XCTAssertEqual(report.effective.contains(.orderIndependentTransparency),
                       engine.renderStats.transparencyDrawCalls > 0, "\(report)")
        #if targetEnvironment(simulator)
        XCTAssertEqual(report.status(of: .orderIndependentTransparency), .unsupportedBuild)
        #endif
        // A huge bias divides the camera's distance below the level's: full detail again.
        try engine.setLODBias(1e6)
        let unbiased = try pump(timeout: 5) {
            _ = try engine.tick(layer: layer, view: shown)
            return engine.renderStats.nodesLODReduced == 0
        }
        XCTAssertTrue(unbiased, "\(engine.renderStats)")
        try engine.setLODBias(1)
        try engine.setLevelsOfDetail([], cullDistance: 0.01, of: node)
        let culled = try pump(timeout: 5) {
            _ = try engine.tick(layer: layer, view: shown)
            return engine.renderStats.nodesLODCulled == 1
        }
        XCTAssertTrue(culled, "\(engine.renderStats)")
        try engine.destroy(lights[1])
        let fewer = try pump(timeout: 5) {
            _ = try engine.tick(layer: layer, view: shown)
            return engine.renderStats.localLights == 2
        }
        XCTAssertTrue(fewer, "\(engine.renderStats)")
        try engine.destroy(lights[0])
        try engine.destroy(lights[2])
        try engine.clearLevelsOfDetail(of: node)
        try engine.setAmbientOcclusion(nil)
        try engine.setRenderFeatures([])
        try engine.destroy(pane)
        try engine.destroy(glass)
        try engine.destroy(coarse)
        let passesOff = try pump(timeout: 5) {
            _ = try engine.tick(layer: layer, view: shown)
            let r = engine.renderStats
            return r.prepassDrawCalls == 0 && r.ambientOcclusionPasses == 0
                && r.nodesLODReduced == 0 && r.nodesLODCulled == 0
                && r.occlusionCulledDraws == 0 && r.occlusionTestedInstances == 0
                && r.localLights == 0 && r.lightTiles == 0 && r.transparencyDrawCalls == 0
        }
        let off = engine.renderStats
        XCTAssertTrue(passesOff, "\(off)")
        XCTAssertGreaterThan(off.frameCPUMicrosecondsP50, 0)
        XCTAssertGreaterThan(off.frameCPUMicrosecondsP95, 0)
        XCTAssertGreaterThan(off.frameGPUMicrosecondsP50, 0)
        XCTAssertGreaterThan(off.frameGPUMicrosecondsP95, 0)
        XCTAssertEqual(engine.drainErrors(), [])

        try engine.frameSphere(center: .zero, radius: 1)
        try engine.orbitPan(dxPixels: 10, dyPixels: -5)
        try engine.setOrbit(target: .zero, distance: 5, yaw: 0, pitch: 0)

        // Picking through the centre of the view hits the orbit target.
        let ray = try engine.screenRay(atPixel: [128, 128])
        XCTAssertEqual(simd_length(ray.direction), 1, accuracy: 1e-3)
        XCTAssertLessThan(ray.direction.z, -0.99)
        let toTarget = -ray.origin
        let along = simd_dot(toTarget, ray.direction)
        XCTAssertLessThan(simd_length(toTarget - ray.direction * along), 1e-2)

        // On demand: the tick stops asking for ticks once the scene is idle.
        EngineHost.renderMode = .onDemand
        let idle = try pump(timeout: 5) {
            let result = try engine.tick(layer: layer, view: shown)
            return !result.wantsTick
        }
        XCTAssertTrue(idle, "on-demand mode never went idle")
        // A frame already encoded when the tick stopped asking may still be presented: wait
        // until the counts have been still for a while.
        var lastCounts = (EngineHost.status.presented, EngineHost.diagnostics?.buffersCommitted)
        var stillSince = Date()
        let settled = try pump(timeout: 5) {
            _ = try engine.tick(layer: layer, view: shown)
            let counts = (EngineHost.status.presented, EngineHost.diagnostics?.buffersCommitted)
            if counts != lastCounts {
                lastCounts = counts
                stillSince = Date()
            }
            return Date().timeIntervalSince(stillSince) > 0.3
        }
        XCTAssertTrue(settled, "frames kept coming in on-demand mode")
        // Idle: nothing is presented or committed, even while ticking.
        let presentedIdle = EngineHost.status.presented
        let committedIdle = EngineHost.diagnostics?.buffersCommitted ?? 0
        pump(timeout: 0.5) {
            _ = try? engine.tick(layer: layer, view: shown)
            return false
        }
        XCTAssertEqual(EngineHost.status.presented, presentedIdle)
        XCTAssertEqual(EngineHost.diagnostics?.buffersCommitted ?? 0, committedIdle)

        // One request, one frame.
        engine.requestFrame()
        let drew = try pump(timeout: 3) {
            _ = try engine.tick(layer: layer, view: shown)
            return EngineHost.status.presented > presentedIdle
        }
        XCTAssertTrue(drew, "the requested frame was not presented")
        pump(timeout: 0.5) {
            _ = try? engine.tick(layer: layer, view: shown)
            return false
        }
        XCTAssertEqual(EngineHost.status.presented, presentedIdle + 1)
        EngineHost.renderMode = .continuous

        // Detach, then retire on later ticks.
        EngineHost.detach(opened)
        var retired = RetireResult.refused
        let done = try pump(timeout: 10) {
            engine.tickWithoutLayer()
            retired = try EngineHost.destroy(opened)
            return retired != .refused
        }
        XCTAssertTrue(done, "the surface never retired: \(EngineHost.status)")
        XCTAssertEqual(retired, .retired)
        let retiredStatus = EngineHost.status
        XCTAssertNil(retiredStatus.surface)
        XCTAssertEqual(retiredStatus.startupOpened, startupOpened)
        XCTAssertEqual(retiredStatus.startupDevice, startupDevice)
        XCTAssertEqual(retiredStatus.startupPresented, startupPresented)

        let diagnostics = try XCTUnwrap(EngineHost.diagnostics)
        XCTAssertEqual(diagnostics.commitsAfterClose, 0)
        XCTAssertEqual(diagnostics.commitsOutsideSections, 0)
        XCTAssertEqual(diagnostics.unseen, 0)
        XCTAssertEqual(diagnostics.forwarded, 0)
        XCTAssertEqual(diagnostics.surfacesRetained, 0)
        XCTAssertGreaterThanOrEqual(diagnostics.surfacesDropped, 1)
        XCTAssertEqual(diagnostics.halt, .none)
        XCTAssertEqual(engine.drainErrors(), [])

        // With no surface left, the engine is destroyed at once.
        let raw = engine.rawHandle
        XCTAssertEqual(w3d_engine_destroy(raw), W3D_STATUS_OK)
    }
}
