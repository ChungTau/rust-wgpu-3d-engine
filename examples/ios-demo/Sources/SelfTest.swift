import Foundation
import WGPU3DEngine

/// The automated sequence run with `--self-test`, on the main thread, each step with a timeout.
/// Every step is logged as a `selftest-step` record; the run ends with one line
/// `W3D-SELFTEST PASS {json}` or `W3D-SELFTEST FAIL {json}` (stdout and the log file). The app
/// keeps running afterwards.
@MainActor
struct SelfTest {
    let model: DemoModel

    private struct Failure: Error {
        var step: String
        var reason: String
    }

    func run() async {
        let started = EngineHost.now
        var steps: [[String: Any]] = []
        var current = "start"
        do {
            func step(_ name: String, _ body: () async throws -> [String: Any]) async throws {
                current = name
                let begin = EngineHost.now
                let details = try await body()
                var record = details
                record["step"] = name
                record["result"] = "pass"
                record["durationMs"] = Double(EngineHost.now &- begin) / 1e6
                steps.append(["step": name, "durationMs": record["durationMs"] ?? 0])
                log("selftest-step", record)
            }

            try await step("wait-running") {
                try await waitUntil("wait-running", timeout: 20) {
                    EngineHost.status.state == .running
                }
                return ["surface": EngineHost.status.surface?.rawValue ?? 0]
            }

            var startupStatus: HostStatus?
            try await step("present-128") {
                try await waitUntil("present-128", timeout: 20) {
                    EngineHost.status.presented >= 128
                }
                guard let stats = model.engine?.renderStats else {
                    throw Failure(step: "present-128", reason: "no engine render stats")
                }
                let record = DiagnosticsLog.object(stats)
                guard stats.frameCPUMicrosecondsP50 > 0, stats.frameCPUMicrosecondsP95 > 0,
                      stats.frameGPUMicrosecondsP50 > 0, stats.frameGPUMicrosecondsP95 > 0 else {
                    throw Failure(step: "present-128",
                                  reason: "missing frame timings: \(DiagnosticsLog.json(record))")
                }
                let status = EngineHost.status
                let hostRecord = DiagnosticsLog.object(status)
                guard let opened = status.startupOpened, let device = status.startupDevice,
                      let presented = status.startupPresented,
                      opened > 0, opened <= device, device <= presented else {
                    throw Failure(step: "present-128",
                                  reason: "missing or unordered startup marks: \(DiagnosticsLog.json(hostRecord))")
                }
                startupStatus = status
                return ["presented": status.presented, "renderStats": record, "status": hostRecord]
            }

            var idlePresented: UInt64 = 0
            try await step("on-demand-idle") {
                model.animate = false
                model.setRenderMode(.onDemand)
                try await waitStable("on-demand-idle", timeout: 8, interval: 0.5)
                idlePresented = EngineHost.status.presented
                let committed = committedBuffers()
                try await sleep(2)
                let presentedAfter = EngineHost.status.presented
                let committedAfter = committedBuffers()
                let details: [String: Any] = [
                    "presentedBefore": idlePresented, "presentedAfter": presentedAfter,
                    "committedBefore": committed, "committedAfter": committedAfter,
                ]
                guard presentedAfter == idlePresented, committedAfter == committed else {
                    throw Failure(step: "on-demand-idle",
                                  reason: "frames while idle: \(DiagnosticsLog.json(details))")
                }
                return details
            }

            try await step("mutation-frame") {
                let committed = committedBuffers()
                try model.mutateScene()
                try await waitUntil("mutation-frame", timeout: 3) {
                    EngineHost.status.presented > idlePresented
                }
                try await sleep(1)
                let extra = EngineHost.status.presented - idlePresented
                let details: [String: Any] = [
                    "extraFrames": extra, "expected": 1,
                    "committedDelta": committedBuffers() - committed,
                ]
                guard extra == 1 else {
                    throw Failure(step: "mutation-frame",
                                  reason: "expected 1 extra frame: \(DiagnosticsLog.json(details))")
                }
                return details
            }

            try await step("on-demand-animate") {
                let before = EngineHost.status.presented
                model.animate = true
                try await waitUntil("on-demand-animate", timeout: 5) {
                    EngineHost.status.presented >= before + 30
                }
                model.animate = false
                try await waitStable("on-demand-animate", timeout: 8, interval: 0.5)
                let presented = EngineHost.status.presented
                let committed = committedBuffers()
                try await sleep(1)
                guard EngineHost.status.presented == presented, committedBuffers() == committed else {
                    throw Failure(step: "on-demand-animate", reason: "frames after stopping animation")
                }
                return ["animationFrames": presented - before]
            }

            try await step("continuous") {
                model.setRenderMode(.continuous)
                model.animate = true
                let before = EngineHost.status.presented
                try await waitUntil("continuous", timeout: 5) {
                    EngineHost.status.presented >= before + 60
                }
                return ["presented": EngineHost.status.presented]
            }

            // Native Metal work runs in every frame from here on, through the re-attachments,
            // the resize and the memory warning; the invariants step checks the host after.
            try await step("native-pass") {
                guard let overlay = model.nativeOverlay else {
                    throw Failure(step: "native-pass", reason: "no native overlay installed")
                }
                let before = overlay.snapshot.encoded
                let presented = EngineHost.status.presented
                try await waitUntil("native-pass", timeout: 5) {
                    overlay.snapshot.encoded >= before + 60
                        && EngineHost.status.presented >= presented + 60
                }
                let seen = overlay.snapshot
                let details: [String: Any] = [
                    "ready": seen.ready, "encoded": seen.encoded, "dropped": seen.dropped,
                    "tileEncoded": seen.tileEncoded,
                    "appleGPUFamily": seen.appleGPUFamily, "tileShaders": seen.tileShaders,
                ]
                // With tile shaders the mosaic's tile kernel must have run too.
                guard seen.ready >= 1, seen.error == nil,
                      !seen.tileShaders || seen.tileEncoded > 0,
                      (model.engine?.stats.errorsQueued ?? 0) == 0
                else {
                    throw Failure(step: "native-pass",
                                  reason: "\(seen.error ?? "render errors"): \(DiagnosticsLog.json(details))")
                }
                return details
            }

            for cycle in 1...5 {
                try await step("reattach-\(cycle)") {
                    let retired = model.retiredSurfaces
                    let old = EngineHost.status.surface?.rawValue ?? 0
                    model.attached = false
                    try await waitUntil("reattach-\(cycle) retire", timeout: 10) {
                        model.retiredSurfaces > retired && EngineHost.status.surface == nil
                    }
                    model.attached = true
                    try await waitUntil("reattach-\(cycle) reopen", timeout: 15) {
                        let status = EngineHost.status
                        return status.state == .running && status.presented >= 30
                            && (status.surface?.rawValue ?? 0) != old
                    }
                    return ["oldSurface": old,
                            "newSurface": EngineHost.status.surface?.rawValue ?? 0]
                }
            }

            try await step("resize") {
                let surface = EngineHost.status.surface
                var details: [String: Any] = [:]
                for shrunk in [true, false] {
                    let before = EngineHost.status.presented
                    model.shrunk = shrunk
                    try await waitUntil("resize", timeout: 8) {
                        let status = EngineHost.status
                        return status.state == .running && status.presented >= before + 60
                    }
                    details[shrunk ? "presentedShrunk" : "presentedRestored"] =
                        EngineHost.status.presented
                }
                guard EngineHost.status.surface == surface else {
                    throw Failure(step: "resize", reason: "the resize reopened the surface")
                }
                return details
            }

            try await step("memory-warning") {
                let before = EngineHost.status.presented
                model.sendMemoryWarning()
                try await waitUntil("memory-warning", timeout: 5) {
                    EngineHost.status.presented >= before + 30
                }
                let errors = model.engine?.drainErrors() ?? []
                guard errors.isEmpty, EngineHost.status.halt == .none else {
                    throw Failure(step: "memory-warning",
                                  reason: "errors \(errors), halt \(EngineHost.status.halt)")
                }
                return ["presented": EngineHost.status.presented]
            }

            // The renderer's optional passes, one at a time, each switched on while the scene
            // runs (continuous, animated, with the native overlay) and off again; its counter
            // must follow, and no render error may be queued.
            guard let engine = model.engine, let scene = model.scene else {
                throw Failure(step: "render-features", reason: "no engine")
            }
            try await step("depth-prepass") {
                try await checkFeature("depth-prepass", engine,
                                       on: { try engine.setRenderFeatures(.depthPrepass) },
                                       active: { $0.prepassDrawCalls > 0 },
                                       off: { try engine.setRenderFeatures([]) },
                                       inactive: { $0.prepassDrawCalls == 0 })
            }
            try await step("ambient-occlusion") {
                try await checkFeature("ambient-occlusion", engine,
                                       on: { try engine.setAmbientOcclusion(AmbientOcclusion()) },
                                       active: { $0.ambientOcclusionPasses == 2 },
                                       off: { try engine.setAmbientOcclusion(nil) },
                                       inactive: { $0.ambientOcclusionPasses == 0 })
            }
            try await step("lod-reduced") {
                try await checkFeature("lod-reduced", engine,
                                       on: { try scene.setBobberDetail(.coarse) },
                                       active: { $0.nodesLODReduced > 0 },
                                       off: { try scene.setBobberDetail(.full) },
                                       inactive: { $0.nodesLODReduced == 0 })
            }
            try await step("lod-culled") {
                try await checkFeature("lod-culled", engine,
                                       on: { try scene.setBobberDetail(.culled) },
                                       active: { $0.nodesLODCulled > 0 },
                                       off: { try scene.setBobberDetail(.full) },
                                       inactive: { $0.nodesLODCulled == 0 })
            }
            try await step("lod-bias") {
                // With the coarse level set, a huge bias divides the camera's distance below the
                // level's, so the sphere stays at full detail; bias 1 brings the coarse level back.
                try scene.setBobberDetail(.coarse)
                let details = try await checkFeature("lod-bias", engine,
                                                     on: { try engine.setLODBias(1e6) },
                                                     active: { $0.nodesLODReduced == 0 },
                                                     off: { try engine.setLODBias(1) },
                                                     inactive: { $0.nodesLODReduced > 0 })
                try scene.setBobberDetail(.full)
                return details
            }
            try await step("occlusion-culling") {
                try await checkFeature("occlusion-culling", engine,
                                       on: { try engine.setRenderFeatures(.occlusionCulling) },
                                       active: {
                                           $0.occlusionCulledDraws > 0
                                               && $0.occlusionTestedInstances > 0
                                       },
                                       off: { try engine.setRenderFeatures([]) },
                                       inactive: { $0.occlusionCulledDraws == 0 })
            }
            try await step("tiled-lighting") {
                // With the scene's coloured local lights: every one of them reaches the view.
                let lights = UInt32(DemoScene.localLightCount)
                return try await checkFeature(
                    "tiled-lighting", engine,
                    on: {
                        try scene.setLocalLights(true)
                        try engine.setRenderFeatures(.tiledLighting)
                    },
                    // The light grid (64 x 64 columns, `lightTiles`) is used only where it
                    // culls, so it may be 0 here.
                    active: {
                        ($0.lightTiles == 0 || $0.lightTiles == 4096) && $0.localLights == lights
                    },
                    off: {
                        try engine.setRenderFeatures([])
                        try scene.setLocalLights(false)
                    },
                    inactive: { $0.lightTiles == 0 && $0.localLights == 0 })
            }
            try await step("order-independent-transparency") {
                #if targetEnvironment(simulator)
                // Framebuffer fetch needs an Apple GPU; the simulator ignores the feature.
                return ["skipped": "simulator"]
                #else
                return try await checkFeature(
                    "order-independent-transparency", engine,
                    on: {
                        try scene.setGlassVisible(true)
                        try engine.setRenderFeatures(.orderIndependentTransparency)
                    },
                    active: { $0.transparencyDrawCalls > 0 },
                    off: {
                        try engine.setRenderFeatures([])
                        try scene.setGlassVisible(false)
                    },
                    inactive: { $0.transparencyDrawCalls == 0 })
                #endif
            }

            try await step("mobile-profile-and-cadence") {
                let initialPace = EngineHost.cadenceStatus
                let ticksBefore = initialPace?.timedTicks ?? 0
                let requestsBefore = initialPace?.cadenceRequests ?? 0
                let submittedBefore = initialPace?.submitted ?? 0
                guard let revision = try model.setMobileProfile(true) else {
                    throw Failure(step: "mobile-profile-and-cadence", reason: "no profile request")
                }
                try await waitUntil("mobile-profile-and-cadence", timeout: 15) {
                    guard let post = engine.postDiagnostics,
                          let frame = post.profile.frame, let work = post.frame,
                          let ao = work.ambientOcclusion, let bloom = work.bloom else { return false }
                    let output = SIMD2(frame.width, frame.height)
                    let raw = SIMD2(frame.width / 2 + frame.width % 2, frame.height / 2 + frame.height % 2)
                    let pace = EngineHost.cadenceStatus
                    return post.profile.appliedRevision == revision
                        && frame.stage == .admitted && frame.sampleCount == 1
                        && frame.directionalShadow.drawCalls > 0
                        && frame.features?.toneMapping == .on
                        && work.configuredExposure == 0.75
                        && ao.resolution == .half && ao.rawExtent == raw && ao.outputExtent == output
                        && bloom.levels == 2 && bloom.baseExtent == SIMD2(frame.width / 2, frame.height / 2)
                        && pace?.effective?.profile == .saver30
                        && pace?.effective?.adaptation == .fixed
                        && pace?.surface == EngineHost.status.surface
                        && (pace?.timedTicks ?? 0) >= ticksBefore + 8
                        && (pace?.cadenceRequests ?? 0) > requestsBefore
                        && (pace?.submitted ?? 0) > submittedBefore
                }
                guard let snapshot = engine.postDiagnostics, let frame = snapshot.profile.frame,
                      let post = snapshot.frame, let ao = post.ambientOcclusion, let bloom = post.bloom,
                      let pace = EngineHost.cadenceStatus else {
                    throw Failure(step: "mobile-profile-and-cadence", reason: "missing profile evidence")
                }
                let wasAnimated = model.animate
                model.animate = false
                model.setCadenceForSelfTest(CadencePolicy(.onDemand))
                try await waitUntil("timed-on-demand-owner", timeout: 8) {
                    let status = EngineHost.cadenceStatus
                    return status?.surface == pace.surface && status?.effective?.profile == .onDemand
                }
                let timedIdleSample = {
                    SIMD2(model.displayLinkCallbacks, EngineHost.status.presented)
                }
                try await waitStable("timed-on-demand-idle", timeout: 8, interval: 0.35,
                                     observe: timedIdleSample)
                let idleCallbacks = model.displayLinkCallbacks
                let idlePresented = EngineHost.status.presented
                try model.mutateScene()
                try await waitUntil("timed-on-demand-wake", timeout: 5) {
                    model.displayLinkCallbacks > idleCallbacks && EngineHost.status.presented > idlePresented
                }
                try await waitStable("timed-on-demand-idle-after-wake", timeout: 8, interval: 0.35,
                                     observe: timedIdleSample)
                let wakeCallbacks = model.displayLinkCallbacks - idleCallbacks
                let wakeFrames = EngineHost.status.presented - idlePresented
                guard wakeFrames == 1, let restored = try model.setMobileProfile(false) else {
                    throw Failure(step: "mobile-profile-and-cadence",
                                  reason: "expected one frame after the timed idle mutation, got \(wakeFrames)")
                }
                model.animate = wasAnimated
                try await waitUntil("restore-profile", timeout: 15) {
                    guard let post = engine.postDiagnostics, let work = post.frame else { return false }
                    return post.profile.appliedRevision == restored
                        && post.profile.frame?.sampleCount == 4
                        && post.profile.frame?.directionalShadow.state == .disabled
                        && post.profile.frame?.features?.toneMapping == RenderFeatureStatus.off
                        && post.requested == nil && work.configuredExposure == 1
                        && work.ambientOcclusion == nil && work.bloom == nil
                        && EngineHost.cadenceStatus?.effective == nil
                }
                guard let restoredPost = engine.postDiagnostics?.frame else {
                    throw Failure(step: "mobile-profile-and-cadence", reason: "missing restored post defaults")
                }
                return ["revision": revision, "restoredRevision": restored,
                        "samples": frame.sampleCount, "shadowDraws": frame.directionalShadow.drawCalls,
                        "targetFPS": pace.effective?.targetFramesPerSecond ?? 0,
                        "frameStage": frame.rawStage, "timedTicks": pace.timedTicks - ticksBefore,
                        "cadenceRequests": pace.cadenceRequests - requestsBefore,
                        "hostSubmittedDelta": pace.submitted - submittedBefore,
                        "postConfiguredExposure": post.configuredExposure,
                        "postAORawExtent": [ao.rawExtent.x, ao.rawExtent.y],
                        "postAOOutputExtent": [ao.outputExtent.x, ao.outputExtent.y],
                        "postBloomLevels": bloom.levels,
                        "postBloomBaseExtent": [bloom.baseExtent.x, bloom.baseExtent.y],
                        "postToneMappingStatus": frame.features?.toneMapping.rawValue ?? 0,
                        "postRestoredExposure": restoredPost.configuredExposure,
                        "timedOnDemandWakeCallbacks": wakeCallbacks,
                        "timedOnDemandWakeFrames": wakeFrames]
            }

            try await step("invariants") {
                try await sleep(0.5)
                guard let d = EngineHost.diagnostics else {
                    throw Failure(step: "invariants", reason: "no diagnostics")
                }
                let violations = [
                    ("commitsAfterClose", d.commitsAfterClose),
                    ("commitsOutsideSections", d.commitsOutsideSections),
                    ("unseen", d.unseen), ("forwarded", d.forwarded),
                    ("surfacesRetained", d.surfacesRetained),
                ].filter { $0.1 != 0 }
                let status = EngineHost.status
                guard violations.isEmpty, d.halt == .none, status.halt == .none else {
                    throw Failure(step: "invariants",
                                  reason: "violations \(violations), halt \(d.halt)")
                }
                guard let startupStatus,
                      status.startupOpened == startupStatus.startupOpened,
                      status.startupDevice == startupStatus.startupDevice,
                      status.startupPresented == startupStatus.startupPresented else {
                    throw Failure(step: "invariants", reason: "startup marks changed after reattachment")
                }
                // Render-thread errors (a shader or pipeline the device rejected, for example
                // the beacons' immediate data) are polled by the model, which keeps the last.
                model.refreshFigures()
                if let error = model.setupError {
                    throw Failure(step: "invariants", reason: "error: \(error)")
                }
                // Including the lens's MSL fragment stage, which only Metal compiles.
                if let queued = model.engine?.stats.errorsQueued, queued != 0 {
                    throw Failure(step: "invariants", reason: "\(queued) render errors queued")
                }
                // The native overlay was never removed (a failing stage would have removed it),
                // and still draws after the re-attachments.
                let native = model.nativeOverlay?.snapshot
                let encoded = native?.encoded ?? 0
                try await sleep(0.5)
                guard native?.error == nil, (model.nativeOverlay?.snapshot.encoded ?? 0) > encoded
                else {
                    throw Failure(step: "invariants", reason: "the native overlay stopped")
                }
                return ["nativeReady": native?.ready ?? 0, "nativeEncoded": encoded,
                        "nativeTileEncoded": native?.tileEncoded ?? 0,
                        "nativeDropped": native?.dropped ?? 0]
            }

            finish(pass: true, [
                "steps": steps, "durationMs": Double(EngineHost.now &- started) / 1e6,
                "snapshot": snapshot(),
            ])
        } catch let failure as Failure {
            finish(pass: false, ["step": failure.step, "reason": failure.reason,
                                 "steps": steps, "snapshot": snapshot()])
        } catch {
            finish(pass: false, ["step": current, "reason": "\(error)", "steps": steps,
                                 "snapshot": snapshot()])
        }
    }

    // MARK: Helpers

    private func committedBuffers() -> UInt64 {
        EngineHost.diagnostics?.buffersCommitted ?? 0
    }

    private func snapshot() -> [String: Any] {
        var value: [String: Any] = ["status": DiagnosticsLog.object(EngineHost.status)]
        value["diagnostics"] = EngineHost.diagnostics.map { DiagnosticsLog.object($0) } ?? NSNull()
        if let engine = model.engine {
            value["stats"] = DiagnosticsLog.object(engine.stats)
            value["renderStats"] = DiagnosticsLog.object(engine.renderStats)
            value["renderFeatures"] = engine.renderFeatures.rawValue
        }
        return value
    }

    private func log(_ type: String, _ fields: [String: Any]) {
        if let log = model.log {
            log.write(type, fields)
        } else {
            var record = fields
            record["type"] = type
            print("W3D-DIAG " + DiagnosticsLog.json(record))
        }
    }

    private func finish(pass: Bool, _ fields: [String: Any]) {
        let line = DiagnosticsLog.json(fields)
        let prefix = pass ? "W3D-SELFTEST PASS " : "W3D-SELFTEST FAIL "
        if let log = model.log {
            log.writeLine(prefix: prefix, line)
        } else {
            FileHandle.standardOutput.write(Data((prefix + line + "\n").utf8))
        }
        model.finishSelfTest(pass ? "SELF-TEST PASS" : "SELF-TEST FAIL: \(fields["step"] ?? "")")
    }

    /// Turns a render feature on, waits until the counters of the latest frame show it
    /// (`active`) and 30 more frames are presented, turns it off and waits until they no longer
    /// show it (`inactive`). Fails if a render error was queued meanwhile.
    private func checkFeature(_ name: String, _ engine: Engine,
                              on: () throws -> Void, active: (RenderStats) -> Bool,
                              off: () throws -> Void,
                              inactive: (RenderStats) -> Bool) async throws -> [String: Any] {
        let errors = engine.stats.errorsQueued
        try on()
        try await waitUntil("\(name) on", timeout: 5) { active(engine.renderStats) }
        let seen = engine.renderStats
        let presented = EngineHost.status.presented
        try await waitUntil("\(name) frames", timeout: 5) {
            EngineHost.status.presented >= presented + 30
        }
        let still = engine.renderStats
        try off()
        try await waitUntil("\(name) off", timeout: 5) { inactive(engine.renderStats) }
        let queued = engine.stats.errorsQueued - errors
        let details: [String: Any] = [
            "on": DiagnosticsLog.object(seen), "after30Frames": DiagnosticsLog.object(still),
            "off": DiagnosticsLog.object(engine.renderStats), "errorsQueued": queued,
        ]
        guard active(still), queued == 0, EngineHost.status.halt == .none else {
            throw Failure(step: name, reason: "\(queued) render errors, or the feature stopped: "
                          + DiagnosticsLog.json(details))
        }
        return details
    }

    private func sleep(_ seconds: Double) async throws {
        try await Task.sleep(nanoseconds: UInt64(seconds * 1e9))
    }

    private func waitUntil(_ name: String, timeout: Double,
                           _ condition: () -> Bool) async throws {
        let deadline = Date().addingTimeInterval(timeout)
        while !condition() {
            if Date() > deadline {
                throw Failure(step: name, reason: "timed out after \(timeout) s: "
                              + DiagnosticsLog.json(snapshot()))
            }
            try await sleep(0.05)
        }
    }

    /// Waits until the presented count stays unchanged for `interval` seconds.
    private func waitStable(_ name: String, timeout: Double, interval: Double) async throws {
        try await waitStable(name, timeout: timeout, interval: interval, observe: { EngineHost.status.presented })
    }

    private func waitStable<Value: Equatable>(_ name: String, timeout: Double, interval: Double,
                                              observe: () -> Value) async throws {
        let deadline = Date().addingTimeInterval(timeout)
        var last = observe()
        var since = Date()
        while Date().timeIntervalSince(since) < interval {
            if Date() > deadline {
                throw Failure(step: name, reason: "frames never stopped")
            }
            try await sleep(0.05)
            let now = observe()
            if now != last {
                last = now
                since = Date()
            }
        }
    }
}
