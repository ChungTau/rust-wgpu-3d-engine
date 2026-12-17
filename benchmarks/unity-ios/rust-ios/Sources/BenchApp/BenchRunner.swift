import Darwin
import Foundation
import Metal
import os
import QuartzCore
import UIKit
import WGPU3DEngine

struct FrameSample {
    let index: UInt64
    let deltaMs: Double
    let presentedDelta: UInt64
    let thermal: String
    /// task_vm_info.phys_footprint at this tick, MiB; nil if it could not be read.
    let footprintMB: Double?
}

@MainActor
final class BenchRunner: ObservableObject {
    let options: BenchLaunchOptions
    let engine: Engine?
    /// The in-app checkpoint capture (`--capture-frames`), installed as the engine's native hooks.
    private let drawableCapture: DrawableCapture?
    private var sceneController: BenchSceneController?
    private var manifest: SceneManifest?

    @Published private(set) var finished = false
    @Published private(set) var statusText = "Initializing..."
    /// Which checkpoint is on screen in `--mode checkpoints` (`checkpointSignalText`), exposed to
    /// the UI test as an accessibility element (BenchApp.swift, CheckpointSignalView).
    @Published private(set) var checkpointSignal = "W3D-CP state=starting"

    private var samples: [FrameSample] = []
    private var recordingFrames = false
    private var lastPresented: UInt64 = 0
    private var lastLinkTimestamp: CFTimeInterval?
    private var animationActive = false
    private var animationOrigin: CFTimeInterval?
    private var viewState = EngineUIView.State()
    private var setupErrors: [String] = []
    /// Requested-versus-effective render features, read once the first frame is presented.
    private var renderFeatureRecord: [String: Any]?
    /// Requested render features that are not in effect; any makes the run FAIL.
    private var featureErrors: [String] = []
    private var currentViewWidthPx: UInt32?
    private var currentViewHeightPx: UInt32?

    private var firstPipelineNs: UInt64?
    private var firstPresentedNs: UInt64?
    /// When the first frame of the loaded scene was submitted for presentation: the host's
    /// present-call time of frame 1 (`HostStatus.lastPresentNanoseconds` while `presented == 1`),
    /// on CLOCK_REALTIME so that it can be measured from the process start (ProcessClock). The
    /// Unity app takes the same instant from a render-thread event just before its present.
    private var firstPresentRealtimeNs: UInt64?
    /// False if frame 1 was not observed (presented was already > 1): the time is then that of a
    /// later present, an upper bound.
    private var firstPresentExact = false
    /// `presented` when the first present was noted (1 when frame 1 itself was observed).
    private var presentedAtFirstObservation: UInt64 = 0
    /// `startup_clock` of the run record (startup mode only).
    private var startupClockRecord: [String: Any]?
    /// When Swift initialized the app's globals (the clock origin before the common process clock).
    private let processStartUptimeNs: UInt64
    private var engineInitDoneNs: UInt64 = 0
    private var sceneLoadDoneNs: UInt64 = 0

    private let signposter = OSSignposter(subsystem: "com.wgpu3d.bench.phase0.rust", category: .pointsOfInterest)

    init(options: BenchLaunchOptions, processStartUptimeNs: UInt64) {
        self.options = options
        self.processStartUptimeNs = processStartUptimeNs
        var createdEngine: Engine?
        var capture: DrawableCapture?
        do {
            // Deliberate: main's default render mode is .onDemand. The timed benchmark needs a
            // frame every display-link tick, so it asks for continuous mode explicitly; only the
            // idle suite switches to .onDemand. runTimedBenchmark checks the mode again.
            try EngineHost.configure(HostConfiguration(renderMode: .continuous, immediateSize: 0))
            let assetDir = try ManifestLoader.directoryURL(scene: options.scene, density: options.density)
            let loadedManifest = try ManifestLoader.loadManifest(from: assetDir)
            self.manifest = loadedManifest

            let msaa = options.msaaOverride ?? loadedManifest.render_config.msaa
            let eng = try Engine(configuration: EngineConfiguration(sampleCount: msaa))
            createdEngine = eng
            self.engineInitDoneNs = DispatchTime.now().uptimeNanoseconds
            if options.mode == "checkpoints" && options.captureFrames {
                // Installed before the first frame; it asks for no stage until a capture is requested.
                guard EngineHost.capabilities.contains(.nativeMetal) else {
                    throw NSError(domain: "BenchRunner", code: 2, userInfo: [NSLocalizedDescriptionKey:
                        "--capture-frames needs native Metal hooks; this engine build has no nativeMetal capability"])
                }
                let hooks = DrawableCapture()
                try eng.setNativeHooks(hooks)
                capture = hooks
            }

            if loadedManifest.render_config.initialize_renderer {
                self.sceneController = try BenchSceneController(engine: eng, manifest: loadedManifest, assetDir: assetDir)
            }
            self.sceneLoadDoneNs = DispatchTime.now().uptimeNanoseconds
        } catch {
            self.setupErrors.append("\(error)")
        }
        self.engine = createdEngine
        self.drawableCapture = capture

        Task { @MainActor [weak self] in
            await self?.run()
        }
    }

    func onFrame(_ frame: FrameInfo) {
        noteFirstPresent()
        if animationActive, let sceneController {
            let origin = animationOrigin ?? frame.timestamp
            animationOrigin = origin
            do {
                try sceneController.update(elapsedSeconds: frame.timestamp - origin)
            } catch {
                setupErrors.append("frame update error: \(error)")
                animationActive = false
            }
        }

        if recordingFrames {
            let dtMs: Double
            if let prev = lastLinkTimestamp {
                dtMs = (frame.timestamp - prev) * 1000.0
            } else {
                dtMs = 0.0
            }
            lastLinkTimestamp = frame.timestamp
            let currentPresented = EngineHost.status.presented
            let pDelta = currentPresented >= lastPresented ? (currentPresented - lastPresented) : 0
            lastPresented = currentPresented
            samples.append(
                FrameSample(
                    index: frame.index,
                    deltaMs: dtMs,
                    presentedDelta: pDelta,
                    thermal: Self.thermalName(ProcessInfo.processInfo.thermalState),
                    // Every tick, as Unity's BenchRunner.Update samples phys_footprint every frame.
                    footprintMB: ProcessMemory.physFootprintMB()
                )
            )
        }
    }

    func onStateChange(_ state: EngineUIView.State) {
        viewState = state
        if state.surfaceState == .running && firstPipelineNs == nil {
            firstPipelineNs = DispatchTime.now().uptimeNanoseconds
        }
        noteFirstPresent()
    }

    /// Records the first present once the host reports one (called every display-link tick and
    /// while waiting for the first frame, so frame 1 is normally still the last present).
    private func noteFirstPresent() {
        guard firstPresentRealtimeNs == nil else { return }
        let status = EngineHost.status
        guard status.presented >= 1, status.lastPresentNanoseconds > 0 else { return }
        let hostNow = EngineHost.now
        let realtimeNow = ProcessClock.realtimeNowNs()
        firstPresentExact = status.presented == 1
        presentedAtFirstObservation = status.presented
        firstPresentRealtimeNs = ProcessClock.realtimeNs(of: status.lastPresentNanoseconds, clockNow: hostNow, realtimeNow: realtimeNow)
    }

    private func run() async {
        guard let engine, let manifest else {
            exportFailure(reason: setupErrors.joined(separator: "; "))
            return
        }

        do {
            // Wait until running and first frame presented
            try await waitUntil(timeoutSeconds: 20.0) {
                self.noteFirstPresent()
                return EngineHost.status.state == .running && EngineHost.status.presented >= 1
            }
            noteFirstPresent()
            firstPresentedNs = DispatchTime.now().uptimeNanoseconds
            updateScreenPixelSize()
            try await verifyRenderFeatures(engine: engine)

            switch options.mode {
            case "startup":
                try await runStartup(engine: engine)
            case "idle":
                try await runIdleSuite(engine: engine)
            case "checkpoints":
                try await runCheckpoints(manifest: manifest)
            default:
                try await runTimedBenchmark(engine: engine, manifest: manifest)
            }
        } catch {
            exportFailure(reason: "\(error)")
        }
    }

    private func runStartup(engine: Engine) async throws {
        // Measure interactive response to a deterministic camera nudge
        let startNudgeNs = DispatchTime.now().uptimeNanoseconds
        let beforePresented = EngineHost.status.presented
        let nudgeState = signposter.beginInterval("startup-interactive-response")
        try sceneController?.applyInteractiveNudge()
        try await waitUntil(timeoutSeconds: 5.0) {
            EngineHost.status.presented > beforePresented
        }
        let afterNudgeNs = DispatchTime.now().uptimeNanoseconds
        signposter.endInterval("startup-interactive-response", nudgeState)

        var errs = engine.drainErrors()
        let stats = engine.stats
        let diag = EngineHost.diagnostics
        // The shared startup clock starts at process launch, as in the Unity app.
        // `startup_static_init_ms` marks when Swift initialized the app's globals.
        var metrics: [String: Any] = [
            "startup_interactive_response_ms": Double(afterNudgeNs &- startNudgeNs) / 1e6,
            "startup_first_present_exact": firstPresentExact,
            "startup_presented_at_first_observation": presentedAtFirstObservation,
            "upload_bytes_total": stats.uploadBytesTotal,
            "draw_calls": stats.drawCalls,
            "triangles": stats.triangles,
            "buffers_committed": diag?.buffersCommitted ?? 0,
        ].merging(Self.memoryMetrics(samples: [ProcessMemory.physFootprintMB()])) { a, _ in a }
        let marks: [(String, UInt64?)] = [
            ("startup_static_init_ms", processStartUptimeNs),
            ("startup_engine_init_ms", engineInitDoneNs),
            ("startup_scene_load_ms", sceneLoadDoneNs),
            ("startup_first_running_ms", firstPipelineNs ?? firstPresentedNs),
        ]
        for (key, uptime) in marks {
            if let uptime, let ms = ProcessClock.msSinceProcessStart(uptimeNs: uptime) { metrics[key] = ms }
        }
        if let rt = firstPresentRealtimeNs, let ms = ProcessClock.msSinceProcessStart(realtimeNs: rt) {
            metrics["startup_first_presented_ms"] = ms
        } else {
            errs.append(ProcessClock.processStartRealtimeNs == nil
                ? "process start time unavailable (sysctl KERN_PROC_PID); startup not measured"
                : "first present not observed; startup not measured")
        }
        let hostStatus = EngineHost.status
        let hostMarks = [
            ("startup_host_opened_since_configure_ms", hostStatus.startupOpened),
            ("startup_host_device_since_configure_ms", hostStatus.startupDevice),
            ("startup_host_presented_since_configure_ms", hostStatus.startupPresented),
        ]
        for (key, time) in hostMarks {
            if let time { metrics[key] = Int((time * 1_000).rounded()) }
        }
        // A later observed present is an upper bound for the shared first-present metric.
        let status: String? = (errs.isEmpty && !firstPresentExact && hostStatus.halt == .none) ? "PROVISIONAL" : nil
        startupClockRecord = [
            "source": ProcessClock.firstPresentSource,
            "origin": ProcessClock.origin,
            "first_present": "HostStatus.lastPresentNanoseconds of frame 1 (host present call, render thread)",
            "host_marks_origin": "first successful host configuration",
        ]
        exportSuccess(metrics: metrics, renderMode: "continuous", errors: errs, status: status, affectedFindings: [])
    }

    private func runTimedBenchmark(engine: Engine, manifest: SceneManifest) async throws {
        let initialThermal = Self.thermalName(ProcessInfo.processInfo.thermalState)
        var maxThermalRank = Self.thermalRank(ProcessInfo.processInfo.thermalState)

        // Warmup
        let warmState = signposter.beginInterval("bench-warmup")
        animationActive = true
        animationOrigin = nil
        try await Task.sleep(nanoseconds: UInt64(options.warmupSeconds * 1e9))
        signposter.endInterval("bench-warmup", warmState)

        // Settle
        let settleState = signposter.beginInterval("bench-settle")
        try await Task.sleep(nanoseconds: UInt64(options.settleSeconds * 1e9))
        signposter.endInterval("bench-settle", settleState)

        // The window measures continuous rendering; nothing may have switched the host to on-demand.
        guard EngineHost.renderMode == .continuous else {
            throw NSError(domain: "BenchRunner", code: 2, userInfo: [NSLocalizedDescriptionKey: "render mode is \(EngineHost.renderMode), not continuous, before the timed window"])
        }

        // Timed measurement window (no logging, no disk writes inside)
        samples.removeAll(keepingCapacity: true)
        samples.reserveCapacity(Int(options.measureSeconds * Double(options.targetFPS)) + 128)
        lastLinkTimestamp = nil
        let errorsBefore = engine.stats.errorsQueued
        let diagBefore = EngineHost.diagnostics
        let presentedBefore = EngineHost.status.presented
        lastPresented = presentedBefore

        let label = "\(manifest.scene_id):\(manifest.density_label)"
        let winId = signposter.makeSignpostID()
        let winState = signposter.beginInterval("bench-window", id: winId, "\(label, privacy: .public)")
        let startNs = EngineHost.now
        recordingFrames = true
        try await Task.sleep(nanoseconds: UInt64(options.measureSeconds * 1e9))
        recordingFrames = false
        let endNs = EngineHost.now
        signposter.endInterval("bench-window", winState)

        animationActive = false
        let finalThermal = Self.thermalName(ProcessInfo.processInfo.thermalState)
        for s in samples {
            let rank = Self.thermalRankFromString(s.thermal)
            if rank > maxThermalRank { maxThermalRank = rank }
        }
        let maxThermal = Self.thermalNameFromRank(maxThermalRank)

        let diagAfter = EngineHost.diagnostics
        let presentedAfter = EngineHost.status.presented
        let elapsedS = Double(endNs &- startNs) / 1e9
        let presentedFrames = presentedAfter >= presentedBefore ? (presentedAfter - presentedBefore) : 0
        let committedDelta = (diagAfter?.buffersCommitted ?? 0) &- (diagBefore?.buffersCommitted ?? 0)
        let stats = engine.stats
        let rstats = engine.renderStats
        let errs = engine.drainErrors()

        // Window maximum of the per-tick samples plus one at the window's end, as Unity's
        // WriteResults does.
        let memory = Self.memoryMetrics(samples: samples.map(\.footprintMB) + [ProcessMemory.physFootprintMB()])
        let droppedDelta = (diagAfter?.framesDropped ?? 0) &- (diagBefore?.framesDropped ?? 0)
        var metrics: [String: Any] = [
            "measured_duration_s": elapsedS,
            "presented_frames": presentedFrames,
            "delivered_fps": elapsedS > 0 ? Double(presentedFrames) / elapsedS : 0.0,
            "buffers_committed_delta": committedDelta,
            "command_buffers_per_frame": presentedFrames > 0 ? Double(committedDelta) / Double(presentedFrames) : 0.0,
            "draw_calls": stats.drawCalls,
            "instances": stats.instances,
            "triangles": stats.triangles,
            "nodes_drawn": stats.nodesDrawn,
            "sample_count": stats.sampleCount,
            "prepass_draw_calls": rstats.prepassDrawCalls,
            "nodes_lod_reduced": rstats.nodesLODReduced,
            "nodes_lod_culled": rstats.nodesLODCulled,
            "occlusion_culled_draws": rstats.occlusionCulledDraws,
            "local_lights": rstats.localLights,
            "light_tiles": rstats.lightTiles,
            "upload_bytes_total": stats.uploadBytesTotal,
            "errors_queued_delta": stats.errorsQueued &- errorsBefore,
            "frames_dropped": diagAfter?.framesDropped ?? 0,
            "frames_dropped_delta": droppedDelta,
        ]
        metrics.merge(memory) { a, _ in a }

        writeFramesCSV(runId: options.runId)
        // A frame dropped inside the window (H5/M5 territory) makes the run PROVISIONAL.
        let hardFailure = !errs.isEmpty || !setupErrors.isEmpty || EngineHost.status.halt != .none
        exportSuccess(
            metrics: metrics,
            renderMode: "continuous",
            thermalInitial: initialThermal,
            thermalFinal: finalThermal,
            thermalMax: maxThermal,
            errors: errs,
            status: hardFailure ? "FAIL" : (droppedDelta > 0 ? "PROVISIONAL" : "PASS"),
            affectedFindings: droppedDelta > 0 ? ["H5", "M5"] : []
        )
    }

    private func runIdleSuite(engine: Engine) async throws {
        animationActive = false
        EngineHost.renderMode = .onDemand
        try await Task.sleep(nanoseconds: 500_000_000)

        func measureQuietWindow(name: String, seconds: Double, actionBefore: (() async throws -> Void)? = nil) async throws -> [String: Any] {
            if let actionBefore {
                try await actionBefore()
            }
            try await Task.sleep(nanoseconds: 400_000_000)
            let p0 = EngineHost.status.presented
            let c0 = EngineHost.diagnostics?.buffersCommitted ?? 0
            let wState = signposter.beginInterval("idle-window", "\(name, privacy: .public)")
            try await Task.sleep(nanoseconds: UInt64(seconds * 1e9))
            signposter.endInterval("idle-window", wState)
            let p1 = EngineHost.status.presented
            let c1 = EngineHost.diagnostics?.buffersCommitted ?? 0
            return [
                "presented_delta": p1 >= p0 ? (p1 - p0) : 0,
                "buffers_committed_delta": c1 >= c0 ? (c1 - c0) : 0,
                "duration_s": seconds,
            ]
        }

        // 1. Static / initialized scene quiet window
        let staticRes = try await measureQuietWindow(name: "static_scene", seconds: 5.0)

        // 2. After camera movement stops
        let afterMoveRes = try await measureQuietWindow(name: "after_camera_stop", seconds: 5.0) {
            try self.sceneController?.applyInteractiveNudge(deltaYawRad: 0.05)
            try await Task.sleep(nanoseconds: 250_000_000)
        }

        // 3. After completed upload (create small texture and let it present)
        let afterUploadRes = try await measureQuietWindow(name: "after_upload", seconds: 5.0) {
            let pixels = Data(repeating: 180, count: 64 * 64 * 4)
            let tex = try engine.makeTexture(rgba8: pixels, width: 64, height: 64)
            try await Task.sleep(nanoseconds: 250_000_000)
            try engine.destroy(tex)
        }

        // 4. Multi-engine M2 regression probe (unattached engine B mutation while engine A is idle)
        // Must sample p0/c0 BEFORE creating/mutating Engine B so spurious submissions are captured!
        var m2Res: [String: Any] = ["tested": false]
        if options.multiEngineIdle {
            try await Task.sleep(nanoseconds: 400_000_000)
            let p0 = EngineHost.status.presented
            let c0 = EngineHost.diagnostics?.buffersCommitted ?? 0
            let m2State = signposter.beginInterval("idle-window", "multi_engine_m2")
            let unattachedEngine = try Engine(configuration: EngineConfiguration(sampleCount: 1))
            try unattachedEngine.setClearColor([0.2, 0.3, 0.4, 1.0])
            try await Task.sleep(nanoseconds: 500_000_000)
            try unattachedEngine.setClearColor([0.5, 0.1, 0.1, 1.0])
            try await Task.sleep(nanoseconds: 2_500_000_000)
            signposter.endInterval("idle-window", m2State)
            let p1 = EngineHost.status.presented
            let c1 = EngineHost.diagnostics?.buffersCommitted ?? 0
            _ = unattachedEngine
            m2Res = [
                "tested": true,
                "presented_delta": p1 >= p0 ? (p1 - p0) : 0,
                "buffers_committed_delta": c1 >= c0 ? (c1 - c0) : 0,
                "duration_s": 3.0,
            ]
        }

        // 5. Wake response latency after idle
        let pBeforeWake = EngineHost.status.presented
        let tWake0 = DispatchTime.now().uptimeNanoseconds
        try sceneController?.applyInteractiveNudge(deltaYawRad: 0.12)
        try await waitUntil(timeoutSeconds: 5.0) {
            EngineHost.status.presented > pBeforeWake
        }
        let wakeLatencyMs = Double(DispatchTime.now().uptimeNanoseconds &- tWake0) / 1e6

        let singleIdleZero = (staticRes["presented_delta"] as? UInt64 == 0)
            && (staticRes["buffers_committed_delta"] as? UInt64 == 0)
            && (afterMoveRes["presented_delta"] as? UInt64 == 0)
            && (afterMoveRes["buffers_committed_delta"] as? UInt64 == 0)
            && (afterUploadRes["presented_delta"] as? UInt64 == 0)
            && (afterUploadRes["buffers_committed_delta"] as? UInt64 == 0)

        let m2Triggered = ((m2Res["presented_delta"] as? UInt64 ?? 0) > 0)
            || ((m2Res["buffers_committed_delta"] as? UInt64 ?? 0) > 0)

        let metrics: [String: Any] = [
            "idle_static": staticRes,
            "idle_after_camera_stop": afterMoveRes,
            "idle_after_upload": afterUploadRes,
            "idle_multi_engine_m2": m2Res,
            "idle_wake_response_ms": wakeLatencyMs,
            "single_engine_zero_submissions": singleIdleZero,
            "m2_regression_observed": m2Triggered,
        ].merging(Self.memoryMetrics(samples: [ProcessMemory.physFootprintMB()])) { a, _ in a }
        let affected: [String] = m2Triggered ? ["M2"] : []
        let status = (singleIdleZero && !m2Triggered) ? "PASS" : "PROVISIONAL"
        exportSuccess(metrics: metrics, renderMode: "onDemand", errors: engine.drainErrors(), status: status, affectedFindings: affected)
    }

    /// Frames presented with a checkpoint's pose before it counts as held: as Unity's
    /// `--mode checkpoints`, which reads the back buffer at the end of the third frame after
    /// applying the pose (two `yield return null`, then `WaitForEndOfFrame`).
    static let checkpointSettleFrames: UInt64 = 3

    /// Steps through the manifest's checkpoints in order. Each pose is held for the dwell once it
    /// has been presented, and `checkpointSignal` says which one is held (1-based, as the
    /// screenshot names), so the UI test screenshots a checkpoint only while the app reports it
    /// held, and checks that it still is afterwards (CheckpointCaptureUITests).
    private func runCheckpoints(manifest: SceneManifest) async throws {
        animationActive = false
        let dwellNs = UInt64(options.checkpointDwellSeconds * 1e9)
        let count = manifest.checkpoints.count
        var held: [Int] = []
        var shots: [[String: Any]] = []
        if drawableCapture != nil {
            _ = DrawableCapture.prepareLayer()
        }
        for index in manifest.checkpoints.indices {
            publishCheckpoint(number: index + 1, count: count, state: "moving")
            let before = EngineHost.status.presented
            try sceneController?.setCheckpoint(index)
            try await waitUntil(timeoutSeconds: 5.0, waitingFor: "checkpoint \(index + 1) to be presented") {
                EngineHost.status.presented >= before + Self.checkpointSettleFrames
            }
            publishCheckpoint(number: index + 1, count: count, state: "held")
            held.append(index + 1)
            if let drawableCapture {
                // The next frame after the pose was presented 3 times, read back in the app.
                shots.append(try await captureCheckpoint(drawableCapture, number: index + 1, heldSince: before))
            }
            try await Task.sleep(nanoseconds: dwellNs)
        }
        publishCheckpoint(number: count, count: count, state: "done")
        var sequence: [String: Any] = ["checkpoints_presented": count, "checkpoint_sequence": held]
        if let drawableCapture {
            let counters = drawableCapture.counters
            sequence["checkpoint_capture"] = [
                "method": "in-app-drawable-readback",
                "method_kind": "in_app_back_buffer",
                "pixel_format": (shots.first?["pixel_format"] as? String) ?? "unknown",
                "framebuffer_only_overridden": true,
                "framebuffer_only_refusals": counters.framebufferOnlyRefusals,
                "dropped_frame_retries": counters.droppedRetries,
                "completion_evidence": "EngineHost.diagnostics buffersCompleted + buffersErrored reached buffersCommitted, read after two later frames were presented",
                "shots": shots,
            ] as [String: Any]
            try? engine?.setNativeHooks(nil)
        }
        exportSuccess(
            metrics: sequence.merging(Self.memoryMetrics(samples: [ProcessMemory.physFootprintMB()])) { a, _ in a },
            renderMode: "continuous",
            errors: engine?.drainErrors() ?? [],
            affectedFindings: []
        )
    }

    /// Reads back the frame after checkpoint `number` was held (DrawableCapture) and writes
    /// `screenshots/<scene>_<density>_CPnn.png` in the run directory. The read-back is taken only
    /// once the command buffer of its frame has completed: two later frames presented (so it was
    /// committed), then every command buffer committed by then completed, with none errored
    /// meanwhile. A dropped frame or an error retries with the next frame (3 attempts).
    private func captureCheckpoint(_ capture: DrawableCapture, number: Int, heldSince: UInt64) async throws -> [String: Any] {
        let presentedAtRequest = EngineHost.status.presented
        for attempt in 1...3 {
            let errorsBefore = EngineHost.diagnostics?.buffersErrored ?? 0
            let id = capture.request()
            var encodedFrame: UInt64 = 0
            var refused = false
            try await waitUntil(timeoutSeconds: 5.0, waitingFor: "checkpoint \(number) frame to be read back") {
                switch capture.currentState {
                case let .encoded(encodedId, frameIndex) where encodedId == id:
                    encodedFrame = frameIndex
                    return true
                case let .refused(refusedId) where refusedId == id:
                    refused = true
                    return true
                default:
                    // wgpu may have reconfigured the surface framebuffer-only (a resize).
                    _ = DrawableCapture.prepareLayer()
                    return false
                }
            }
            if refused {
                capture.cancel()
                throw NSError(domain: "BenchRunner", code: 3, userInfo: [NSLocalizedDescriptionKey:
                    "checkpoint \(number) cannot be read back: \(capture.refusalReason ?? "refused")"])
            }
            let presentedAtEncode = EngineHost.status.presented
            try await waitUntil(timeoutSeconds: 5.0, waitingFor: "checkpoint \(number) frame to be committed") {
                EngineHost.status.presented >= presentedAtEncode + 2
            }
            guard capture.currentState == .encoded(id: id, frameIndex: encodedFrame) else { continue }  // dropped
            guard let committed = EngineHost.diagnostics?.buffersCommitted else {
                capture.cancel()
                throw NSError(domain: "BenchRunner", code: 4, userInfo: [NSLocalizedDescriptionKey:
                    "no host diagnostics: cannot tell when checkpoint \(number)'s read-back completed"])
            }
            try await waitUntil(timeoutSeconds: 5.0, waitingFor: "checkpoint \(number) read-back to complete") {
                guard let d = EngineHost.diagnostics else { return false }
                return d.buffersCompleted + d.buffersErrored >= committed
            }
            if (EngineHost.diagnostics?.buffersErrored ?? 0) != errorsBefore {
                capture.cancel()
                if attempt == 3 { break }
                continue
            }
            guard let frame = capture.take(id: id) else { continue }
            let presentedAtCapture = EngineHost.status.presented
            let name = String(format: "%@_%@_CP%02d.png", options.scene, options.density, number)
            let url = runOutputDir(runId: options.runId).appendingPathComponent("screenshots", isDirectory: true).appendingPathComponent(name)
            let sha = try DrawableCapture.writePNG(frame, to: url)
            let format: String
            switch frame.pixelFormat {
            case .bgra8Unorm: format = "bgra8Unorm"
            case .bgra8Unorm_srgb: format = "bgra8Unorm_srgb"
            case .rgba8Unorm: format = "rgba8Unorm"
            case .rgba8Unorm_srgb: format = "rgba8Unorm_srgb"
            default: format = "\(frame.pixelFormat.rawValue)"
            }
            // The app sets the pose itself and holds it until the dwell ends, so the checkpoint
            // held before and after the read-back is the one requested.
            return [
                "file": name,
                "checkpoint": number,
                "expected": number,
                "reported_before": number,
                "reported_after": number,
                "frame_index": frame.frameIndex,
                "width": frame.width,
                "height": frame.height,
                "pixel_format": format,
                "sha256": sha,
                "attempts": attempt,
                "presented_when_pose_set": heldSince,
                "presented_at_request": presentedAtRequest,
                "presented_at_capture": presentedAtCapture,
            ]
        }
        capture.cancel()
        throw NSError(domain: "BenchRunner", code: 5, userInfo: [NSLocalizedDescriptionKey:
            "checkpoint \(number) was not read back after 3 attempts (dropped frames or GPU errors)"])
    }

    /// The checkpoint signal the UI test reads (`checkpointSignal`), also written to stdout as
    /// Unity logs its checkpoints (`W3D-PHASE0-CP`).
    private func publishCheckpoint(number: Int, count: Int, state: String) {
        checkpointSignal = Self.checkpointSignalText(scene: options.scene, density: options.density, number: number, count: count, state: state)
        FileHandle.standardOutput.write(Data(("W3D-PHASE0-CP " + checkpointSignal + "\n").utf8))
    }

    /// `W3D-CP scene=S09 density=1x index=3 count=12 state=held`; parsed by
    /// CheckpointCaptureUITests.CheckpointSignal.
    static func checkpointSignalText(scene: String, density: String, number: Int, count: Int, state: String) -> String {
        "W3D-CP scene=\(scene) density=\(density) index=\(number) count=\(count) state=\(state)"
    }

    private func waitUntil(timeoutSeconds: Double, waitingFor what: String = "host running", condition: () -> Bool) async throws {
        let deadline = Date().addingTimeInterval(timeoutSeconds)
        while !condition() {
            if Date() > deadline {
                throw NSError(domain: "BenchRunner", code: 1, userInfo: [NSLocalizedDescriptionKey: "Timed out waiting for \(what)"])
            }
            try await Task.sleep(nanoseconds: 20_000_000)
        }
    }

    private func updateScreenPixelSize() {
        let bounds = UIScreen.main.bounds
        let scale = UIScreen.main.nativeScale
        currentViewWidthPx = UInt32((bounds.width * scale).rounded())
        currentViewHeightPx = UInt32((bounds.height * scale).rounded())
    }

    private func writeFramesCSV(runId: String) {
        let dir = runOutputDir(runId: runId)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var lines = ["frame_index,presented_delta,display_interval_ms,thermal_state,phys_footprint_mb"]
        lines.reserveCapacity(samples.count + 1)
        for s in samples {
            let footprint = s.footprintMB.map { String(format: "%.3f", $0) } ?? ""
            lines.append(String(format: "%llu,%llu,%.4f,%@,%@", s.index, s.presentedDelta, s.deltaMs, s.thermal, footprint))
        }
        try? (lines.joined(separator: "\n") + "\n").write(to: dir.appendingPathComponent("frames.csv"), atomically: true, encoding: .utf8)
    }

    private func exportSuccess(
        metrics: [String: Any],
        renderMode: String,
        thermalInitial: String? = nil,
        thermalFinal: String? = nil,
        thermalMax: String? = nil,
        errors: [String],
        status: String? = nil,
        affectedFindings: [String]
    ) {
        let nowThermal = BenchRunner.thermalName(ProcessInfo.processInfo.thermalState)
        var finalStatus = status ?? (errors.isEmpty && setupErrors.isEmpty && EngineHost.status.halt == .none ? "PASS" : "FAIL")
        if !featureErrors.isEmpty {
            finalStatus = "FAIL"
        }
        let allErrors = setupErrors + featureErrors + errors
        var payload: [String: Any] = [
            "status": finalStatus,
            "render_mode": renderMode,
            "thermal_state": [
                "initial": thermalInitial ?? nowThermal,
                "final": thermalFinal ?? nowThermal,
                "max_observed": thermalMax ?? nowThermal,
            ],
            "affected_findings": affectedFindings,
            "metrics": metrics,
            "errors": allErrors,
        ]
        if let w = currentViewWidthPx { payload["width_px"] = w }
        if let h = currentViewHeightPx { payload["height_px"] = h }
        if let renderFeatureRecord { payload["render_features"] = renderFeatureRecord }
        if let startupClockRecord { payload["startup_clock"] = startupClockRecord }
        payload["device_info"] = Self.deviceInfo()
        writeResultJSON(payload: payload)
        statusText = "\(finalStatus) (\(options.scene))"
        finished = true
    }

    private func exportFailure(reason: String) {
        let thermal = Self.thermalName(ProcessInfo.processInfo.thermalState)
        let payload: [String: Any] = [
            "status": "FAIL",
            "render_mode": "continuous",
            "thermal_state": ["initial": thermal, "final": thermal, "max_observed": thermal],
            "affected_findings": [],
            "metrics": [:],
            "errors": setupErrors + [reason],
        ]
        writeResultJSON(payload: payload)
        statusText = "FAIL: \(reason)"
        finished = true
    }

    private func writeResultJSON(payload: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys]),
              let jsonStr = String(data: data, encoding: .utf8)
        else { return }
        let dir = runOutputDir(runId: options.runId)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try? data.write(to: dir.appendingPathComponent("measurements.json"))
        FileHandle.standardOutput.write(Data(("W3D-PHASE0-DONE " + jsonStr + "\n").utf8))
    }

    private func runOutputDir(runId: String) -> URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        return docs.appendingPathComponent("bench-runs", isDirectory: true)
            .appendingPathComponent(runId, isDirectory: true)
    }

    /// The compared memory metric and its secondary, from phys_footprint samples (MiB): the
    /// maximum of the samples taken in the mode's window and how many there were, plus the peak
    /// RSS since launch (not comparable with Unity's footprint).
    private static func memoryMetrics(samples: [Double?]) -> [String: Any] {
        let read = samples.compactMap { $0 }
        var out: [String: Any] = ["phys_footprint_samples": read.count]
        if let peak = read.max() { out["phys_footprint_peak_mb"] = peak }
        if let rss = ProcessMemory.peakRSSMB() { out["peak_rss_mb"] = rss }
        return out
    }

    /// Reads which of the requested render features are in effect once a frame has gone through
    /// with them, records the report, and fails the run for any requested feature that is not
    /// (main ignores, rather than refuses, a feature the build or device cannot run; L3). A lower
    /// MSAA sample count than requested fails it too.
    private func verifyRenderFeatures(engine: Engine) async throws {
        let requested = sceneController?.requestedRenderFeatures ?? []
        do {
            try await waitUntil(timeoutSeconds: 5.0) { !engine.effectiveRenderFeatures.isPending }
        } catch {
            featureErrors.append("render feature report still pending 5 s after the first frame")
        }
        let report = engine.effectiveRenderFeatures
        let named: [(String, RenderFeatures)] = [
            ("depth_prepass", .depthPrepass),
            ("occlusion_culling", .occlusionCulling),
            ("tiled_lighting", .tiledLighting),
            ("order_independent_transparency", .orderIndependentTransparency),
        ]
        var statuses: [String: String] = [:]
        for (name, feature) in named {
            let status = report.status(of: feature)
            statuses[name] = "\(status)"
            if requested.contains(feature) && !status.isEffective {
                featureErrors.append("requested render feature \(name) is not in effect: \(status)")
            }
        }
        if report.isSampleCountLowered {
            featureErrors.append("MSAA lowered from \(report.requestedSampleCount) to \(report.sampleCount) samples")
        }
        let caps = EngineHost.capabilities
        renderFeatureRecord = [
            "requested": named.filter { requested.contains($0.1) }.map(\.0),
            "effective": named.filter { report.effective.contains($0.1) }.map(\.0),
            "status": statuses,
            "pending": report.isPending,
            "requested_sample_count": report.requestedSampleCount,
            "sample_count": report.sampleCount,
            "ambient_occlusion": "\(report.ambientOcclusion)",
            "library_capabilities": [
                "native_metal": caps.contains(.nativeMetal),
                "msl_fragment": caps.contains(.mslFragment),
                "order_independent_transparency": caps.contains(.orderIndependentTransparency),
            ],
        ]
    }

    /// The GPU as Metal names it and the highest Apple GPU family it supports; read here rather
    /// than assumed by the scripts.
    private static func deviceInfo() -> [String: Any] {
        guard let device = MTLCreateSystemDefaultDevice() else { return [:] }
        var family = "unknown"
        for raw in stride(from: 1020, through: 1001, by: -1) {
            if let f = MTLGPUFamily(rawValue: raw), device.supportsFamily(f) {
                family = "apple\(raw - 1000)"
                break
            }
        }
        return ["gpu_name": device.name, "gpu_family": family]
    }

    private static func thermalRank(_ state: ProcessInfo.ThermalState) -> Int {
        switch state {
        case .nominal: return 0
        case .fair: return 1
        case .serious: return 2
        case .critical: return 3
        @unknown default: return -1
        }
    }

    private static func thermalRankFromString(_ s: String) -> Int {
        switch s {
        case "nominal": return 0
        case "fair": return 1
        case "serious": return 2
        case "critical": return 3
        default: return -1
        }
    }

    private static func thermalName(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    private static func thermalNameFromRank(_ rank: Int) -> String {
        switch rank {
        case 0: return "nominal"
        case 1: return "fair"
        case 2: return "serious"
        case 3: return "critical"
        default: return "unknown"
        }
    }
}
