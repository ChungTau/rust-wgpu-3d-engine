import Foundation
import QuartzCore
import SwiftUI
import WGPU3DEngine

struct FixedSceneView: View {
    @StateObject private var benchmark = FixedSceneBenchmark()

    var body: some View {
        Group {
            if let engine = benchmark.engine {
                EngineView(engine: engine)
                    .cameraControls(false)
                    .preferredFrameRateRange(CAFrameRateRange(minimum: 60, maximum: 60, preferred: 60))
                    .onFrame { benchmark.tick($0) }
            } else {
                Color.black
            }
        }
        .ignoresSafeArea()
        .task { await benchmark.run() }
    }
}

@MainActor
private final class FixedSceneBenchmark: ObservableObject {
    private static let warmupFrames: UInt64 = 192
    private static let steadyFrames: UInt64 = 256
    private static let pollNanoseconds: UInt64 = 50_000_000
    private static let stablePolls = 5

    let engine: Engine?
    private var scene: DemoScene?
    private let overlay = NativeOverlay(fixedTime: 0)
    private var setupError: String?
    private var didRun = false
    private var lastTick: Tick?
    private var invalidTick = false
    private var lastObserved: Sample?

    init() {
        do {
            try EngineHost.configure(HostConfiguration(renderMode: .continuous,
                                                       immediateSize: DemoScene.immediateSize))
            let engine = try Engine(configuration: EngineConfiguration(sampleCount: 4, uploadBudget: 0))
            scene = try DemoScene(engine: engine) // Its initial pose and camera are the workload.
            try engine.setNativeHooks(overlay)
            self.engine = engine
        } catch {
            setupError = String(describing: error)
            engine = nil
        }
    }

    private struct Tick: Equatable, Encodable {
        var index: UInt64
        var displaySeconds: Double
        var hostNanoseconds: UInt64
    }

    private struct Sample: Equatable, Encodable {
        var status: HostStatus
        var diagnostics: Diagnostics
        var stats: EngineStats
        var renderStats: RenderStats
        var features: UInt32
        var native: NativeOverlay.Snapshot
        var tick: Tick

        var drained: Bool {
            diagnostics.framesInFlight == 0
                && diagnostics.buffersScheduled == diagnostics.buffersCommitted
                && diagnostics.buffersCompleted == diagnostics.buffersCommitted
        }

        var hasTimings: Bool {
            let r = renderStats
            return r.frameCPUMicrosecondsP50 > 0 && r.frameCPUMicrosecondsP95 >= r.frameCPUMicrosecondsP50
                && r.frameGPUMicrosecondsP50 > 0 && r.frameGPUMicrosecondsP95 >= r.frameGPUMicrosecondsP50
        }

        func matchesDrainedRenderState(_ other: Sample) -> Bool {
            // The current host can still send display-link callbacks while on demand.
            status == other.status && diagnostics == other.diagnostics && stats == other.stats
                && renderStats == other.renderStats && features == other.features && native == other.native
        }

        func matchesWorkload(_ other: Sample) -> Bool {
            stats.drawCalls == other.stats.drawCalls
                && stats.triangles == other.stats.triangles
                && stats.instances == other.stats.instances
                && stats.nodesDrawn == other.stats.nodesDrawn
                && stats.commandsApplied == other.stats.commandsApplied
                && native.sizeChanges == other.native.sizeChanges
                && native.width == other.native.width && native.height == other.native.height
                && native.tileShaders == other.native.tileShaders
        }
    }

    private struct Record: Encodable {
        let schemaVersion = 1
        let workload = "ios-demo-initial-pose-v1"
        let requestedRefreshHz = 60
        let timingRingCapacity = 128
        let cpuSamples = 128
        let timingUnit = "microseconds"
        let cpuMethod = "render-thread encode and admitted frame section, excluding drawable wait"
        // The public ABI provides GPU percentiles without exposing the constituent samples or clocks.
        let gpuMethod = "host frame timing"
        let gpuClock = "unknown"
        let gpuProvisional = true
        let gpuSampleCounts: [String: Int?] = ["accepted": nil, "metal": nil, "handlerSpan": nil]
        let status = "PASS"
        var runID: String
        var library: String
        var abi: UInt32
        var prewarm: String
        var stableDrainPolls: Int
        var drainPollNanoseconds: UInt64
        var startedHostNanoseconds: UInt64
        var reachedTargetHostNanoseconds: UInt64
        var drainedHostNanoseconds: UInt64
        var steadyPresentations: UInt64
        var steadyTicks: UInt64
        var activeTicks: UInt64
        var steadyUploadBytes: UInt64
        var steadyCommitted: UInt64
        var steadyCompleted: UInt64
        var warm: Sample
        var steady: Sample
    }

    private struct Failure: Encodable {
        let schemaVersion = 1
        let status = "FAIL"
        var runID: String
        var reason: String
    }

    private struct ProbeError: Error, CustomStringConvertible {
        var description: String
        init(_ description: String) { self.description = description }
    }

    func tick(_ frame: FrameInfo) {
        if let lastTick, frame.index != lastTick.index + 1 || frame.timestamp <= lastTick.displaySeconds
            || frame.hostTime <= lastTick.hostNanoseconds {
            invalidTick = true
        }
        lastTick = Tick(index: frame.index, displaySeconds: frame.timestamp, hostNanoseconds: frame.hostTime)
    }

    func run() async {
        guard !didRun else { return }
        didRun = true
        let environment = ProcessInfo.processInfo.environment
        let runID = UUID(uuidString: environment["W3D_FIXED_SCENE_RUN_ID"] ?? "") ?? UUID()
        do {
            guard let engine else { throw ProbeError(setupError ?? "engine did not initialize") }
            _ = try await waitForFrames(engine, atLeast: Self.warmupFrames, matching: nil)
            let warm = try await stopAndDrain(engine, matching: nil)
            let start = EngineHost.now
            EngineHost.renderMode = .continuous
            guard EngineHost.renderMode == .continuous else { throw ProbeError("cannot resume rendering") }
            let target = try await waitForFrames(engine, atLeast: warm.status.presented + Self.steadyFrames,
                                                 matching: warm)
            let reachedTarget = EngineHost.now
            let steady = try await stopAndDrain(engine, matching: warm)
            let drained = EngineHost.now
            let frames = steady.status.presented - warm.status.presented
            let ticks = steady.tick.index - warm.tick.index
            let committed = steady.diagnostics.buffersCommitted - warm.diagnostics.buffersCommitted
            let completed = steady.diagnostics.buffersCompleted - warm.diagnostics.buffersCompleted
            guard frames >= Self.steadyFrames, ticks >= frames, committed == completed, completed >= frames,
                  steady.native.encoded - warm.native.encoded == Int(frames),
                  steady.stats.framesEncoded - warm.stats.framesEncoded == frames,
                  steady.status.lastPresentNanoseconds > warm.status.lastPresentNanoseconds,
                  drained > reachedTarget, reachedTarget > start else {
                throw ProbeError("incomplete steady-state draw, tick, or completion evidence")
            }
            try write(Record(runID: runID.uuidString, library: EngineHost.version, abi: EngineHost.abiVersion,
                             prewarm: environment["W3D_PREWARM"] == "0" ? "disabled" : "enabled",
                             stableDrainPolls: Self.stablePolls, drainPollNanoseconds: Self.pollNanoseconds,
                             startedHostNanoseconds: start, reachedTargetHostNanoseconds: reachedTarget,
                             drainedHostNanoseconds: drained, steadyPresentations: frames, steadyTicks: ticks,
                             activeTicks: target.tick.index - warm.tick.index,
                             steadyUploadBytes: steady.stats.uploadBytesTotal - warm.stats.uploadBytesTotal,
                             steadyCommitted: committed, steadyCompleted: completed, warm: warm, steady: steady),
                      runID: runID)
        } catch {
            EngineHost.renderMode = .onDemand
            let failure = Failure(runID: runID.uuidString, reason: String(describing: error))
            do {
                try write(failure, runID: runID)
            } catch {
                print("W3D-FIXED FAIL \(failure.reason). Cannot write evidence: \(error)")
            }
        }
    }

    private func write(_ record: some Encodable, runID: UUID) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(record)
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("W3DFixedScene-\(runID.uuidString).json")
        try data.write(to: url, options: .atomic)
        print("W3D-FIXED \(String(decoding: data, as: UTF8.self))")
    }

    private func observe(_ engine: Engine, matching baseline: Sample?) throws -> Sample? {
        let status = EngineHost.status
        let errors = engine.drainErrors()
        guard status.halt == .none, !invalidTick, errors.isEmpty else {
            throw ProbeError("host, display tick, or renderer failure: \(errors)")
        }
        if let baseline, status.surface != baseline.status.surface {
            throw ProbeError("surface changed after warmup")
        }
        guard status.state == .running, status.live, !status.drawableUnavailable,
              status.presented > 0, let tick = lastTick, let diagnostics = EngineHost.diagnostics else {
            if baseline != nil { throw ProbeError("surface stopped running after warmup") }
            return nil
        }
        let sample = Sample(status: status, diagnostics: diagnostics, stats: engine.stats,
                            renderStats: engine.renderStats, features: engine.renderFeatures.rawValue,
                            native: overlay.snapshot, tick: tick)
        let d = diagnostics
        let s = sample.stats
        let r = sample.renderStats
        let n = sample.native
        guard d.halt == .none, s.errorsQueued == 0, d.commitsAfterClose == 0,
              d.commitsOutsideSections == 0, d.createdAfterClose == 0, d.admissionsRefused == 0,
              d.buffersErrored == 0, d.deviceLosses == 0, d.handlerFailures == 0,
              d.handlersAfterLetGo == 0, d.unseen == 0, d.forwarded == 0, d.missingReason == 0,
              d.surfacesDropped == 0, d.surfacesDroppedWithError == 0, d.surfacesRetained == 0,
              d.epochsClosedOut == 0, d.framesDropped == 0, s.framesDropped == 0,
              n.error == nil, n.dropped == 0 else {
            throw ProbeError("renderer, native overlay, or lifecycle error: \(n.error ?? d.jsonString)")
        }
        guard d.devices == 1, s.drawCalls > 0, s.sampleCount == 4, n.ready == 1,
              n.width > 0, n.height > 0 else { return nil }
        guard sample.features == 0, r.prepassDrawCalls == 0, r.ambientOcclusionPasses == 0,
              r.nodesLODCulled == 0, r.nodesLODReduced == 0, r.occlusionTestedInstances == 0,
              r.localLights == 0, r.lightTiles == 0, r.occlusionCulledDraws == 0,
              r.transparencyDrawCalls == 0 else { throw ProbeError("unexpected render feature") }
        if let previous = lastObserved {
            guard status.presented >= previous.status.presented,
                  status.lastPresentNanoseconds >= previous.status.lastPresentNanoseconds,
                  d.buffersCreated >= previous.diagnostics.buffersCreated,
                  d.buffersCommitted >= previous.diagnostics.buffersCommitted,
                  d.buffersScheduled >= previous.diagnostics.buffersScheduled,
                  d.buffersCompleted >= previous.diagnostics.buffersCompleted,
                  s.framesEncoded >= previous.stats.framesEncoded,
                  s.uploadBytesTotal >= previous.stats.uploadBytesTotal, n.encoded >= previous.native.encoded else {
                throw ProbeError("render counters regressed")
            }
        }
        if let baseline, !sample.matchesWorkload(baseline) {
            throw ProbeError("draw counts, drawable size, or scene commands changed after warmup")
        }
        lastObserved = sample
        return sample
    }

    private func waitForFrames(_ engine: Engine, atLeast minimum: UInt64,
                               matching baseline: Sample?) async throws -> Sample {
        let deadline = EngineHost.now + 30_000_000_000
        while EngineHost.now < deadline {
            if let sample = try observe(engine, matching: baseline), sample.status.presented >= minimum {
                return sample
            }
            try await Task.sleep(nanoseconds: Self.pollNanoseconds)
        }
        throw ProbeError("timed out waiting for \(minimum) presents; observed \(EngineHost.status.presented)")
    }

    private func stopAndDrain(_ engine: Engine, matching baseline: Sample?) async throws -> Sample {
        EngineHost.renderMode = .onDemand
        guard EngineHost.renderMode == .onDemand else { throw ProbeError("cannot stop continuous draws") }
        let deadline = EngineHost.now + 5_000_000_000
        var previous: Sample?
        var unchanged = 0
        var requestedPublication = false
        while EngineHost.now < deadline {
            if let sample = try observe(engine, matching: baseline), sample.drained, sample.hasTimings {
                // Wait until render counters and published timings settle.
                if requestedPublication {
                    unchanged = previous.map { sample.matchesDrainedRenderState($0) } == true ? unchanged + 1 : 0
                    if unchanged >= Self.stablePolls { return sample }
                    previous = sample
                } else {
                    // Wake the idle render pass to publish any trailing partial batch of timings.
                    EngineHost.renderMode = .onDemand
                    requestedPublication = true
                }
            } else {
                unchanged = 0
                previous = nil
                requestedPublication = false
            }
            try await Task.sleep(nanoseconds: Self.pollNanoseconds)
        }
        throw ProbeError("GPU work or timing publication did not settle")
    }
}
