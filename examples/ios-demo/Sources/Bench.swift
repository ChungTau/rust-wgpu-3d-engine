import Foundation
import os
import WGPU3DEngine

/// The sequence run with `--bench`: the demo scene rendered continuously with one optional pass
/// configuration at a time, each held for a fixed time. It measures nothing on the GPU itself:
/// every measured interval is an `os_signpost` interval named `bench-phase` (subsystem
/// `org.example.wgpu3d.demo`, category Points of Interest) whose message is the phase name, so a
/// Metal System Trace recorded in Instruments can attribute GPU time to each phase. The app also
/// logs one `bench-phase` record per phase (presented frames, the frame rate and the latest
/// counters) and ends with one line `W3D-BENCH DONE {json}` or `W3D-BENCH FAIL {json}`.
///
/// `--bench-phase NAME` runs that phase alone. Instruments keeps only the last few tens of
/// seconds of signposts in a Metal System Trace, so recording one trace per phase is the way to
/// attribute every phase.
@MainActor
struct Bench {
    let model: DemoModel
    /// The one phase to run (`--bench-phase`), or `nil` for all of them.
    var only: String?

    /// Seconds the scene runs continuously before the first configuration.
    static let warmUp: Double = 3
    /// Seconds each configuration runs before it is measured.
    static let settle: Double = 2
    /// Seconds each configuration is measured.
    static let measure: Double = 5

    private struct Phase {
        var name: String
        var features: RenderFeatures = []
        var ambientOcclusion = false
        var detail: DemoScene.Detail = .full
        var glass = false
        /// Adds the scene's local lights (``DemoScene/setLocalLights(_:)``).
        var lights = false
        /// Needs an Apple GPU's framebuffer fetch; skipped on the simulator.
        var appleGPUOnly = false
    }

    private static let phases: [Phase] = [
        Phase(name: "baseline"),
        Phase(name: "depth-prepass", features: .depthPrepass),
        Phase(name: "ambient-occlusion", ambientOcclusion: true),
        Phase(name: "lod-coarse", detail: .coarse),
        Phase(name: "occlusion-culling", features: .occlusionCulling),
        Phase(name: "tiled-lighting", features: .tiledLighting),
        Phase(name: "local-lights", lights: true),
        Phase(name: "tiled-local-lights", features: .tiledLighting, lights: true),
        Phase(name: "glass-sorted", glass: true),
        Phase(name: "glass-oit", features: .orderIndependentTransparency, glass: true,
              appleGPUOnly: true),
        Phase(name: "all", features: [.depthPrepass, .occlusionCulling, .tiledLighting,
                                      .orderIndependentTransparency],
              ambientOcclusion: true, glass: true),
        Phase(name: "baseline-again"),
    ]

    func run() async {
        guard let engine = model.engine, let scene = model.scene else {
            finish(pass: false, ["reason": "no engine: \(model.setupError ?? "unknown")"])
            return
        }
        let signposter = OSSignposter(subsystem: "org.example.wgpu3d.demo",
                                      category: .pointsOfInterest)
        var records: [[String: Any]] = []
        do {
            try await waitFor(timeout: 20) { EngineHost.status.state == .running }
            model.setRenderMode(.continuous)
            model.animate = true
            try await Task.sleep(nanoseconds: UInt64(Self.warmUp * 1e9))
            let selected = Self.phases.filter { only == nil || $0.name == only }
            guard !selected.isEmpty else {
                throw BenchFailure(phase: only ?? "", reason: "no such phase")
            }
            for phase in selected {
                #if targetEnvironment(simulator)
                if phase.appleGPUOnly {
                    records.append(["phase": phase.name, "skipped": "simulator"])
                    continue
                }
                #endif
                try apply(phase, engine, scene)
                try await Task.sleep(nanoseconds: UInt64(Self.settle * 1e9))
                let errors = engine.stats.errorsQueued
                let presented = EngineHost.status.presented
                let start = EngineHost.now
                let id = signposter.makeSignpostID()
                let state = signposter.beginInterval("bench-phase", id: id,
                                                     "\(phase.name, privacy: .public)")
                try await Task.sleep(nanoseconds: UInt64(Self.measure * 1e9))
                signposter.endInterval("bench-phase", state)
                let end = EngineHost.now
                let now = EngineHost.status.presented
                guard now >= presented else {
                    // The count is per surface: a replaced surface restarts it.
                    throw BenchFailure(phase: phase.name,
                                       reason: "the surface was replaced while measuring")
                }
                let frames = now - presented
                let seconds = Double(end &- start) / 1e9
                let stats = engine.stats
                var record: [String: Any] = [
                    "phase": phase.name, "startNs": start, "endNs": end, "seconds": seconds,
                    "presented": frames, "fps": Double(frames) / seconds,
                    "drawCalls": stats.drawCalls, "triangles": stats.triangles,
                    "renderStats": DiagnosticsLog.object(engine.renderStats),
                    "errorsQueued": stats.errorsQueued - errors,
                ]
                if EngineHost.status.halt != .none {
                    record["halt"] = "\(EngineHost.status.halt)"
                }
                records.append(record)
                log("bench-phase", record)
                guard stats.errorsQueued == errors, EngineHost.status.halt == .none else {
                    throw BenchFailure(phase: phase.name, reason: DiagnosticsLog.json(record))
                }
            }
            try apply(Phase(name: "off"), engine, scene)
            finish(pass: true, ["phases": records])
        } catch let failure as BenchFailure {
            finish(pass: false, ["phase": failure.phase, "reason": failure.reason,
                                 "phases": records])
        } catch {
            finish(pass: false, ["reason": "\(error)", "phases": records])
        }
    }

    private struct BenchFailure: Error {
        var phase: String
        var reason: String
    }

    private func apply(_ phase: Phase, _ engine: Engine, _ scene: DemoScene) throws {
        try engine.setRenderFeatures(phase.features)
        try engine.setAmbientOcclusion(phase.ambientOcclusion ? AmbientOcclusion() : nil)
        try scene.setBobberDetail(phase.detail)
        try scene.setGlassVisible(phase.glass)
        try scene.setLocalLights(phase.lights)
    }

    private func waitFor(timeout: Double, _ condition: () -> Bool) async throws {
        let deadline = Date().addingTimeInterval(timeout)
        while !condition() {
            if Date() > deadline {
                throw BenchFailure(phase: "start", reason: "the host did not start running")
            }
            try await Task.sleep(nanoseconds: 50_000_000)
        }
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
        let prefix = pass ? "W3D-BENCH DONE " : "W3D-BENCH FAIL "
        if let log = model.log {
            log.writeLine(prefix: prefix, line)
        } else {
            FileHandle.standardOutput.write(Data((prefix + line + "\n").utf8))
        }
        model.finishSelfTest(pass ? "BENCH DONE" : "BENCH FAIL")
    }
}
