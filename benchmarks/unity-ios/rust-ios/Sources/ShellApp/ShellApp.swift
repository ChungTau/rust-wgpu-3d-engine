import Darwin
import Foundation
import os
import QuartzCore
import SwiftUI

@main
struct WGPU3DBenchShellApp: App {
    @StateObject private var model = ShellModel(launchUptimeNs: DispatchTime.now().uptimeNanoseconds)

    var body: some Scene {
        WindowGroup {
            ShellView(model: model)
        }
    }
}

@MainActor
final class ShellModel: ObservableObject {
    @Published var readyMs: Double?

    init(launchUptimeNs: UInt64) {
        let launchWallMs = Date().timeIntervalSince1970 * 1000.0
        let args = ProcessInfo.processInfo.arguments
        let runId = Self.argValue("--run-id", in: args) ?? "shell-\(Int(Date().timeIntervalSince1970))"
        let signposter = OSSignposter(subsystem: "com.wgpu3d.bench.phase0.shell", category: .pointsOfInterest)
        let id = signposter.makeSignpostID()
        let state = signposter.beginInterval("s00-shell-startup", id: id)

        DispatchQueue.main.async { [weak self] in
            let firstMainNs = DispatchTime.now().uptimeNanoseconds
            signposter.endInterval("s00-shell-startup", state)
            // From the process start (ProcessClock), as every startup time of the suite; the
            // static-init origin of earlier records is kept as `startup_static_init_ms`.
            let readyMs = ProcessClock.msSinceProcessStart(uptimeNs: firstMainNs)
            let staticInitMs = ProcessClock.msSinceProcessStart(uptimeNs: launchUptimeNs)
            self?.readyMs = readyMs
            Self.exportResult(runId: runId, shellReadyMs: readyMs, staticInitMs: staticInitMs, launchWallMs: launchWallMs)
        }
    }

    private static func argValue(_ flag: String, in args: [String]) -> String? {
        guard let idx = args.firstIndex(of: flag), idx + 1 < args.count else { return nil }
        return args[idx + 1]
    }

    private static func exportResult(runId: String, shellReadyMs: Double?, staticInitMs: Double?, launchWallMs: Double) {
        let thermal: String = switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
        var metrics: [String: Any] = [
            "launch_wall_ms": launchWallMs,
        ]
        if let shellReadyMs { metrics["startup_shell_ready_ms"] = shellReadyMs }
        if let staticInitMs { metrics["startup_static_init_ms"] = staticInitMs }
        // One phys_footprint sample when the shell is ready, as Unity's ShellStartup does.
        if let footprint = ProcessMemory.physFootprintMB() {
            metrics["phys_footprint_peak_mb"] = footprint
            metrics["phys_footprint_samples"] = 1
        }
        if let rss = ProcessMemory.peakRSSMB() {
            metrics["peak_rss_mb"] = rss
        }
        let payload: [String: Any] = [
            "status": shellReadyMs == nil ? "FAIL" : "PASS",
            "render_mode": "none",
            "startup_clock": [
                "source": ProcessClock.shellReadySource,
                "origin": ProcessClock.origin,
                "end": "first main-queue turn after the app's initialization",
            ],
            "thermal_state": [
                "initial": thermal,
                "final": thermal,
                "max_observed": thermal,
            ],
            "affected_findings": [],
            "metrics": metrics,
            "errors": shellReadyMs == nil ? ["process start time unavailable (sysctl KERN_PROC_PID)"] : [],
        ]
        guard let data = try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys]),
              let jsonStr = String(data: data, encoding: .utf8)
        else { return }

        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let runDir = docs.appendingPathComponent("bench-runs", isDirectory: true)
            .appendingPathComponent(runId, isDirectory: true)
        try? FileManager.default.createDirectory(at: runDir, withIntermediateDirectories: true)
        try? data.write(to: runDir.appendingPathComponent("measurements.json"))
        FileHandle.standardOutput.write(Data(("W3D-PHASE0-DONE " + jsonStr + "\n").utf8))
    }
}

private struct ShellView: View {
    @ObservedObject var model: ShellModel

    var body: some View {
        VStack(spacing: 8) {
            Text("WGPU3DBenchShell (S00)")
                .font(.headline)
            if let ms = model.readyMs {
                Text(String(format: "Ready in %.2f ms", ms))
                    .font(.caption.monospaced())
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color.black)
        .foregroundColor(.white)
    }
}
