import Foundation
import UIKit
import WGPU3DEngine

/// One JSON object per line, appended to `Documents/w3d-diagnostics.jsonl` and printed to stdout
/// with the prefix `W3D-DIAG `. Every line is written and synchronised before the call returns:
/// the process may be suspended right after it enters the background.
///
/// Records (field `type`):
/// * `launch`: once, with the library version and the options.
/// * `lifecycle`: every lifecycle notification the package handles, with snapshots of the
///   diagnostics and host status before and after the handler's host calls. For the two
///   notifications that close submission nothing may run before the close, so their `before` is
///   the most recent snapshot taken earlier (`beforeSource: "cached"`, with its age), and an
///   `afterClose` snapshot follows the close.
/// * `state`: the view's surface state, halt or refusal changed.
/// * `surface`: a surface was opened, detached or retired.
/// * `periodic`: once per second while the application is active.
/// * `resume-summary`: on becoming active after a background entry, the last closed epoch's
///   figures.
/// * `memory-warning`: a memory warning sent through the public API (the system's arrive as
///   `lifecycle`).
/// * `selftest-step`: a step of the self-test.
@MainActor
final class DiagnosticsLog {
    let url: URL
    private let handle: FileHandle?
    private var cached: (snapshot: [String: Any], at: UInt64)?
    private var pending: [LifecycleEvent.Kind: [String: Any]] = [:]
    private var backgrounded = false

    init() {
        let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        url = documents.appendingPathComponent("w3d-diagnostics.jsonl")
        if !FileManager.default.fileExists(atPath: url.path) {
            FileManager.default.createFile(atPath: url.path, contents: nil)
        }
        handle = try? FileHandle(forWritingTo: url)
        _ = try? handle?.seekToEnd()
    }

    // MARK: Writing

    /// Writes one record as a JSON line (file + stdout). `type` and `hostTime` are added.
    func write(_ type: String, _ fields: [String: Any] = [:]) {
        var record = fields
        record["type"] = type
        record["hostTime"] = EngineHost.now
        record["wallTime"] = ISO8601DateFormatter().string(from: Date())
        writeLine(prefix: "W3D-DIAG ", Self.json(record))
    }

    /// Writes a line with any prefix to the file and stdout (used for the self-test result).
    func writeLine(prefix: String, _ line: String) {
        let text = prefix + line + "\n"
        let data = Data(text.utf8)
        if let handle {
            try? handle.write(contentsOf: data)
            try? handle.synchronize()
        }
        FileHandle.standardOutput.write(data)
    }

    // MARK: Snapshots

    /// The host's diagnostics and status now, and caches it as the latest snapshot.
    @discardableResult
    func snapshot() -> [String: Any] {
        let now = EngineHost.now
        var value: [String: Any] = ["at": now, "status": Self.object(EngineHost.status)]
        if let diagnostics = EngineHost.diagnostics {
            value["diagnostics"] = Self.object(diagnostics)
        } else {
            value["diagnostics"] = NSNull()
        }
        cached = (value, now)
        return value
    }

    // MARK: Events

    func lifecycle(_ event: LifecycleEvent) {
        switch event.stage {
        case .before:
            pending[event.kind] = ["before": snapshot(), "beforeSource": "live"]
        case .afterClose:
            var record: [String: Any] = ["beforeSource": "cached"]
            if let cached {
                record["before"] = cached.snapshot
                record["beforeAgeNs"] = event.hostTime &- cached.at
            } else {
                record["before"] = NSNull()
            }
            record["afterClose"] = snapshot()
            pending[event.kind] = record
        case .after:
            var record = pending.removeValue(forKey: event.kind) ?? [:]
            record["name"] = event.kind.rawValue
            record["after"] = snapshot()
            write("lifecycle", record)
            if event.kind == .didEnterBackground {
                backgrounded = true
            }
            if event.kind == .didBecomeActive && backgrounded {
                backgrounded = false
                resumeSummary()
            }
        }
    }

    func surface(_ event: SurfaceEvent) {
        write("surface", ["event": event.kind.rawValue, "surface": event.surface.rawValue,
                          "eventTime": event.hostTime, "snapshot": snapshot()])
    }

    func state(_ state: EngineUIView.State) {
        var fields: [String: Any] = [
            "surfaceState": state.surfaceState.rawValue, "halt": state.halt.rawValue,
            "refusal": state.refusal.rawValue, "waiting": state.isWaitingForAnotherView,
            "retiring": state.isRetiringSurface,
        ]
        fields["surface"] = state.surface?.rawValue ?? 0
        if let error = state.lastError {
            fields["error"] = error.description
        }
        fields["snapshot"] = snapshot()
        write("state", fields)
    }

    func periodic(stats: EngineStats, renderStats: RenderStats) {
        write("periodic", ["snapshot": snapshot(), "stats": Self.object(stats),
                           "renderStats": Self.object(renderStats)])
    }

    func memoryWarning(source: String) {
        write("memory-warning", ["source": source, "snapshot": snapshot()])
    }

    /// The last closed epoch's figures, to audit a background entry after the fact.
    private func resumeSummary() {
        guard let d = EngineHost.diagnostics else {
            write("resume-summary", ["diagnostics": NSNull()])
            return
        }
        write("resume-summary", [
            "lastEpoch": d.lastEpoch,
            "lastCloseReason": d.lastCloseReason?.rawValue ?? "none",
            "lastCommitted": d.lastCommitted,
            "lastCommittedAfterClose": d.lastCommittedAfterClose,
            "lastScheduledAfterBackground": d.lastScheduledAfterBackground,
            "lastFinishedAfterBackground": d.lastFinishedAfterBackground,
            "lastInFlightAtClose": d.lastInFlightAtClose,
            "lastClosedAtNs": d.lastClosedAtNanoseconds,
            "lastBackgroundAtNs": d.lastBackgroundAtNanoseconds,
            "lastAcknowledgedAtNs": d.lastAcknowledgedAtNanoseconds,
            "lastClosedOutAtNs": d.lastClosedOutAtNanoseconds,
            "lastAllFinishedAtNs": d.lastAllFinishedAtNanoseconds,
            "commitsAfterClose": d.commitsAfterClose,
            "commitsOutsideSections": d.commitsOutsideSections,
            "unseen": d.unseen,
            "forwarded": d.forwarded,
            "halt": d.halt.rawValue,
        ])
    }

    // MARK: JSON

    static func object<T: Encodable>(_ value: T) -> Any {
        guard let data = try? JSONEncoder().encode(value),
              let object = try? JSONSerialization.jsonObject(with: data) else { return NSNull() }
        return object
    }

    static func json(_ value: Any) -> String {
        guard JSONSerialization.isValidJSONObject(value),
              let data = try? JSONSerialization.data(withJSONObject: value,
                                                     options: [.sortedKeys]) else {
            return "{\"type\":\"invalid-record\"}"
        }
        return String(decoding: data, as: UTF8.self)
    }
}
