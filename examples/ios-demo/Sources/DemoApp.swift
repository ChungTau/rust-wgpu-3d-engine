import SwiftUI

/// Launch arguments of the demo.
struct LaunchOptions {
    /// Append diagnostics records to Documents/w3d-diagnostics.jsonl and print them to stdout.
    /// `--log-diagnostics` turns it on, `--no-log-diagnostics` off; on by default in Debug.
    var logDiagnostics: Bool
    /// Run the automated self-test after launch.
    var selfTest: Bool
    /// Run the pass-by-pass benchmark sequence after launch (`--bench`; ignored with
    /// `--self-test`).
    var bench: Bool
    /// The one benchmark phase to run (`--bench-phase NAME`); implies `--bench`.
    var benchPhase: String?

    static var current: LaunchOptions {
        let arguments = ProcessInfo.processInfo.arguments
        #if DEBUG
        var log = true
        #else
        var log = false
        #endif
        if arguments.contains("--log-diagnostics") { log = true }
        if arguments.contains("--no-log-diagnostics") { log = false }
        let phase = arguments.firstIndex(of: "--bench-phase")
            .flatMap { arguments.indices.contains($0 + 1) ? arguments[$0 + 1] : nil }
        return LaunchOptions(logDiagnostics: log, selfTest: arguments.contains("--self-test"),
                             bench: arguments.contains("--bench") || phase != nil,
                             benchPhase: phase)
    }
}

@main
struct DemoApp: App {
    @StateObject private var model = DemoModel(options: .current)

    var body: some Scene {
        WindowGroup {
            ContentView(model: model)
        }
    }
}
