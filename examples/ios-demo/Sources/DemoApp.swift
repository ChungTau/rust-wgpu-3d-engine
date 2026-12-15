import SwiftUI

/// Launch arguments of the demo.
struct LaunchOptions {
    /// Append diagnostics records to Documents/w3d-diagnostics.jsonl and print them to stdout.
    /// `--log-diagnostics` turns it on, `--no-log-diagnostics` off; on by default in Debug.
    var logDiagnostics: Bool
    /// Run the automated self-test after launch.
    var selfTest: Bool
    /// `--release-cpu-copies`: the engine drops its CPU copies once uploaded.
    var releaseCPUCopies = false
    /// `--stress-textures N`: N large textures at launch (see ``StressUploads``).
    var stressTextures = 0
    /// `--stress-reupload`: one large texture replaced every second.
    var stressReupload = false

    static var current: LaunchOptions {
        let arguments = ProcessInfo.processInfo.arguments
        #if DEBUG
        var log = true
        #else
        var log = false
        #endif
        if arguments.contains("--log-diagnostics") { log = true }
        if arguments.contains("--no-log-diagnostics") { log = false }
        var options = LaunchOptions(logDiagnostics: log,
                                    selfTest: arguments.contains("--self-test"))
        options.releaseCPUCopies = arguments.contains("--release-cpu-copies")
        options.stressReupload = arguments.contains("--stress-reupload")
        if let at = arguments.firstIndex(of: "--stress-textures"), at + 1 < arguments.count {
            options.stressTextures = max(0, min(Int(arguments[at + 1]) ?? 0, 16))
        }
        return options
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
