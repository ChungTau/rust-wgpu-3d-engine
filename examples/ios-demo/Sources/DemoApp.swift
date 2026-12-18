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
    /// Run a separate steady-state timing benchmark with the demo's fixed pose.
    var fixedScene = false
    /// `--release-cpu-copies`: the engine drops its CPU copies once uploaded.
    var releaseCPUCopies = false
    /// `--stress-textures N`: N large textures at launch (see ``StressUploads``).
    var stressTextures = 0
    /// `--stress-reupload`: one large texture replaced every second.
    var stressReupload = false
    /// `--stress-no-mipmaps`: upload only the base level of the stress textures.
    var stressMipmaps = true
    /// `--upload-budget-mib N`: per-frame upload target in MiB (0 or omitted: disabled).
    var uploadBudgetMiB = 0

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
        var options = LaunchOptions(logDiagnostics: log,
                                    selfTest: arguments.contains("--self-test"),
                                    bench: arguments.contains("--bench") || phase != nil,
                                    benchPhase: phase)
        options.fixedScene = arguments.contains("--fixed-scene")
        options.releaseCPUCopies = arguments.contains("--release-cpu-copies")
        options.stressReupload = arguments.contains("--stress-reupload")
        options.stressMipmaps = !arguments.contains("--stress-no-mipmaps")
        if let at = arguments.firstIndex(of: "--stress-textures"), at + 1 < arguments.count {
            options.stressTextures = max(0, min(Int(arguments[at + 1]) ?? 0, 16))
        }
        if let at = arguments.firstIndex(of: "--upload-budget-mib"), at + 1 < arguments.count {
            options.uploadBudgetMiB = min(max(Int(arguments[at + 1]) ?? 0, 0), 4_080)
        }
        return options
    }
}

@main
struct DemoApp: App {
    private let options = LaunchOptions.current

    var body: some Scene {
        WindowGroup {
            if options.fixedScene && !options.selfTest {
                FixedSceneView()
            } else {
                InteractiveDemoView(options: options)
            }
        }
    }
}

private struct InteractiveDemoView: View {
    @StateObject private var model: DemoModel

    init(options: LaunchOptions) {
        _model = StateObject(wrappedValue: DemoModel(options: options))
    }

    var body: some View { ContentView(model: model) }
}
