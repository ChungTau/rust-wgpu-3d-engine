import QuartzCore
import SwiftUI
import WGPU3DEngine

private let benchProcessStartUptimeNs: UInt64 = DispatchTime.now().uptimeNanoseconds

struct BenchLaunchOptions: Sendable {
    var scene: String = "S09"
    var density: String = "1x"
    var mode: String = "bench"
    var targetFPS: Int = 60
    var msaaOverride: Int?
    var warmupSeconds: Double = 2.0
    var settleSeconds: Double = 1.0
    var measureSeconds: Double = 6.0
    var checkpointDwellSeconds: Double = 2.0
    var multiEngineIdle: Bool = false
    /// `--mode checkpoints --capture-frames`: the app reads back each held checkpoint's frame and
    /// writes it as a PNG (DrawableCapture), as Unity's checkpoints mode does.
    var captureFrames: Bool = false
    var runId: String = "local-\(Int(Date().timeIntervalSince1970))"

    static var current: BenchLaunchOptions {
        let args = ProcessInfo.processInfo.arguments
        func value(_ flag: String) -> String? {
            guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
            return args[i + 1]
        }
        var opts = BenchLaunchOptions()
        if let s = value("--scene") { opts.scene = s }
        if let d = value("--density") { opts.density = d }
        if let m = value("--mode") { opts.mode = m }
        if let fps = value("--target-fps").flatMap(Int.init) { opts.targetFPS = fps }
        if let msaa = value("--msaa").flatMap(Int.init) { opts.msaaOverride = msaa }
        if let w = value("--warmup").flatMap(Double.init) { opts.warmupSeconds = w }
        if let st = value("--settle").flatMap(Double.init) { opts.settleSeconds = st }
        if let ms = value("--measure").flatMap(Double.init) { opts.measureSeconds = ms }
        if let cd = value("--checkpoint-dwell").flatMap(Double.init) { opts.checkpointDwellSeconds = cd }
        if let id = value("--run-id") { opts.runId = id }
        opts.multiEngineIdle = args.contains("--multi-engine-idle")
        opts.captureFrames = args.contains("--capture-frames")
        return opts
    }
}

@main
struct WGPU3DBenchApp: App {
    @StateObject private var runner = BenchRunner(
        options: .current,
        processStartUptimeNs: benchProcessStartUptimeNs
    )

    var body: some Scene {
        WindowGroup {
            BenchRootView(runner: runner)
        }
    }
}

private struct BenchRootView: View {
    @ObservedObject var runner: BenchRunner

    private var frameRateRange: CAFrameRateRange {
        let fps = Float(runner.options.targetFPS)
        return CAFrameRateRange(minimum: fps, maximum: fps, preferred: fps)
    }

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            if let engine = runner.engine {
                EngineView(engine: engine)
                    .cameraControls(false)
                    .preferredFrameRateRange(frameRateRange)
                    .onFrame { [runner] frame in
                        runner.onFrame(frame)
                    }
                    .onStateChange { [runner] state in
                        runner.onStateChange(state)
                    }
                    .ignoresSafeArea()
            } else {
                Text(runner.statusText)
                    .foregroundColor(.red)
                    .font(.caption.monospaced())
            }
            if runner.options.mode == "checkpoints" {
                CheckpointSignalView(signal: runner.checkpointSignal)
            }
        }
        .modifier(HideChromeModifier())
    }
}

/// The checkpoint the app holds (`BenchRunner.checkpointSignal`), for CheckpointCaptureUITests
/// (the fallback capture; `--capture-frames` reads the frames back in the app instead), which
/// screenshots a checkpoint only while this reports it held. An accessibility element only:
/// the text is transparent, so the screenshots do not show it. Present in `--mode checkpoints`
/// only.
private struct CheckpointSignalView: View {
    static let identifier = "w3d-checkpoint-signal"
    let signal: String

    var body: some View {
        Text(signal)
            .font(.system(size: 1))
            .foregroundColor(.clear)
            .allowsHitTesting(false)
            .accessibilityIdentifier(Self.identifier)
    }
}

private struct HideChromeModifier: ViewModifier {
    func body(content: Content) -> some View {
#if os(iOS)
        if #available(iOS 16.0, *) {
            content.statusBarHidden(true).persistentSystemOverlays(.hidden)
        } else {
            content.statusBarHidden(true)
        }
#else
        content
#endif
    }
}
