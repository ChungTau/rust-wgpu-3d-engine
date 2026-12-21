import QuartzCore
import SwiftUI
import UIKit
import WGPU3DEngine

@main
struct W3DUnrealRustBench: App {
    @StateObject private var runner = BenchmarkRunner(arguments: Array(ProcessInfo.processInfo.arguments.dropFirst()))
    @Environment(\.scenePhase) private var phase

    var body: some Scene {
        WindowGroup {
            ZStack {
                Color.black.ignoresSafeArea()
                if let engine = runner.engine {
                    BenchmarkSurface(engine: engine, runner: runner).ignoresSafeArea()
                } else {
                    Text(runner.status).foregroundColor(.white).padding()
                }
            }
            .statusBarHidden()
            .onChange(of: phase) { value in
                if value != .active { runner.interruptIfMeasuring() }
            }
        }
    }
}

private struct BenchmarkSurface: UIViewRepresentable {
    let engine: Engine
    let runner: BenchmarkRunner

    func makeUIView(context: Context) -> BenchmarkViewport {
        let view = EngineUIView(engine: engine, cameraControls: false)
        let fps = Float(runner.targetFPS)
        view.preferredFrameRateRange = CAFrameRateRange(minimum: fps, maximum: fps, preferred: fps)
        runner.view = view
        view.onFrame = { [weak runner] frame in runner?.onFrame(frame) }
        view.onStateChange = { [weak runner] state in runner?.onStateChange(state) }
        return BenchmarkViewport(engineView: view, alignedSize: runner.alignedDrawableSize)
    }

    func updateUIView(_ uiView: BenchmarkViewport, context: Context) {}

    static func dismantleUIView(_ uiView: BenchmarkViewport, coordinator: Void) {
        uiView.engineView.tearDown()
    }
}

@MainActor
private final class BenchmarkViewport: UIView {
    let engineView: EngineUIView
    private let alignedSize: CGSize?

    init(engineView: EngineUIView, alignedSize: CGSize?) {
        self.engineView = engineView
        self.alignedSize = alignedSize
        super.init(frame: .zero)
        backgroundColor = .black
        addSubview(engineView)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("Create BenchmarkViewport with an EngineUIView.")
    }

    override func didMoveToWindow() {
        super.didMoveToWindow()
        setNeedsLayout()
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        guard let alignedSize else {
            engineView.frame = bounds
            return
        }
        guard let screen = window?.screen, screen.nativeScale > 0 else {
            engineView.frame = .zero
            return
        }
        let scale = screen.nativeScale
        // Keep an untransformed, centered view at the full benchmark drawable size.
        // The physical screen cannot show the small overscan, but readback sees it all.
        engineView.bounds = CGRect(origin: .zero, size: CGSize(width: alignedSize.width / scale,
                                                               height: alignedSize.height / scale))
        engineView.center = CGPoint(x: bounds.midX, y: bounds.midY)
    }
}
