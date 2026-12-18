import Combine
import Foundation
import UIKit
import WGPU3DEngine

/// The demo's state: the engine and its scene, the overlay's figures, the toggles, the
/// diagnostics log and the self-test.
@MainActor
final class DemoModel: ObservableObject {
    let options: LaunchOptions
    let engine: Engine?
    private(set) var scene: DemoScene?
    /// Native Metal work drawn into every frame (experimental).
    private(set) var nativeOverlay: NativeOverlay?
    private(set) var log: DiagnosticsLog?
    /// Large uploads for device checks (launch arguments).
    private(set) var stress: StressUploads?

    /// The engine view is in the hierarchy.
    @Published var attached = true
    /// The scene animates (from the view's frame callback).
    @Published var animate = true {
        didSet {
            if animate && !oldValue { engine?.requestFrame() }
        }
    }
    /// Shrinks the engine view (forces a drawable resize).
    @Published var shrunk = false
    @Published private(set) var renderMode = EngineHost.renderMode
    @Published private(set) var viewState = EngineUIView.State()
    @Published private(set) var status = EngineHost.status
    @Published private(set) var diagnostics = Diagnostics.zero
    @Published private(set) var stats = EngineStats.zero
    @Published private(set) var renderStats = RenderStats.zero
    @Published private(set) var setupError: String?
    @Published private(set) var selfTestLine: String?

    /// Surfaces retired so far (by any path), for the self-test.
    private(set) var retiredSurfaces = 0
    private var startTime: CFTimeInterval?
    private var refresh: Timer?
    private var periodic: AnyCancellable?

    init(options: LaunchOptions) {
        self.options = options
        if options.logDiagnostics {
            log = DiagnosticsLog()
        }
        var created: Engine?
        do {
            // Before anything else reaches the host: the device enables 16 bytes of per-draw
            // immediate data, which the scene's beacons use. Continuous on purpose: the package's
            // default is now `.onDemand`, and the demo (its `present-*` self-tests and the frame
            // counts compared with earlier baselines) keeps the mode it always started in.
            try EngineHost.configure(HostConfiguration(renderMode: .continuous,
                                                       immediateSize: DemoScene.immediateSize))
            let engine = try Engine(configuration: EngineConfiguration(
                sampleCount: 4, releaseCPUCopies: options.releaseCPUCopies,
                uploadBudget: options.uploadBudgetMiB * 1_024 * 1_024))
            created = engine
            scene = try DemoScene(engine: engine)
            if options.stressTextures > 0 || options.stressReupload {
                stress = try StressUploads(engine: engine, textures: options.stressTextures,
                                           reupload: options.stressReupload,
                                           mipmaps: options.stressMipmaps)
            }
            let overlay = NativeOverlay()
            try engine.setNativeHooks(overlay)
            nativeOverlay = overlay
        } catch {
            setupError = "\(error)"
        }
        engine = created
        log?.write("launch", [
            "library": EngineHost.version, "abi": EngineHost.abiVersion,
            "options": [
                "logDiagnostics": options.logDiagnostics, "selfTest": options.selfTest,
                "bench": options.bench, "releaseCPUCopies": options.releaseCPUCopies,
                "stressTextures": options.stressTextures, "stressReupload": options.stressReupload,
                "stressMipmaps": options.stressMipmaps, "uploadBudgetMiB": options.uploadBudgetMiB,
            ],
            "setupError": setupError ?? NSNull(),
            "programmableBlending": DemoScene.programmableBlending,
            "documents": log?.url.lastPathComponent ?? "",
        ])
        installHooks()
        updatePeriodicLog(active: UIApplication.shared.applicationState == .active)
        if options.selfTest {
            Task { @MainActor [weak self] in
                guard let self else { return }
                await SelfTest(model: self).run()
            }
        } else if options.bench {
            Task { @MainActor [weak self] in
                guard let self else { return }
                await Bench(model: self, only: options.benchPhase).run()
            }
        }
    }

    private func installHooks() {
        EngineHost.onLifecycleEvent = { [weak self] event in
            guard let self else { return }
            log?.lifecycle(event)
            switch (event.kind, event.stage) {
            case (.willResignActive, .afterClose), (.didEnterBackground, .afterClose):
                refresh?.invalidate()
                refresh = nil
                updatePeriodicLog(active: false)
            case (.didBecomeActive, .after):
                scheduleFiguresRefresh()
                updatePeriodicLog(active: true)
            default: break
            }
        }
        EngineHost.onSurfaceEvent = { [weak self] event in
            guard let self else { return }
            if event.kind == .retired || event.kind == .retiredWithError
                || event.kind == .retiredByHost {
                retiredSurfaces += 1
            }
            log?.surface(event)
            scheduleFiguresRefresh()
        }
    }

    // MARK: View callbacks

    func onFrame(_ frame: FrameInfo) {
        // A trailing refresh also reads the frame that made the view idle.
        if refresh == nil { scheduleFiguresRefresh() }
        guard animate, let scene else { return }
        let start = startTime ?? frame.timestamp
        startTime = start
        do {
            try scene.update(time: frame.timestamp - start)
        } catch {
            setupError = "update failed: \(error)"
            animate = false
        }
    }

    func onStateChange(_ state: EngineUIView.State) {
        guard state != viewState else { return }
        let changed = state.surfaceState != viewState.surfaceState || state.halt != viewState.halt
            || state.refusal != viewState.refusal
            || state.isWaitingForAnotherView != viewState.isWaitingForAnotherView
            || state.lastError != viewState.lastError
        viewState = state
        if changed {
            log?.state(state)
        }
        scheduleFiguresRefresh()
    }

    // MARK: Controls

    func setRenderMode(_ mode: RenderMode) {
        EngineHost.renderMode = mode
        renderMode = EngineHost.renderMode
    }

    func toggleAttached() {
        attached.toggle()
    }

    func sendMemoryWarning() {
        EngineHost.memoryWarning()
        log?.memoryWarning(source: "api")
    }

    /// One visible scene change, for the self-test.
    func mutateScene() throws {
        try scene?.mutateOnce()
    }

    func finishSelfTest(_ line: String) {
        selfTestLine = line
    }

    // MARK: Figures

    private func scheduleFiguresRefresh() {
        guard refresh == nil, UIApplication.shared.applicationState == .active else { return }
        let timer = Timer(timeInterval: 0.25, repeats: false) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.refresh = nil
                if UIApplication.shared.applicationState == .active { self.refreshFigures() }
            }
        }
        timer.tolerance = 0.025
        refresh = timer
        RunLoop.main.add(timer, forMode: .common)
    }

    func refreshFigures() {
        let currentStatus = EngineHost.status
        if currentStatus != status { status = currentStatus }
        if let current = EngineHost.diagnostics, current != diagnostics {
            diagnostics = current
        }
        if let engine {
            let currentStats = engine.stats
            let hasNewErrors = currentStats.errorsQueued != stats.errorsQueued
            if currentStats != stats { stats = currentStats }
            let currentRenderStats = engine.renderStats
            if currentRenderStats != renderStats { renderStats = currentRenderStats }
            if hasNewErrors {
                for message in engine.drainErrors() {
                    log?.write("render-error", ["message": message])
                    if setupError != message { setupError = message }
                }
            }
        }
    }

    private func updatePeriodicLog(active: Bool) {
        guard active, options.logDiagnostics else {
            periodic = nil
            return
        }
        guard periodic == nil else { return }
        periodic = Timer.publish(every: 1, on: .main, in: .common).autoconnect()
            .sink { [weak self] _ in self?.logPeriodic() }
    }

    private func logPeriodic() {
        guard UIApplication.shared.applicationState == .active else { return }
        log?.periodic(stats: engine?.stats ?? .zero,
                      renderStats: engine?.renderStats ?? .zero)
    }
}
