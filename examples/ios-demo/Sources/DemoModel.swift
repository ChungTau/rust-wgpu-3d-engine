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
    @Published private(set) var cadencePolicy: CadencePolicy?
    @Published private(set) var profileFigures: String?
    private var profileSamples: [Node] = []

    /// Surfaces retired so far (by any path), for the self-test.
    private(set) var retiredSurfaces = 0
    private(set) var displayLinkCallbacks: UInt64 = 0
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
        displayLinkCallbacks &+= 1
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

    @discardableResult
    func setMobileProfile(_ enabled: Bool) throws -> UInt64? {
        guard let engine, let scene else { return nil }
        var profile = RendererProfile()
        if options.uploadBudgetMiB > 0 {
            profile.streaming.uploadBudget = UInt64(options.uploadBudgetMiB) * 1_024 * 1_024
        }
        if enabled {
            profile.policy.sampleCount = 1
            profile.policy.features = .depthPrepass
            profile.policy.toneMapping = .reinhard
            profile.lighting = .viewCPU
            profile.shadows.directionalMapSize = 512
            if profileSamples.isEmpty { profileSamples = try scene.makeProfileSamples() }
        }
        for sample in profileSamples { try engine.setVisible(enabled, of: sample) }
        try scene.setLocalLights(enabled)
        try engine.setAmbientOcclusion(enabled ? AmbientOcclusion() : nil)
        let revision: UInt64
        if enabled {
            let post = PostProcessingSettings(ambientOcclusionResolution: .half, bloomMaxLevels: 2,
                                              bloom: BloomSettings(intensity: 0.25), exposure: 0.75)
            revision = try engine.setRendererProfile(profile, post: post)
        } else {
            revision = try engine.setRendererProfile(profile)
        }
        cadencePolicy = enabled ? CadencePolicy(.saver30) : nil
        profileFigures = enabled ? "Profile \(revision) pending" : nil
        scheduleFiguresRefresh()
        return revision
    }

    func setCadenceForSelfTest(_ policy: CadencePolicy) {
        cadencePolicy = policy
    }

    func toggleMobileProfile() {
        do { try setMobileProfile(cadencePolicy == nil) }
        catch { setupError = "profile: \(error)" }
    }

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
            if cadencePolicy != nil, let post = engine.postDiagnostics {
                let report = post.profile
                var figures = "Profile \(report.requestedRevision)"
                if let frame = report.frame {
                    let stage = frame.stage.map { String(describing: $0) } ?? "stage \(frame.rawStage)"
                    let lighting = frame.lighting?.effective.map { String(describing: $0) } ?? "unknown"
                    let fallback: String
                    if let report = frame.lighting {
                        fallback = report.fallback.map { String(describing: $0) }
                            ?? (report.rawFallback == 0 ? "none" : "code \(report.rawFallback)")
                    } else {
                        fallback = "unavailable"
                    }
                    figures += " \(stage) · \(frame.sampleCount)× · shadows \(frame.directionalShadow.drawCalls)"
                    figures += "\nLights \(lighting) · fallback \(fallback)"
                    if let work = post.frame {
                        let ao = work.ambientOcclusion.map { "\($0.rawExtent.x)×\($0.rawExtent.y)" }
                            ?? frame.features.map { String(describing: $0.ambientOcclusion) } ?? "unavailable"
                        let bloom = work.bloom.map { String($0.levels) }
                            ?? frame.features.map { String(describing: $0.bloom) } ?? "unavailable"
                        figures += "\nAO \(ao) · bloom \(bloom) · exposure \(work.configuredExposure)"
                    }
                } else if report.rawRefusal != 0 {
                    figures += " refused (\(report.rawRefusal))"
                } else if report.isPending {
                    figures += " pending"
                }
                if let pace = EngineHost.cadenceStatus, let effective = pace.effective,
                   pace.surface == currentStatus.surface, let fps = effective.targetFramesPerSecond {
                    figures += "\nTarget \(fps) Hz · admitted \(pace.admitted) · submitted \(pace.submitted)"
                }
                if profileFigures != figures { profileFigures = figures }
            }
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
