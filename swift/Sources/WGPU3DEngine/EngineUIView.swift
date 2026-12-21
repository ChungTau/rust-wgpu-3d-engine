#if canImport(UIKit)
import CoreFoundation
import QuartzCore
import UIKit

/// What a frame callback learns about the display refresh it runs in.
public struct FrameInfo: Equatable, Sendable {
    /// Ticks of this view so far, starting at 1.
    public var index: UInt64
    /// The display link's timestamp of the current frame (`CACurrentMediaTime` time base).
    public var timestamp: CFTimeInterval
    /// When the frame being prepared is expected on screen.
    public var targetTimestamp: CFTimeInterval
    /// Seconds since the previous tick of this view; one refresh interval after the display
    /// link was paused. Clamp it if you animate with it.
    public var deltaTime: CFTimeInterval
    /// Host clock time (``EngineHost/now``) at the start of the tick.
    public var hostTime: UInt64
}

/// A view that shows an ``Engine``.
///
/// The view's layer is a `CAMetalLayer`, which the engine's render thread configures (including
/// its drawable size, which nothing else may set). A display link ticks the engine once per
/// display refresh; the first tick after the application has settled, with the view in a
/// window, shown and sized, opens a surface on the layer.
///
/// **One surface per process.** Only one view can hold a surface at a time. A second view that
/// appears while another holds one does not tick: its ``state`` reports
/// ``State/isWaitingForAnotherView`` (and ``Refusal/noView``) until the first view leaves its
/// window and its surface has retired; then it opens a surface of its own. Hiding a view does
/// not release its surface; see "Switching between engine views" in `docs/swift-integration.md`.
///
/// **Leaving the window.** When the view leaves its window it detaches its surface as the very
/// first step, then hands the surface (with a strong reference to itself and to its engine) to a
/// process-wide reaper, which retires it once its GPU work has finished. Putting the view back
/// opens a new surface after that.
///
/// **Pausing.** The display link pauses while the view is hidden, has no drawable size, or the
/// on-demand scene is idle. Changes to the view, its ancestors or the app's phase can resume it.
/// A visible on-demand view also resumes after scene changes and ``Engine/requestFrame()``.
@MainActor
public final class EngineUIView: UIView {
    /// What the view's surface is doing, for display and diagnostics.
    public struct State: Equatable, Sendable {
        /// The view's surface, if it holds one.
        public var surface: SurfaceHandle?
        /// The host's surface state, as of the last tick.
        public var surfaceState: SurfaceState = .none
        /// The host's halt level, as of the last tick.
        public var halt: Halt = .none
        /// Why the last tick did not open a surface.
        public var refusal: Refusal = .none
        /// Another view holds the process's only surface; this one does not tick until it is
        /// retired.
        public var isWaitingForAnotherView = false
        /// The last tick failed with this error (for example the library's ABI was refused), or
        /// a built-in camera gesture did since the last tick. Gestures do not report
        /// ``EngineError/Code-swift.enum/refused`` (a pan before the first sized tick), and
        /// report at most one error per gesture. The next successful tick clears it.
        public var lastError: EngineError?
        /// The view's last surface was detached and is being retired.
        public var isRetiringSurface = false

        public init() {}
    }

    public override class var layerClass: AnyClass { CAMetalLayer.self }

    /// The engine the view shows. Fixed for the view's lifetime.
    public let engine: Engine

    /// Called on the main thread before ticking the engine for a visible, sized view in an
    /// active app. Update the scene here to draw the changes in this tick's frame.
    public var onFrame: ((FrameInfo) -> Void)?

    /// Called on the main thread when ``state`` changes.
    public var onStateChange: ((State) -> Void)?

    /// What the view's surface is doing.
    public private(set) var state = State()

    /// The frame rate range asked of the display link. Add `CADisableMinimumFrameDurationOnPhone`
    /// (true) to the app's Info.plist to let ProMotion iPhones go above 60 Hz.
    /// A cadence policy with a refresh target supplies the range while it is enabled.
    public var preferredFrameRateRange: CAFrameRateRange = .default {
        didSet {
            if preferredFrameRateRange != oldValue {
                updatePreferredFrameRate()
            }
        }
    }

    /// Optional view-owned pacing. A nil policy preserves the legacy display-link controls.
    public var cadencePolicy: CadencePolicy? {
        didSet {
            guard cadencePolicy != oldValue else { return }
            updatePreferredFrameRate()
            setNeedsTick()
        }
    }

    /// Built-in camera gestures driving the engine's orbit controller: one-finger drag orbits,
    /// two-finger drag pans, pinch zooms.
    public var cameraControls: Bool {
        get { gestures.isEnabled }
        set { gestures.isEnabled = newValue }
    }

    /// Radians of orbit per point of one-finger drag.
    public var orbitRadiansPerPoint: Float {
        get { gestures.radiansPerPoint }
        set { gestures.radiansPerPoint = newValue }
    }

    /// The layer the engine draws into.
    public var metalLayer: CAMetalLayer {
        // `layerClass` makes this a CAMetalLayer.
        unsafeDowncast(layer, to: CAMetalLayer.self)
    }

    private var surface: SurfaceHandle?
    private var retiringSurface: SurfaceHandle?
    private var torn = false
    private var schedule = ViewTickSchedule()
    private var attachment: UInt64 = 0
    private var stepping = false
    private var submittedView: ViewState?
    private var visibilityObserver: CFRunLoopObserver?
    private var retryTimer: Timer?
    private var frameIndex: UInt64 = 0
    private var lastTimestamp: CFTimeInterval?
    private lazy var driver = DisplayLinkDriver { [weak self] link in self?.step(link) }
    /// Internal for tests.
    lazy var gestures = CameraGestureController(view: self)

    /// Creates a view that shows `engine`.
    public init(engine: Engine, cameraControls: Bool = true,
                preferredFrameRateRange: CAFrameRateRange = .default) {
        self.engine = engine
        super.init(frame: .zero)
        isOpaque = true
        backgroundColor = .black
        isMultipleTouchEnabled = true
        self.preferredFrameRateRange = preferredFrameRateRange
        driver.preferredFrameRateRange = preferredFrameRateRange
        gestures.install()
        gestures.isEnabled = cameraControls
        engine.addTickTarget(self)
        SurfaceArbiter.shared.register(self)
    }

    @available(*, unavailable, message: "Create the view with init(engine:)")
    public required init?(coder: NSCoder) {
        fatalError("init(coder:) is not supported")
    }

    /// The render thread changes the layer's properties: no implicit animations, and no
    /// main-actor hop (Core Animation asks the delegate on the thread that changes the layer).
    public nonisolated override func action(for layer: CALayer, forKey event: String)
        -> (any CAAction)? {
        NSNull()
    }

    // MARK: Window and layout

    public override func willMove(toWindow newWindow: UIWindow?) {
        if newWindow !== window {
            if window != nil {
                surrender(tearingDown: false)  // First: closes GPU submission.
            }
            attachment &+= 1
            submittedView = nil
        }
        super.willMove(toWindow: newWindow)
    }

    public override func didMoveToWindow() {
        if window == nil {
            surrender(tearingDown: false)
        }
        super.didMoveToWindow()
        if let window, !torn {
            let scale = window.screen.nativeScale
            if scale > 0, scale != contentScaleFactor, surface == nil {
                contentScaleFactor = scale
            }
            lastTimestamp = nil
            setNeedsTick()
        } else {
            pauseTicking()
            driver.invalidate()
        }
    }

    public override func didMoveToSuperview() {
        super.didMoveToSuperview()
        viewGeometryChanged()
    }

    public override func layoutSubviews() {
        super.layoutSubviews()
        viewGeometryChanged()
    }

    public override var frame: CGRect {
        didSet {
            if frame.size != oldValue.size { viewGeometryChanged() }
        }
    }

    public override var bounds: CGRect {
        didSet {
            if bounds.size != oldValue.size { viewGeometryChanged() }
        }
    }

    public override var contentScaleFactor: CGFloat {
        didSet {
            if contentScaleFactor != oldValue { viewGeometryChanged() }
        }
    }

    /// Hiding the view keeps its surface until it leaves its window or is torn down.
    public override var isHidden: Bool {
        didSet {
            if isHidden != oldValue { viewGeometryChanged() }
        }
    }

    private var canTick: Bool {
        window != nil && !torn && state.halt < .retained && SurfaceArbiter.shared.appPhase == .active
            && retiringSurface == nil
    }

    private func viewGeometryChanged() {
        guard canTick, currentViewState() != submittedView else { return }
        setNeedsTick()
    }

    /// Resumes ticking when the view is installed and the host can service it.
    public func setNeedsTick() {
        guard canTick else {
            pauseTicking()
            return
        }
        // An already waiting view wakes when the owner or its retirement goes away.
        if state.isWaitingForAnotherView && SurfaceArbiter.shared.isBlocked(self) { return }
        schedule.wake()
        if !driver.isRunning {
            cancelDeferredTick()
            driver.start()
        }
    }

    func sceneNeedsTick() {
        guard submittedView?.showsDrawable != false, retryTimer == nil,
              !SurfaceArbiter.shared.isBlocked(self) else { return }
        setNeedsTick()
    }

    /// Exposes the driver's state to the UIKit tests.
    var isDisplayLinkRunning: Bool { driver.isRunning }

    /// Detaches the surface (first), stops the display link and drops the callbacks. The view
    /// does not tick again. `EngineView` calls this when SwiftUI dismantles the view; call it
    /// yourself before discarding a view that is still in a window.
    ///
    /// Calling it again, also from a callback that this call runs (``EngineHost/onSurfaceEvent``,
    /// ``onStateChange``), does nothing more.
    public func tearDown() {
        surrender(tearingDown: true)  // First: closes GPU submission.
        pauseTicking()
        driver.invalidate()
        onFrame = nil
        onStateChange = nil
        engine.removeTickTarget(self)
    }

    // MARK: Ticking

    private func step(_ link: CADisplayLink) {
        guard !stepping else { return }
        guard canTick else {
            pauseTicking()
            return
        }
        stepping = true
        defer { stepping = false }
        if SurfaceArbiter.shared.isBlocked(self) {
            pauseTicking()
            var waiting = State()
            waiting.refusal = .noView
            waiting.isWaitingForAnotherView = true
            waiting.isRetiringSurface = retiringSurface != nil
            waiting.halt = state.halt
            publish(waiting)
            return
        }
        let currentAttachment = attachment
        let wakesBefore = schedule.wakes
        var view = currentViewState()
        if view.showsDrawable && state.halt == .none {
            let delta = lastTimestamp.map { link.timestamp - $0 }
                ?? (link.targetTimestamp - link.timestamp)
            lastTimestamp = link.timestamp
            frameIndex += 1
            if let onFrame {
                onFrame(FrameInfo(index: frameIndex, timestamp: link.timestamp,
                                  targetTimestamp: link.targetTimestamp, deltaTime: max(delta, 0),
                                  hostTime: EngineHost.now))
                guard canTick, attachment == currentAttachment else { return }
                view = currentViewState()
            }
        }
        do {
            let result: TickResult
            if let policy = cadencePolicy {
                let timing = DisplayLinkTiming.sample(
                    timestamp: link.timestamp, targetTimestamp: link.targetTimestamp,
                    period: link.targetTimestamp - link.timestamp)
                result = try engine.tick(layer: metalLayer, view: view,
                                         cadence: CadenceTick(policy: policy, power: .current, timing: timing))
            } else {
                result = try engine.tick(layer: metalLayer, view: view)
            }
            // A callback inside the tick (`EngineHost.onSurfaceEvent`) may have torn the view
            // down or taken it out of its window: a surface the tick opened is not claimed for
            // it, but detached and retired at once.
            if torn || attachment != currentAttachment {
                if let opened = result.opened, opened != surface {
                    let closed = EngineHost.closeSurface(opened)  // First: closes GPU submission.
                    SurfaceArbiter.shared.retire(opened, engine: engine, keepAlive: self)
                    if closed {
                        EngineHost.reportDetached(opened)
                    }
                }
                return
            }
            if let opened = result.opened, opened != surface {
                surface = opened
                SurfaceArbiter.shared.claim(self, surface: opened)
            }
            if let current = surface, result.surface != current {
                // The host retired this surface by itself (after a loss); a new one follows.
                surface = nil
                SurfaceArbiter.shared.ownerLost(self)
            }
            submittedView = view
            if let policy = cadencePolicy, let surface, let status = EngineHost.cadenceStatus,
               status.surface == surface, status.effective?.requested == policy.profile,
               status.effective?.adaptation == policy.adaptation {
                updatePreferredFrameRate(effective: status.effective?.profile)
            }
            if view.showsDrawable && state.halt == .quarantined && result.halt == .none {
                // The recovery tick skipped onFrame. Give the application the next refresh.
                schedule.wake()
            }
            var next = State()
            next.surface = surface
            next.surfaceState = result.state
            next.halt = result.halt
            next.refusal = result.refusal
            next.isRetiringSurface = retiringSurface != nil
            publish(next)
            // Lifecycle and window callbacks already stop or replace the current link.
            guard attachment == currentAttachment, !torn,
                  SurfaceArbiter.shared.appPhase == .active else { return }
            switch schedule.next(after: result, visible: view.showsDrawable, wakesBefore: wakesBefore) {
            case .displayLink: break
            case .visibility:
                pauseTicking()
                watchVisibility()
            case .retry(let interval):
                pauseTicking()
                retry(after: interval)
            case .stopped:
                pauseTicking()
            }
        } catch {
            if let error = error as? EngineError {
                var failed = state
                failed.lastError = error
                publish(failed)
            }
            if attachment == currentAttachment && schedule.wakes == wakesBefore {
                pauseTicking()
                watchVisibility()
            }
        }
    }

    private func updatePreferredFrameRate(effective: CadenceProfile? = nil) {
        if let fps = (effective ?? cadencePolicy?.profile)?.targetFramesPerSecond {
            let rate = Float(fps)
            driver.preferredFrameRateRange = CAFrameRateRange(minimum: rate, maximum: rate, preferred: rate)
        } else {
            driver.preferredFrameRateRange = preferredFrameRateRange
        }
    }

    private func pauseTicking() {
        driver.pause()
        lastTimestamp = nil
        cancelDeferredTick()
    }

    private func cancelDeferredTick() {
        retryTimer?.invalidate()
        retryTimer = nil
        if let visibilityObserver {
            CFRunLoopObserverInvalidate(visibilityObserver)
            self.visibilityObserver = nil
        }
    }

    private func retry(after interval: TimeInterval) {
        let timer = Timer(timeInterval: interval, repeats: false) { [weak self] _ in
            MainActor.assumeIsolated { self?.setNeedsTick() }
        }
        timer.tolerance = interval * 0.1
        retryTimer = timer
        RunLoop.main.add(timer, forMode: .common)
    }

    /// UIKit does not forward an ancestor's visibility or same-window reparenting to its
    /// descendants. Recheck when the main loop is already awake, without scheduling a wake.
    private func watchVisibility() {
        guard canTick, let submittedView else { return }
        let observer = CFRunLoopObserverCreateWithHandler(
            nil, CFRunLoopActivity.beforeWaiting.rawValue, true, CFIndex.max
        ) { [weak self] observer, _ in
            MainActor.assumeIsolated {
                guard let self else {
                    CFRunLoopObserverInvalidate(observer)
                    return
                }
                if self.isEffectivelyHidden != submittedView.hidden {
                    self.setNeedsTick()
                }
            }
        }
        visibilityObserver = observer
        CFRunLoopAddObserver(CFRunLoopGetMain(), observer, .commonModes)
    }

    /// The view as the host must see it: pixel size from the bounds and the content scale.
    private func currentViewState() -> ViewState {
        let scale = contentScaleFactor
        let width = (bounds.width * scale).rounded()
        let height = (bounds.height * scale).rounded()
        return ViewState(
            widthPixels: width.isFinite && width > 0 ? UInt32(min(width, 32_768)) : 0,
            heightPixels: height.isFinite && height > 0 ? UInt32(min(height, 32_768)) : 0,
            scale: Float(scale), inWindow: window != nil, hidden: isEffectivelyHidden)
    }

    private var isEffectivelyHidden: Bool {
        var view: UIView? = self
        while let current = view {
            if current.isHidden { return true }
            view = current.superview
        }
        return false
    }

    /// Gives up the view's surface, the one path for leaving the window and for ``tearDown()``.
    ///
    /// Closing GPU submission is the first thing it does. Then, before any application code runs
    /// (``EngineHost/onSurfaceEvent``, ``onStateChange``), the view lets go of the surface, marks
    /// itself torn down if asked, and hands the surface to the arbiter: a callback that reenters
    /// the view (tears it down, removes it from its window) finds no surface to detach or retire
    /// again. Without a surface it only marks the view torn down if asked.
    private func surrender(tearingDown: Bool) {
        guard let surface else {
            if tearingDown { torn = true }
            return
        }
        let closed = EngineHost.closeSurface(surface)
        self.surface = nil
        if tearingDown { torn = true }
        let retiring = SurfaceArbiter.shared.retire(surface, engine: engine, keepAlive: self)
        retiringSurface = retiring ? surface : nil
        pauseTicking()
        driver.invalidate()
        let previous = state
        var next = previous
        next.surface = nil
        next.surfaceState = retiring ? .detaching : .none
        next.isRetiringSurface = retiring
        state = next
        // A detached callback can drive the reaper before it returns. Publish the detaching
        // state only if the view still has it, so a nested retirement is never overwritten.
        if closed {
            EngineHost.reportDetached(surface)
        }
        if state == next, next != previous {
            onStateChange?(next)
        }
    }

    /// Publishes an error raised outside a tick (a camera gesture).
    func report(_ error: EngineError) {
        var failed = state
        failed.lastError = error
        publish(failed)
    }

    private func publish(_ next: State) {
        guard next != state else { return }
        state = next
        onStateChange?(next)
    }
}

private extension ViewState {
    var showsDrawable: Bool { inWindow && !hidden && widthPixels > 0 && heightPixels > 0 }
}

extension EngineUIView: TickTarget {}

extension EngineUIView: SurfaceRetirementObserver {
    func surfaceDidRetire(_ surface: SurfaceHandle) {
        guard retiringSurface == surface else { return }
        retiringSurface = nil
        var next = state
        next.isRetiringSurface = false
        if next.surface == nil {
            next.surfaceState = .none
        }
        publish(next)
        setNeedsTick()
    }
}
#endif
