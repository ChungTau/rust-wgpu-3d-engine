#if canImport(UIKit)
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
/// **Pausing.** In on-demand mode the display link pauses while the scene is idle. Any scene
/// change through the engine, ``Engine/requestFrame()``, a layout change, a change of
/// `isHidden`, a lifecycle event or ``setNeedsTick()`` resumes it. Hiding an ancestor is not
/// observed: call ``setNeedsTick()`` after showing it again.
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

    /// Called on the main thread once per tick, before the engine is ticked: update the scene
    /// here. Scene changes made here are drawn in this tick's frame.
    public var onFrame: ((FrameInfo) -> Void)?

    /// Called on the main thread when ``state`` changes.
    public var onStateChange: ((State) -> Void)?

    /// What the view's surface is doing.
    public private(set) var state = State()

    /// The frame rate range asked of the display link. Add `CADisableMinimumFrameDurationOnPhone`
    /// (true) to the app's Info.plist to let ProMotion iPhones go above 60 Hz.
    public var preferredFrameRateRange: CAFrameRateRange = .default {
        didSet { driver.preferredFrameRateRange = preferredFrameRateRange }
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
    private var torn = false
    /// Counts ``setNeedsTick()`` calls, so that a tick pauses the display link only if nothing
    /// asked for a tick while it ran (a callback inside it may have).
    private var wakes: UInt64 = 0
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
        if newWindow == nil {
            surrender(tearingDown: false)  // First: closes GPU submission.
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
            driver.start()
        } else {
            driver.invalidate()
        }
    }

    public override func layoutSubviews() {
        super.layoutSubviews()
        setNeedsTick()
    }

    /// Hiding the view does not release its surface: another view keeps waiting until this one
    /// leaves its window or is torn down.
    public override var isHidden: Bool {
        didSet { setNeedsTick() }
    }

    /// Resumes ticking (if the view is in a window). The package calls this on every scene
    /// change, lifecycle event and layout change.
    public func setNeedsTick() {
        wakes &+= 1
        guard window != nil, !torn else { return }
        driver.start()
    }

    /// Detaches the surface (first), stops the display link and drops the callbacks. The view
    /// does not tick again. `EngineView` calls this when SwiftUI dismantles the view; call it
    /// yourself before discarding a view that is still in a window.
    ///
    /// Calling it again, also from a callback that this call runs (``EngineHost/onSurfaceEvent``,
    /// ``onStateChange``), does nothing more.
    public func tearDown() {
        surrender(tearingDown: true)  // First: closes GPU submission.
        driver.invalidate()
        onFrame = nil
        onStateChange = nil
        engine.removeTickTarget(self)
    }

    // MARK: Ticking

    private func step(_ link: CADisplayLink) {
        guard window != nil, !torn else {
            driver.invalidate()
            return
        }
        if SurfaceArbiter.shared.isBlocked(self) {
            driver.pause()
            lastTimestamp = nil
            var waiting = State()
            waiting.refusal = .noView
            waiting.isWaitingForAnotherView = true
            waiting.halt = state.halt
            publish(waiting)
            return
        }
        let delta = lastTimestamp.map { link.timestamp - $0 } ?? (link.targetTimestamp - link.timestamp)
        lastTimestamp = link.timestamp
        frameIndex += 1
        if let onFrame {
            onFrame(FrameInfo(index: frameIndex, timestamp: link.timestamp,
                              targetTimestamp: link.targetTimestamp, deltaTime: max(delta, 0),
                              hostTime: EngineHost.now))
            // The callback may have removed the view from its window.
            guard window != nil, !torn else { return }
        }
        let wakesBefore = wakes
        do {
            let result = try engine.tick(layer: metalLayer, view: currentViewState())
            // A callback inside the tick (`EngineHost.onSurfaceEvent`) may have torn the view
            // down or taken it out of its window: a surface the tick opened is not claimed for
            // it, but detached and retired at once.
            if window == nil || torn {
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
            var next = State()
            next.surface = surface
            next.surfaceState = result.state
            next.halt = result.halt
            next.refusal = result.refusal
            next.isRetiringSurface = state.isRetiringSurface
            publish(next)
            // `onStateChange` may have torn the view down or taken it out of its window.
            guard window != nil, !torn else { return }
            if !result.wantsTick {
                pause(unlessWokenSince: wakesBefore)
            }
        } catch let error as EngineError {
            var failed = state
            failed.lastError = error
            publish(failed)
            guard window != nil, !torn else { return }
            pause(unlessWokenSince: wakesBefore)
        } catch {
            pause(unlessWokenSince: wakesBefore)
        }
    }

    /// Pauses the display link, unless ``setNeedsTick()`` was called since `wakes` was read.
    private func pause(unlessWokenSince before: UInt64) {
        guard wakes == before else { return }
        driver.pause()
        lastTimestamp = nil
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
        SurfaceArbiter.shared.retire(surface, engine: engine, keepAlive: self)
        driver.invalidate()
        lastTimestamp = nil
        // Application code from here on: the view's state has already changed.
        if closed {
            EngineHost.reportDetached(surface)
        }
        var next = state
        next.surface = nil
        next.surfaceState = .detaching
        next.isRetiringSurface = true
        publish(next)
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

extension EngineUIView: TickTarget {}

extension EngineUIView: SurfaceRetirementObserver {
    func surfaceDidRetire(_ surface: SurfaceHandle) {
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
