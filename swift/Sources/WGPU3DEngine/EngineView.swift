#if canImport(UIKit) && canImport(SwiftUI)
import QuartzCore
import SwiftUI
import UIKit

/// A SwiftUI view that shows an ``Engine``, backed by an ``EngineUIView``.
///
/// ```swift
/// EngineView(engine: engine)
///     .cameraControls(true)
///     .preferredFrameRateRange(CAFrameRateRange(minimum: 30, maximum: 120, preferred: 120))
///     .onFrame { frame in try? engine.setTransform(spin(frame.timestamp), of: node) }
/// ```
///
/// The underlying view keeps the engine it was created with; to show another engine, give the
/// `EngineView` a new identity (for example with `.id(...)`); debug builds assert this. When SwiftUI removes the view, its
/// surface is detached first and retired in the background (see ``EngineUIView``).
public struct EngineView: UIViewRepresentable {
    private let engine: Engine
    private var cameraControlsEnabled = true
    private var frameRateRange: CAFrameRateRange = .default
    private var cadence: CadencePolicy?
    private var frameHandler: ((FrameInfo) -> Void)?
    private var stateHandler: ((EngineUIView.State) -> Void)?

    /// Shows `engine`, with the built-in camera gestures enabled.
    public init(engine: Engine) {
        self.engine = engine
    }

    public func makeUIView(context: Context) -> EngineUIView {
        let view = EngineUIView(engine: engine, cameraControls: cameraControlsEnabled,
                                preferredFrameRateRange: frameRateRange)
        apply(to: view)
        return view
    }

    public func updateUIView(_ view: EngineUIView, context: Context) {
        assert(view.engine === engine,
               "EngineView keeps the engine it was created with; give the view a new identity with .id(...) to show another engine")
        apply(to: view)
    }

    public static func dismantleUIView(_ view: EngineUIView, coordinator: Void) {
        view.tearDown()
    }

    private func apply(to view: EngineUIView) {
        view.cameraControls = cameraControlsEnabled
        view.preferredFrameRateRange = frameRateRange
        view.cadencePolicy = cadence
        view.onFrame = frameHandler
        view.onStateChange = stateHandler
    }

    /// Enables or disables the built-in camera gestures (one-finger orbit, two-finger pan,
    /// pinch zoom).
    public func cameraControls(_ enabled: Bool) -> EngineView {
        var copy = self
        copy.cameraControlsEnabled = enabled
        return copy
    }

    /// The frame rate range asked of the display link.
    public func preferredFrameRateRange(_ range: CAFrameRateRange) -> EngineView {
        var copy = self
        copy.frameRateRange = range
        return copy
    }

    /// Opts this view into the host's timed cadence. Nil uses the legacy frame rate range.
    public func cadencePolicy(_ policy: CadencePolicy?) -> EngineView {
        var copy = self
        copy.cadence = policy
        return copy
    }

    /// Called on the main thread once per tick, before the engine is ticked.
    public func onFrame(_ handler: @escaping (FrameInfo) -> Void) -> EngineView {
        var copy = self
        copy.frameHandler = handler
        return copy
    }

    /// Called on the main thread when the view's surface state changes.
    public func onStateChange(_ handler: @escaping (EngineUIView.State) -> Void) -> EngineView {
        var copy = self
        copy.stateHandler = handler
        return copy
    }
}
#endif
