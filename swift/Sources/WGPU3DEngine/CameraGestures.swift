#if canImport(UIKit)
import UIKit

/// The built-in camera gestures of ``EngineUIView``: one-finger drag orbits, two-finger drag
/// pans, pinch zooms. Each gesture calls the engine's orbit controller, which applies the
/// result to the camera; the scene change wakes the view.
@MainActor
final class CameraGestureController: NSObject, UIGestureRecognizerDelegate {
    private weak var view: EngineUIView?
    private let orbit = UIPanGestureRecognizer()
    private let pan = UIPanGestureRecognizer()
    private let pinch = UIPinchGestureRecognizer()
    private var lastPinchScale: CGFloat = 1

    /// Radians of orbit per point of drag.
    var radiansPerPoint: Float = 0.01

    var isEnabled = true {
        didSet {
            for recognizer in [orbit, pan, pinch] as [UIGestureRecognizer] {
                recognizer.isEnabled = isEnabled
            }
        }
    }

    init(view: EngineUIView) {
        self.view = view
        super.init()
    }

    func install() {
        guard let view else { return }
        orbit.minimumNumberOfTouches = 1
        orbit.maximumNumberOfTouches = 1
        orbit.addTarget(self, action: #selector(handleOrbit(_:)))
        pan.minimumNumberOfTouches = 2
        pan.maximumNumberOfTouches = 2
        pan.addTarget(self, action: #selector(handlePan(_:)))
        pinch.addTarget(self, action: #selector(handlePinch(_:)))
        for recognizer in [orbit, pan, pinch] as [UIGestureRecognizer] {
            recognizer.delegate = self
            view.addGestureRecognizer(recognizer)
        }
    }

    @objc private func handleOrbit(_ recognizer: UIPanGestureRecognizer) {
        guard let view, recognizer.state == .changed else { return }
        let delta = recognizer.translation(in: view)
        recognizer.setTranslation(.zero, in: view)
        // Dragging right turns the scene to the right: the eye moves the other way.
        try? view.engine.orbitRotate(yaw: -Float(delta.x) * radiansPerPoint,
                                     pitch: Float(delta.y) * radiansPerPoint)
    }

    @objc private func handlePan(_ recognizer: UIPanGestureRecognizer) {
        guard let view, recognizer.state == .changed else { return }
        let delta = recognizer.translation(in: view)
        recognizer.setTranslation(.zero, in: view)
        let scale = Float(view.contentScaleFactor)
        try? view.engine.orbitPan(dxPixels: Float(delta.x) * scale,
                                  dyPixels: Float(delta.y) * scale)
    }

    @objc private func handlePinch(_ recognizer: UIPinchGestureRecognizer) {
        guard let view else { return }
        switch recognizer.state {
        case .began:
            lastPinchScale = recognizer.scale
        case .changed:
            let scale = recognizer.scale
            if lastPinchScale > 0, scale > 0 {
                try? view.engine.orbitZoom(by: Float(scale / lastPinchScale))
            }
            lastPinchScale = scale
        default:
            lastPinchScale = 1
        }
    }

    func gestureRecognizer(_ gestureRecognizer: UIGestureRecognizer,
                           shouldRecognizeSimultaneouslyWith other: UIGestureRecognizer) -> Bool {
        // Pinch and two-finger pan together; the one-finger orbit alone.
        let pair: Set<ObjectIdentifier> = [ObjectIdentifier(pan), ObjectIdentifier(pinch)]
        return pair.contains(ObjectIdentifier(gestureRecognizer))
            && pair.contains(ObjectIdentifier(other))
    }
}
#endif
