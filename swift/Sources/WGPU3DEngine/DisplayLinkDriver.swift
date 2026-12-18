#if canImport(UIKit)
import QuartzCore
import UIKit

/// Drives a callback from a `CADisplayLink` on the main run loop.
///
/// The run loop retains a display link, and a display link retains its target. The target here
/// is a small proxy that holds the driver weakly, so a forgotten driver never keeps itself (or
/// its view) alive; `invalidate()` removes the link from the run loop. The link exists only
/// while it is started, and is paused rather than removed when nothing needs a tick.
@MainActor
final class DisplayLinkDriver {
    private let onStep: (CADisplayLink) -> Void
    private var link: CADisplayLink?

    /// The frame rate range asked of the system. With `CADisableMinimumFrameDurationOnPhone` in
    /// the app's Info.plist, ProMotion displays can run up to 120 Hz.
    var preferredFrameRateRange: CAFrameRateRange = .default {
        didSet {
            if preferredFrameRateRange != oldValue {
                link?.preferredFrameRateRange = preferredFrameRateRange
            }
        }
    }

    init(onStep: @escaping (CADisplayLink) -> Void) {
        self.onStep = onStep
    }

    /// Whether a link exists and is not paused.
    var isRunning: Bool { link.map { !$0.isPaused } ?? false }

    /// Creates the link if needed and unpauses it.
    func start() {
        if let link {
            if link.isPaused { link.isPaused = false }
            return
        }
        let proxy = DisplayLinkProxy(driver: self)
        let link = CADisplayLink(target: proxy, selector: #selector(DisplayLinkProxy.step(_:)))
        link.preferredFrameRateRange = preferredFrameRateRange
        link.add(to: .main, forMode: .common)
        self.link = link
    }

    /// Pauses the link; ``start()`` resumes it.
    func pause() {
        link?.isPaused = true
    }

    /// Removes the link from the run loop.
    func invalidate() {
        link?.invalidate()
        link = nil
    }

    fileprivate func step(_ link: CADisplayLink) {
        guard self.link === link, !link.isPaused else { return }
        onStep(link)
    }
}

/// The display link's target: forwards to the driver, which it does not retain. Display links
/// added to the main run loop fire on the main thread.
@MainActor
private final class DisplayLinkProxy: NSObject {
    private weak var driver: DisplayLinkDriver?

    init(driver: DisplayLinkDriver) {
        self.driver = driver
    }

    @objc func step(_ link: CADisplayLink) {
        guard let driver else {
            // The driver is gone without invalidating: stop firing.
            link.invalidate()
            return
        }
        driver.step(link)
    }
}
#endif
