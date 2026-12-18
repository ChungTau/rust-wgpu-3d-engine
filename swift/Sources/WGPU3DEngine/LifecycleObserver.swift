import Foundation
import WGPU3DEngineFFI
#if canImport(UIKit)
import UIKit
#endif

extension EngineHost {
    /// Installs the process-wide lifecycle observer, once; later calls do nothing.
    ///
    /// On iOS (and other UIKit platforms) the observer forwards the application's lifecycle to
    /// the host, in the order the host requires:
    ///
    /// * will-resign-active: `w3d_host_close(RESIGN)` as the first statement, then the INACTIVE
    ///   phase;
    /// * did-enter-background: `w3d_host_close(BACKGROUND)` as the first statement, then the
    ///   BACKGROUND phase;
    /// * will-enter-foreground: the INACTIVE phase;
    /// * did-become-active: the ACTIVE phase, then every view resumes ticking;
    /// * memory warning: `w3d_host_memory_warning`.
    ///
    /// When installed it reports the current application state as the initial phase. In an app
    /// extension, where `UIApplication.shared` is unavailable, it reports ACTIVE initially and
    /// follows the extension host's notifications instead.
    ///
    /// ``Engine/init(configuration:)`` installs it. Elsewhere (macOS) this does nothing: report
    /// the phase with ``setAppPhase(_:)`` and closes with ``close(_:)`` yourself.
    public static func installLifecycleObserver() {
        #if canImport(UIKit)
        LifecycleObserver.installOnce()
        #endif
    }
}

#if canImport(UIKit)
/// Forwards UIKit lifecycle notifications to the host. Installed once, never removed.
@MainActor
final class LifecycleObserver: NSObject {
    private static var installed: LifecycleObserver?

    static func installOnce() {
        guard installed == nil else { return }
        // The host must be configured before the first phase report (see
        // `EngineHost.ensureConfigured`).
        EngineHost.ensureConfigured()
        let observer = LifecycleObserver()
        installed = observer
        observer.seedPhase()
        observer.observe()
    }

    /// The application object, if this process has one (not in app extensions). Looked up
    /// dynamically so that the package also compiles for extension-only targets.
    private static var application: UIApplication? {
        guard Bundle.main.bundleURL.pathExtension != "appex" else { return nil }
        return UIApplication.value(forKeyPath: "sharedApplication") as? UIApplication
    }

    private func seedPhase() {
        guard let application = Self.application else {
            EngineHost.setAppPhase(.active)
            return
        }
        switch application.applicationState {
        case .active:
            EngineHost.setAppPhase(.active)
        case .background:
            EngineHost.close(.background)
            EngineHost.setAppPhase(.background)
        default:
            EngineHost.setAppPhase(.inactive)
        }
    }

    private func observe() {
        let center = NotificationCenter.default
        let pairs: [(Notification.Name, Selector)] = [
            (UIApplication.willResignActiveNotification, #selector(willResignActive)),
            (UIApplication.didEnterBackgroundNotification, #selector(didEnterBackground)),
            (UIApplication.willEnterForegroundNotification, #selector(willEnterForeground)),
            (UIApplication.didBecomeActiveNotification, #selector(didBecomeActive)),
            (UIApplication.didReceiveMemoryWarningNotification, #selector(memoryWarning)),
            (.NSExtensionHostWillResignActive, #selector(willResignActive)),
            (.NSExtensionHostDidEnterBackground, #selector(didEnterBackground)),
            (.NSExtensionHostWillEnterForeground, #selector(willEnterForeground)),
            (.NSExtensionHostDidBecomeActive, #selector(didBecomeActive)),
        ]
        for (name, selector) in pairs {
            center.addObserver(self, selector: selector, name: name, object: nil)
        }
    }

    // UIKit posts these on the main thread.

    @objc private func willResignActive() {
        EngineHost.close(.resign)
        EngineHost.report(.willResignActive, .afterClose)
        EngineHost.setAppPhase(.inactive)
        EngineHost.report(.willResignActive, .after)
    }

    @objc private func didEnterBackground() {
        EngineHost.close(.background)
        EngineHost.report(.didEnterBackground, .afterClose)
        EngineHost.setAppPhase(.background)
        EngineHost.report(.didEnterBackground, .after)
    }

    @objc private func willEnterForeground() {
        EngineHost.report(.willEnterForeground, .before)
        EngineHost.setAppPhase(.inactive)
        EngineHost.report(.willEnterForeground, .after)
    }

    @objc private func didBecomeActive() {
        EngineHost.report(.didBecomeActive, .before)
        EngineHost.setAppPhase(.active)
        EngineHost.report(.didBecomeActive, .after)
    }

    @objc private func memoryWarning() {
        EngineHost.report(.memoryWarning, .before)
        _ = w3d_host_memory_warning()
        SurfaceArbiter.shared.wakeAll()
        EngineHost.report(.memoryWarning, .after)
    }
}
#endif
