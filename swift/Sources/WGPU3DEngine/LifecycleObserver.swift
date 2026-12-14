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
            _ = w3d_host_app_phase(W3D_APP_PHASE_ACTIVE)
            return
        }
        switch application.applicationState {
        case .active:
            _ = w3d_host_app_phase(W3D_APP_PHASE_ACTIVE)
        case .background:
            _ = w3d_host_close(W3D_CLOSE_REASON_BACKGROUND)
            _ = w3d_host_app_phase(W3D_APP_PHASE_BACKGROUND)
        default:
            _ = w3d_host_app_phase(W3D_APP_PHASE_INACTIVE)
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
        _ = w3d_host_close(W3D_CLOSE_REASON_RESIGN)
        EngineHost.report(.willResignActive, .afterClose)
        _ = w3d_host_app_phase(W3D_APP_PHASE_INACTIVE)
        EngineHost.report(.willResignActive, .after)
    }

    @objc private func didEnterBackground() {
        _ = w3d_host_close(W3D_CLOSE_REASON_BACKGROUND)
        EngineHost.report(.didEnterBackground, .afterClose)
        _ = w3d_host_app_phase(W3D_APP_PHASE_BACKGROUND)
        EngineHost.report(.didEnterBackground, .after)
    }

    @objc private func willEnterForeground() {
        EngineHost.report(.willEnterForeground, .before)
        _ = w3d_host_app_phase(W3D_APP_PHASE_INACTIVE)
        EngineHost.report(.willEnterForeground, .after)
    }

    @objc private func didBecomeActive() {
        EngineHost.report(.didBecomeActive, .before)
        _ = w3d_host_app_phase(W3D_APP_PHASE_ACTIVE)
        SurfaceArbiter.shared.wakeAll()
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
