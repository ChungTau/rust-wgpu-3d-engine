import Foundation
import WGPU3DEngineFFI

/// Process-wide host settings. See ``EngineHost/configure(_:)``.
public struct HostConfiguration: Equatable, Sendable {
    /// How long the application must stay active before rendering resumes, in seconds.
    /// The first activation can open on its first eligible tick. After the app first leaves
    /// the active phase, this interval outlasts the brief activation that locking a device
    /// can produce. Pass nil for the library's default (50 ms).
    public var settleInterval: TimeInterval?
    /// The initial render mode. Default: ``RenderMode/onDemand``, which draws nothing for an
    /// idle scene; choose ``RenderMode/continuous`` for a frame at every display refresh.
    public var renderMode: RenderMode
    /// Bytes of per-draw immediate data (`var<immediate>` in WGSL) the device enables: 0 (off,
    /// the default) or a multiple of 4 up to 256. See ``Engine/setImmediates(_:of:)``.
    public var immediateSize: Int

    public init(settleInterval: TimeInterval? = nil, renderMode: RenderMode = .onDemand,
                immediateSize: Int = 0) {
        self.settleInterval = settleInterval
        self.renderMode = renderMode
        self.immediateSize = immediateSize
    }
}

/// A lifecycle notification handled by the package's lifecycle observer, reported to
/// ``EngineHost/onLifecycleEvent``.
public struct LifecycleEvent: Equatable, Sendable, Codable {
    /// Which notification.
    public enum Kind: String, Sendable, Codable, CaseIterable {
        case willResignActive
        case didEnterBackground
        case willEnterForeground
        case didBecomeActive
        case memoryWarning

        /// Whether the handler must close GPU submission as its very first statement. For these
        /// kinds the observer reports no ``Stage/before`` stage: nothing may run before the close.
        public var closesSubmission: Bool {
            self == .willResignActive || self == .didEnterBackground
        }
    }

    /// When, relative to the handler's own host calls, the event is reported.
    public enum Stage: String, Sendable, Codable, CaseIterable {
        /// Before the handler's host calls. Not reported for kinds that close submission.
        case before
        /// Right after `w3d_host_close`, before the phase is reported. Only for kinds that close
        /// submission.
        case afterClose
        /// After all of the handler's host calls.
        case after
    }

    public var kind: Kind
    public var stage: Stage
    /// Host clock time (``EngineHost/now``) when the stage was reached.
    public var hostTime: UInt64
}

/// A change of a surface's ownership, reported to ``EngineHost/onSurfaceEvent``.
public struct SurfaceEvent: Equatable, Sendable, Codable {
    public enum Kind: String, Sendable, Codable, CaseIterable {
        /// A tick opened the surface on a layer.
        case opened
        /// The application asked for the surface to be detached.
        case detached
        /// The surface was retired and its layer released.
        case retired
        /// As ``retired``; some of its GPU work had ended with an error.
        case retiredWithError
        /// The host retired the surface by itself (after a lost surface or device).
        case retiredByHost
        /// The host keeps the surface and its layer for the rest of the process.
        case keptForProcess
    }

    public var kind: Kind
    public var surface: SurfaceHandle
    /// Host clock time (``EngineHost/now``) of the event.
    public var hostTime: UInt64
}

/// The process-wide host: configuration, lifecycle, status and diagnostics.
///
/// One surface can be live per process. Every member that calls the library is isolated to the
/// main actor, because the C ABI requires the UI thread for them. The version queries and the
/// clock may be used from any thread.
@MainActor
public enum EngineHost {
    // MARK: Library

    /// The ABI revision of the linked library (`w3d_abi_version`). Any thread.
    public nonisolated static var abiVersion: UInt32 { w3d_abi_version() }

    /// The ABI revision of the header this package was compiled against (`W3D_ABI_VERSION`).
    public nonisolated static var headerABIVersion: UInt32 { UInt32(W3D_ABI_VERSION) }

    /// The library's version string, for example "0.1.0". Any thread.
    public nonisolated static var version: String {
        readCString { buffer, capacity in w3d_version_string(buffer, capacity) } ?? ""
    }

    /// The host clock in nanoseconds: monotonic, and the time base of every `*Nanoseconds`
    /// field. Any thread.
    public nonisolated static var now: UInt64 { w3d_host_now_ns() }

    /// Throws ``EngineError/Code-swift.enum/unsupported`` if the linked library does not
    /// implement the ABI revision of the header. ``Engine/init(configuration:)`` checks this
    /// before anything else. Any thread.
    public nonisolated static func verifyABI() throws {
        let linked = abiVersion
        let expected = headerABIVersion
        guard linked == expected else {
            throw EngineError(.unsupported,
                              "the linked library implements ABI \(linked), the header \(expected)")
        }
    }

    // MARK: Configuration

    private static var configured = false
    private static var currentRenderMode = RenderMode.onDemand

    /// Sets the host's configuration, once per process. Optional; call it before the package
    /// reports the first phase or ticks the first engine, which configure the defaults
    /// otherwise. Throws ``EngineError/Code-swift.enum/refused`` if the host is
    /// already configured, and ``EngineError/Code-swift.enum/invalidArgument`` if the settle
    /// interval is NaN or infinite.
    ///
    /// The first successful configuration starts Metal shader compiler prewarming in the
    /// background. Set the `W3D_PREWARM` environment variable to `0` before launch to opt out.
    public static func configure(_ configuration: HostConfiguration) throws {
        var config = W3DHostConfig()
        if let interval = configuration.settleInterval {
            config.settle_ns = try settleNanoseconds(interval)
        }
        config.render_mode = configuration.renderMode.cValue.rawValue
        config.immediate_size = UInt32(clamping: configuration.immediateSize)
        try check(w3d_host_configure(&config))
        configured = true
        currentRenderMode = configuration.renderMode
    }

    /// The settle interval in nanoseconds: negative is 0, 2^64 ns or more is `UInt64.max`, and
    /// NaN or an infinity throws ``EngineError/Code-swift.enum/invalidArgument``.
    nonisolated static func settleNanoseconds(_ interval: TimeInterval) throws -> UInt64 {
        guard interval.isFinite else {
            throw EngineError(.invalidArgument, "the settle interval must be finite, got \(interval)")
        }
        let nanoseconds = max(interval, 0) * 1e9
        // 2^64: the first double that `UInt64(_:)` cannot represent.
        guard nanoseconds < 18_446_744_073_709_551_616.0 else { return UInt64.max }
        return UInt64(nanoseconds)
    }

    /// Configures the defaults unless the application configured the host already.
    ///
    /// Called before the first phase report and before every tick so the host starts with
    /// its selected settings.
    static func ensureConfigured() {
        guard !configured else { return }
        configured = true
        var config = W3DHostConfig()
        config.render_mode = currentRenderMode.cValue.rawValue
        // REFUSED means someone configured the host through the C ABI directly: keep theirs.
        _ = w3d_host_configure(&config)
    }

    /// When frames are drawn, for every view. Setting it resumes every view's display link.
    /// Default: ``RenderMode/onDemand``, or what ``configure(_:)`` chose.
    public static var renderMode: RenderMode {
        get { currentRenderMode }
        set {
            if w3d_host_set_render_mode(newValue.cValue) == W3D_STATUS_OK {
                currentRenderMode = newValue
            }
            SurfaceArbiter.shared.wakeAll()
        }
    }

    // MARK: Status

    /// The host's status.
    public static var status: HostStatus {
        var out = W3DHostStatus()
        guard w3d_host_status(&out) == W3D_STATUS_OK else { return .unavailable }
        return HostStatus(out)
    }

    /// The lifecycle counters, or nil if the render thread has not published any yet.
    public static var diagnostics: Diagnostics? {
        var out = W3DDiagnostics()
        guard w3d_host_diagnostics(&out) == W3D_STATUS_OK else { return nil }
        return Diagnostics(out)
    }

    // MARK: Lifecycle

    /// Closes GPU submission. On iOS the package's lifecycle observer calls this as the first
    /// statement of its will-resign-active and did-enter-background handlers; call it yourself
    /// only if you drive the lifecycle without that observer (for example on macOS).
    public static func close(_ reason: CloseReason) {
        _ = w3d_host_close(reason.cValue)
        let arbiter = SurfaceArbiter.shared
        if reason == .background {
            arbiter.setAppPhase(.background)
        } else if arbiter.appPhase == .active {
            arbiter.setAppPhase(.inactive)
        }
    }

    /// Reports the application phase. On iOS the package's lifecycle observer does this; call it
    /// yourself only if you drive the lifecycle without that observer (for example on macOS,
    /// where nothing renders until the phase is ``AppPhase/active``).
    public static func setAppPhase(_ phase: AppPhase) {
        ensureConfigured()
        if w3d_host_app_phase(phase.cValue) == W3D_STATUS_OK {
            SurfaceArbiter.shared.setAppPhase(phase)
        }
    }

    /// Reports a memory warning: rebuildable caches are dropped on the render thread and one
    /// frame follows. On iOS the lifecycle observer forwards the system's memory warnings.
    public static func memoryWarning() {
        _ = w3d_host_memory_warning()
        SurfaceArbiter.shared.wakeAll()
    }

    /// Called for every stage of every lifecycle notification that the package's observer
    /// handles (iOS). Use it to log or audit; it must not call ``close(_:)`` or
    /// ``setAppPhase(_:)`` itself.
    public static var onLifecycleEvent: ((LifecycleEvent) -> Void)?

    /// Called whenever a surface is opened, detached or retired, by any view. A surface is
    /// reported ``SurfaceEvent/Kind/detached`` at most once. When ``EngineUIView`` reports it, the
    /// view has already given the surface up: calling ``EngineUIView/tearDown()`` or removing the
    /// view from its window inside the callback detaches nothing more.
    public static var onSurfaceEvent: ((SurfaceEvent) -> Void)?

    static func report(_ kind: LifecycleEvent.Kind, _ stage: LifecycleEvent.Stage) {
        onLifecycleEvent?(LifecycleEvent(kind: kind, stage: stage, hostTime: now))
    }

    static func report(_ kind: SurfaceEvent.Kind, _ surface: SurfaceHandle) {
        switch kind {
        case .opened, .retired, .retiredWithError, .retiredByHost:
            // The handle is new, or the host no longer knows it: forget its detach report.
            detachedSurfaces.remove(surface)
        case .detached, .keptForProcess:
            // A kept surface stays registered: a later detach must not report it again.
            break
        }
        onSurfaceEvent?(SurfaceEvent(kind: kind, surface: surface, hostTime: now))
    }

    // MARK: Surfaces (for custom hosts)

    /// Starts detaching a surface: closes GPU submission first, then lets the render thread drop
    /// the surface once all of its GPU work has completed. Returns at once. Make this the first
    /// statement of the code that learns the hosting view left its window. Then keep the view
    /// (and its layer) alive and call ``destroy(_:)`` on later ticks until it retires.
    ///
    /// ``EngineUIView`` does all of this by itself. A stale handle is ignored. Detaching a surface
    /// again (before it retires) is harmless: ``onSurfaceEvent`` reports
    /// ``SurfaceEvent/Kind/detached`` once per surface.
    public static func detach(_ surface: SurfaceHandle) {
        if closeSurface(surface) {
            reportDetached(surface)
        }
    }

    /// Surfaces whose ``SurfaceEvent/Kind/detached`` event was reported and that have not retired.
    private static var detachedSurfaces: Set<SurfaceHandle> = []

    /// Closes GPU submission for `surface` (`w3d_surface_detach`) and reports nothing: no
    /// application code runs. Returns whether the library knew the surface.
    ///
    /// Callers that own the surface give up their ownership (and hand the surface to the
    /// ``SurfaceArbiter``) before they call ``reportDetached(_:)``, so that a callback reentering
    /// them finds nothing left to detach.
    static func closeSurface(_ surface: SurfaceHandle) -> Bool {
        w3d_surface_detach(surface.rawValue) == W3D_STATUS_OK
    }

    /// Reports ``SurfaceEvent/Kind/detached`` for `surface`, unless it was reported already.
    /// Runs application code (``onSurfaceEvent``).
    static func reportDetached(_ surface: SurfaceHandle) {
        guard detachedSurfaces.insert(surface).inserted else { return }
        report(.detached, surface)
    }

    /// Retires a detached surface and releases its layer. Returns ``RetireResult/refused`` until
    /// the render thread has dropped the surface: keep ticking and call again.
    public static func destroy(_ surface: SurfaceHandle) throws -> RetireResult {
        let result = try destroySurface(surface)
        if let event = result.retirementEvent, !SurfaceArbiter.shared.finish(surface, event: event) {
            report(event, surface)
        }
        return result
    }

    /// Attempts to destroy a surface without invoking application callbacks.
    static func destroySurface(_ surface: SurfaceHandle) throws -> RetireResult {
        var out = W3DDestroyResult(0)
        try check(w3d_surface_destroy(surface.rawValue, &out))
        return RetireResult(cValue: out.rawValue)
    }
}

extension RetireResult {
    var retirementEvent: SurfaceEvent.Kind? {
        switch self {
        case .retired: return .retired
        case .retiredWithError: return .retiredWithError
        case .refused: return nil
        }
    }
}
