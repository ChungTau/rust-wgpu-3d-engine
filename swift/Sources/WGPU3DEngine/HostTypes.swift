import WGPU3DEngineFFI

// Enumerations of the host's lifecycle, mirroring the C ABI. Each one encodes to JSON as its
// case name, and converts to and from the C value with `init(cValue:)` / `cValue`. Unknown C
// values map to a documented fallback instead of trapping.

/// When frames are drawn. Process-wide; see ``EngineHost/renderMode``.
public enum RenderMode: String, Sendable, Codable, CaseIterable {
    /// One frame per display refresh while a surface is open. Scene changes between two
    /// refreshes are drawn by the next refresh's frame and cost no frame of their own; if the
    /// display link stops, a change of the attached engine is drawn 50 ms after the last
    /// refresh (one and a half refresh periods below 30 Hz), and then at once, as on demand.
    case continuous
    /// A frame only when the scene changed or one was requested. An idle scene submits nothing
    /// and the display link pauses. The default.
    case onDemand

    var cValue: W3DRenderMode {
        switch self {
        case .continuous: return W3D_RENDER_MODE_CONTINUOUS
        case .onDemand: return W3D_RENDER_MODE_ON_DEMAND
        }
    }
}

/// The application's phase, as the platform reports it.
public enum AppPhase: String, Sendable, Codable, CaseIterable {
    case inactive
    case background
    case active

    var cValue: W3DAppPhase {
        switch self {
        case .inactive: return W3D_APP_PHASE_INACTIVE
        case .background: return W3D_APP_PHASE_BACKGROUND
        case .active: return W3D_APP_PHASE_ACTIVE
        }
    }
}

/// Why GPU submission is being closed.
public enum CloseReason: String, Sendable, Codable, CaseIterable {
    /// The application will resign active.
    case resign
    /// The application entered the background.
    case background

    var cValue: W3DCloseReason {
        switch self {
        case .resign: return W3D_CLOSE_REASON_RESIGN
        case .background: return W3D_CLOSE_REASON_BACKGROUND
        }
    }
}

/// Why an epoch of GPU submission was closed, as recorded in ``Diagnostics/lastCloseReason``.
public enum EpochCloseReason: String, Sendable, Codable, CaseIterable {
    /// The application resigned active.
    case resign
    /// The application entered the background.
    case background
    /// A surface was detached (`w3d_surface_detach`).
    case detach

    /// The reason for `W3DDiagnostics.last_close_reason` (1 resign, 2 background, 3 detach);
    /// nil for 0 (no epoch closed yet) or an unknown value.
    init?(diagnosticsValue: UInt32) {
        switch diagnosticsValue {
        case 1: self = .resign
        case 2: self = .background
        case 3: self = .detach
        default: return nil
        }
    }
}

/// State of the current surface.
public enum SurfaceState: String, Sendable, Codable, CaseIterable {
    /// No surface.
    case none
    /// Opened by a tick; the render thread has not drawn yet.
    case opening
    /// Drawing.
    case running
    /// The view's size changed; the surface is reconfigured once its GPU work has finished.
    case resizePending
    /// The surface was lost; the host detaches it and opens a new one by itself (bounded).
    case surfaceLost
    /// The device was lost; the host detaches the surface; the next one opens a new device.
    case deviceLost
    /// A detach was requested; the surface is dropped once its GPU work is proven finished.
    case detaching
    /// The surface was dropped; destroying it will now retire it.
    case dropped
    /// As ``dropped``, and some of its GPU work ended with an error.
    case droppedWithError
    /// The surface and its layer are kept for the rest of the process (see ``Halt/retained``).
    case retained

    /// The state for a C value; unknown values read as ``none``.
    public init(cValue: UInt32) {
        switch cValue {
        case W3D_SURFACE_STATE_OPENING.rawValue: self = .opening
        case W3D_SURFACE_STATE_RUNNING.rawValue: self = .running
        case W3D_SURFACE_STATE_RESIZE_PENDING.rawValue: self = .resizePending
        case W3D_SURFACE_STATE_SURFACE_LOST.rawValue: self = .surfaceLost
        case W3D_SURFACE_STATE_DEVICE_LOST.rawValue: self = .deviceLost
        case W3D_SURFACE_STATE_DETACHING.rawValue: self = .detaching
        case W3D_SURFACE_STATE_DROPPED.rawValue: self = .dropped
        case W3D_SURFACE_STATE_DROPPED_WITH_ERROR.rawValue: self = .droppedWithError
        case W3D_SURFACE_STATE_RETAINED.rawValue: self = .retained
        default: self = .none
        }
    }
}

/// How badly the host has stopped. Only ``none`` renders. The level only gets worse, except
/// for a quarantine that ends by itself.
public enum Halt: String, Sendable, Codable, CaseIterable, Comparable {
    /// Rendering normally.
    case none
    /// GPU work is unusually late; rendering resumes by itself when it finishes.
    case quarantined
    /// Completion of some GPU work could not be proven; its surface and layer are kept.
    case retained
    /// An unrecoverable error. No further rendering in this process.
    case failed
    /// The render thread panicked. Everything it owned is leaked on purpose.
    case poisoned

    /// The level for a C value; unknown values read as ``failed``.
    public init(cValue: UInt32) {
        switch cValue {
        case W3D_HALT_NONE.rawValue: self = .none
        case W3D_HALT_QUARANTINED.rawValue: self = .quarantined
        case W3D_HALT_RETAINED.rawValue: self = .retained
        case W3D_HALT_POISONED.rawValue: self = .poisoned
        default: self = .failed
        }
    }

    private var rank: Int {
        switch self {
        case .none: return 0
        case .quarantined: return 1
        case .retained: return 2
        case .failed: return 3
        case .poisoned: return 4
        }
    }

    public static func < (lhs: Halt, rhs: Halt) -> Bool { lhs.rank < rhs.rank }
}

/// Why a tick did not open a surface.
public enum Refusal: String, Sendable, Codable, CaseIterable {
    /// A surface was opened, or nothing needed opening.
    case none
    /// Submission is already open.
    case alreadyOpen
    /// The host has halted (see ``Halt``), or is not configured.
    case halted
    /// A surface is being detached; a new one opens once it is retired.
    case detaching
    /// The GPU work of the last closed period has not finished yet.
    case notClosedOut
    /// After a resignation, the application has not stayed active for the settle interval yet.
    case unsettled
    /// The view is not in a window, is hidden, has no size, or another view holds the surface.
    case noView
    /// A lost surface is recreated after a backoff.
    case surfaceRetry

    /// The refusal for a C value; unknown values read as ``halted``.
    public init(cValue: UInt32) {
        switch cValue {
        case W3D_REFUSAL_NONE.rawValue: self = .none
        case W3D_REFUSAL_ALREADY_OPEN.rawValue: self = .alreadyOpen
        case W3D_REFUSAL_DETACHING.rawValue: self = .detaching
        case W3D_REFUSAL_NOT_CLOSED_OUT.rawValue: self = .notClosedOut
        case W3D_REFUSAL_UNSETTLED.rawValue: self = .unsettled
        case W3D_REFUSAL_NO_VIEW.rawValue: self = .noView
        case W3D_REFUSAL_SURFACE_RETRY.rawValue: self = .surfaceRetry
        default: self = .halted
        }
    }
}

/// The outcome of destroying a detached surface.
public enum RetireResult: String, Sendable, Codable, CaseIterable {
    /// The surface is still in use; try again on a later tick.
    case refused
    /// The layer was released.
    case retired
    /// The layer was released; GPU work of this surface had ended with an error.
    case retiredWithError

    init(cValue: UInt32) {
        switch cValue {
        case W3D_DESTROY_RETIRED.rawValue: self = .retired
        case W3D_DESTROY_RETIRED_WITH_ERROR.rawValue: self = .retiredWithError
        default: self = .refused
        }
    }
}

/// One attachment of an engine to a layer, as reported by a tick. Never reused.
public struct SurfaceHandle: Hashable, Sendable, Codable, CustomStringConvertible {
    /// The C handle (`W3DSurface`). Never 0.
    public let rawValue: UInt64

    /// Wraps a C handle; nil for 0.
    public init?(rawValue: UInt64) {
        guard rawValue != 0 else { return nil }
        self.rawValue = rawValue
    }

    public var description: String { "surface#\(rawValue)" }

    /// Encodes as the bare number.
    public init(from decoder: Decoder) throws {
        let value = try decoder.singleValueContainer().decode(UInt64.self)
        guard value != 0 else {
            throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath,
                                                    debugDescription: "0 is not a surface"))
        }
        rawValue = value
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }
}

/// The view that hosts a layer, as seen at one tick. Sizes are pixels, not points.
public struct ViewState: Equatable, Sendable, Codable {
    /// Width in pixels (points times ``scale``).
    public var widthPixels: UInt32
    /// Height in pixels.
    public var heightPixels: UInt32
    /// Pixels per point.
    public var scale: Float
    /// The view is in a window.
    public var inWindow: Bool
    /// The view, or an ancestor, is hidden.
    public var hidden: Bool

    public init(widthPixels: UInt32, heightPixels: UInt32, scale: Float, inWindow: Bool,
                hidden: Bool) {
        self.widthPixels = widthPixels
        self.heightPixels = heightPixels
        self.scale = scale
        self.inWindow = inWindow
        self.hidden = hidden
    }

    /// A view that has nothing to show: not in a window, no size.
    public static let detached = ViewState(widthPixels: 0, heightPixels: 0, scale: 1,
                                           inWindow: false, hidden: true)

    var cValue: W3DViewState {
        var state = W3DViewState()
        state.width_px = widthPixels
        state.height_px = heightPixels
        state.scale = scale
        state.in_window = inWindow
        state.hidden = hidden
        return state
    }
}

/// What one tick did. See ``Engine/tick(layer:view:)``.
public struct TickResult: Equatable, Sendable, Codable {
    /// The surface this tick opened, if any.
    public var opened: SurfaceHandle?
    /// The current surface, if any.
    public var surface: SurfaceHandle?
    /// Its state.
    public var state: SurfaceState
    /// The host's halt level.
    public var halt: Halt
    /// Why no surface was opened by this tick.
    public var refusal: Refusal
    /// Keep the display link running. False when nothing needs a tick (on-demand mode with an
    /// idle scene and nothing pending). Resume ticking after any scene change, a frame request,
    /// a layout change or a lifecycle event.
    public var wantsTick: Bool

    init(_ tick: W3DTick) {
        opened = SurfaceHandle(rawValue: tick.opened)
        surface = SurfaceHandle(rawValue: tick.surface)
        state = SurfaceState(cValue: tick.state)
        halt = Halt(cValue: tick.halt)
        refusal = Refusal(cValue: tick.refusal)
        wantsTick = tick.wants_tick
    }
}
