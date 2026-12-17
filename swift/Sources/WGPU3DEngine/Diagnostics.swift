import Foundation
import WGPU3DEngineFFI

/// The host's status (`W3DHostStatus`).
///
/// Startup times count from the first successful host configuration. They have millisecond
/// resolution, are capped at 65.535 seconds, and persist for the process lifetime.
public struct HostStatus: Equatable, Sendable, Codable {
    /// The current surface, if any.
    public var surface: SurfaceHandle?
    /// Frames presented by the current surface.
    public var presented: UInt64
    /// Host clock time of the last present (see ``EngineHost/now``), or 0.
    public var lastPresentNanoseconds: UInt64
    /// The current surface's state.
    public var state: SurfaceState
    /// The host's halt level.
    public var halt: Halt
    /// GPU submission is currently admitted.
    public var live: Bool
    /// The layer gave no drawable several times in a row (for example while the view is
    /// covered); the host retries once a second while submission is admitted.
    public var drawableUnavailable: Bool
    /// Seconds to the tick that opened the first submission epoch, or nil until recorded.
    public var startupOpened: TimeInterval?
    /// Seconds to the first successful rendering device open, or nil until recorded.
    public var startupDevice: TimeInterval?
    /// Seconds to the first host-reported frame present call, or nil until recorded.
    public var startupPresented: TimeInterval?

    init(_ status: W3DHostStatus) {
        surface = SurfaceHandle(rawValue: status.surface)
        presented = status.presented
        lastPresentNanoseconds = status.last_present_ns
        state = SurfaceState(cValue: status.state)
        halt = Halt(cValue: status.halt)
        live = status.live
        drawableUnavailable = status.drawable_unavailable

        func seconds(_ milliseconds: UInt16) -> TimeInterval? {
            milliseconds == 0 ? nil : TimeInterval(milliseconds) / 1_000
        }
        startupOpened = seconds(status.startup_opened_ms)
        startupDevice = seconds(status.startup_device_ms)
        startupPresented = seconds(status.startup_presented_ms)
    }

    /// The status reported when the library could not be asked (it never happens on the main
    /// thread; kept so that the property need not throw).
    static let unavailable = HostStatus(W3DHostStatus(
        surface: 0, presented: 0, last_present_ns: 0, state: 0,
        halt: W3D_HALT_FAILED.rawValue, live: false, drawable_unavailable: false,
        startup_opened_ms: 0, startup_device_ms: 0, startup_presented_ms: 0))
}

/// Counters that let an application, or a test on a real device, check the lifecycle
/// guarantees (`W3DDiagnostics`). Plain facts; nothing here is graded. Times are host clock
/// nanoseconds (see ``EngineHost/now``); 0 means "not recorded".
///
/// ``commitsAfterClose``, ``commitsOutsideSections``, ``unseen`` and ``forwarded`` must stay 0.
public struct Diagnostics: Equatable, Sendable, Codable {
    // Totals for the process.
    public var devices: UInt64
    public var buffersCreated: UInt64
    public var buffersCommitted: UInt64
    public var buffersScheduled: UInt64
    public var buffersCompleted: UInt64
    public var buffersErrored: UInt64
    /// Command buffers first seen committed after the render thread acknowledged a close (its
    /// closing snapshot). Must stay 0. A frame section admitted before the close may still
    /// commit after ``lastClosedAtNanoseconds``: see ``lastCommitNanoseconds``.
    /// ``lastScheduledAfterBackground`` is the fact Apple's background rule is about.
    public var commitsAfterClose: UInt64
    /// Command buffers committed outside an admitted section. Must stay 0.
    public var commitsOutsideSections: UInt64
    public var createdAfterClose: UInt64
    /// Frames encoded but not admitted, and therefore dropped uncommitted.
    public var framesDropped: UInt64
    /// Command buffers created on a thread the observer does not watch. Must stay 0.
    public var unseen: UInt64
    /// Messages the observed queue forwarded without recording. Must stay 0.
    public var forwarded: UInt64
    public var handlersAfterLetGo: UInt64
    public var handlerFailures: UInt64
    public var admissionsRefused: UInt64
    public var deviceLosses: UInt64
    public var surfacesDropped: UInt64
    public var surfacesDroppedWithError: UInt64
    public var surfacesRetained: UInt64
    public var epochsClosedOut: UInt64
    public var acknowledgedEpoch: UInt64
    public var closedOutEpoch: UInt64
    // The most recently closed epoch (all 0 if none was closed yet).
    public var lastEpoch: UInt64
    public var lastClosedAtNanoseconds: UInt64
    public var lastBackgroundAtNanoseconds: UInt64
    public var lastAcknowledgedAtNanoseconds: UInt64
    public var lastClosedOutAtNanoseconds: UInt64
    public var lastInFlightAtClose: UInt64
    public var lastCommitted: UInt64
    public var lastCommittedAfterClose: UInt64
    public var lastScheduled: UInt64
    public var lastFinished: UInt64
    public var lastErrored: UInt64
    public var lastCommitNanoseconds: UInt64
    public var lastScheduledNanoseconds: UInt64
    public var lastFinishedNanoseconds: UInt64
    public var lastAllFinishedAtNanoseconds: UInt64
    /// The halt level as of this snapshot.
    public var halt: Halt
    /// Why the last epoch was closed; nil if none was closed yet.
    public var lastCloseReason: EpochCloseReason?
    /// The raw `last_close_reason`: 0 none yet, 1 resign, 2 background, 3 detach.
    public var lastCloseReasonRaw: UInt32
    /// Records currently held by the observer.
    public var recordsListed: UInt32
    /// 0, or a code for the evidence that is missing.
    public var missingReason: UInt32
    public var framesInFlight: UInt32
    /// A buffer of the last closed epoch was scheduled after the background was entered.
    public var lastScheduledAfterBackground: Bool
    /// A buffer of the last closed epoch finished after the background was entered.
    public var lastFinishedAfterBackground: Bool

    init(_ d: W3DDiagnostics) {
        devices = d.devices
        buffersCreated = d.buffers_created
        buffersCommitted = d.buffers_committed
        buffersScheduled = d.buffers_scheduled
        buffersCompleted = d.buffers_completed
        buffersErrored = d.buffers_errored
        commitsAfterClose = d.commits_after_close
        commitsOutsideSections = d.commits_outside_sections
        createdAfterClose = d.created_after_close
        framesDropped = d.frames_dropped
        unseen = d.unseen
        forwarded = d.forwarded
        handlersAfterLetGo = d.handlers_after_let_go
        handlerFailures = d.handler_failures
        admissionsRefused = d.admissions_refused
        deviceLosses = d.device_losses
        surfacesDropped = d.surfaces_dropped
        surfacesDroppedWithError = d.surfaces_dropped_with_error
        surfacesRetained = d.surfaces_retained
        epochsClosedOut = d.epochs_closed_out
        acknowledgedEpoch = d.acknowledged_epoch
        closedOutEpoch = d.closed_out_epoch
        lastEpoch = d.last_epoch
        lastClosedAtNanoseconds = d.last_closed_at_ns
        lastBackgroundAtNanoseconds = d.last_background_at_ns
        lastAcknowledgedAtNanoseconds = d.last_acknowledged_at_ns
        lastClosedOutAtNanoseconds = d.last_closed_out_at_ns
        lastInFlightAtClose = d.last_in_flight_at_close
        lastCommitted = d.last_committed
        lastCommittedAfterClose = d.last_committed_after_close
        lastScheduled = d.last_scheduled
        lastFinished = d.last_finished
        lastErrored = d.last_errored
        lastCommitNanoseconds = d.last_commit_ns
        lastScheduledNanoseconds = d.last_scheduled_ns
        lastFinishedNanoseconds = d.last_finished_ns
        lastAllFinishedAtNanoseconds = d.last_all_finished_at_ns
        halt = Halt(cValue: d.halt)
        lastCloseReason = EpochCloseReason(diagnosticsValue: d.last_close_reason)
        lastCloseReasonRaw = d.last_close_reason
        recordsListed = d.records_listed
        missingReason = d.missing_reason
        framesInFlight = d.frames_in_flight
        lastScheduledAfterBackground = d.last_scheduled_after_background
        lastFinishedAfterBackground = d.last_finished_after_background
    }

    /// A zeroed snapshot (every counter 0, no halt), as before anything was published.
    public static let zero = Diagnostics(W3DDiagnostics())

    /// The snapshot as one line of JSON with sorted keys.
    public var jsonString: String { encodeJSONLine(self) }
}

extension HostStatus {
    /// The status as one line of JSON with sorted keys.
    public var jsonString: String { encodeJSONLine(self) }
}

/// Per-engine counters of the most recent frame and of the engine's lifetime
/// (`W3DEngineStats`).
public struct EngineStats: Equatable, Sendable, Codable {
    public var framesEncoded: UInt64
    public var framesDropped: UInt64
    public var commandsApplied: UInt64
    public var errorsQueued: UInt64
    public var uploadBytesTotal: UInt64
    /// Draw calls of the most recent frame.
    public var drawCalls: UInt32
    /// Instances drawn in the most recent frame.
    public var instances: UInt32
    /// Triangles drawn in the most recent frame.
    public var triangles: UInt32
    public var nodesDrawn: UInt32
    /// The MSAA sample count in use.
    public var sampleCount: UInt32

    init(_ s: W3DEngineStats) {
        framesEncoded = s.frames_encoded
        framesDropped = s.frames_dropped
        commandsApplied = s.commands_applied
        errorsQueued = s.errors_queued
        uploadBytesTotal = s.upload_bytes_total
        drawCalls = s.draw_calls
        instances = s.instances
        triangles = s.triangles
        nodesDrawn = s.nodes_drawn
        sampleCount = s.sample_count
    }

    /// All counters 0.
    public static let zero = EngineStats(W3DEngineStats())

    /// The counters as one line of JSON with sorted keys.
    public var jsonString: String { encodeJSONLine(self) }
}

/// Encodes a value as a single line of JSON with sorted keys; "{}" if encoding fails.
func encodeJSONLine<T: Encodable>(_ value: T) -> String {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    guard let data = try? encoder.encode(value) else { return "{}" }
    return String(decoding: data, as: UTF8.self)
}
