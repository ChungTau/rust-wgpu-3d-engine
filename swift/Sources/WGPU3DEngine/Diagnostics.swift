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

/// A renderer profile's latest request, admission evidence and budget status.
public struct RenderDiagnostics: Equatable, Sendable {
    public enum Refusal: UInt32, Sendable {
        case settings = 1, shadows, gpuRetirement, deferredLimit, uploadAllowance, revisionExhausted
    }

    public struct BudgetViolation: Equatable, Sendable {
        public enum Limit: UInt32, Sendable {
            case sceneCPU = 1, ordinaryUpload, rendererGPU, materialPipelines, unsupported
        }
        public let rawLimit: UInt32
        public var limit: Limit? { Limit(rawValue: rawLimit) }
        public let cap: UInt64?
        public let required: UInt64?
    }

    public struct Frame: Equatable, Sendable {
        public enum Stage: UInt32, Sendable {
            case encoded = 1, admitted, submitted
        }

        public struct Features: Equatable, Sendable {
            public let requested: RenderFeatures
            public let effective: RenderFeatures
            public let depthPrepass: RenderFeatureStatus
            public let occlusionCulling: RenderFeatureStatus
            public let tiledLighting: RenderFeatureStatus
            public let orderIndependentTransparency: RenderFeatureStatus
            public let ambientOcclusion: RenderFeatureStatus
            public let bloom: RenderFeatureStatus
            public let toneMapping: RenderFeatureStatus
        }

        public struct Lighting: Equatable, Sendable {
            public enum Fallback: UInt32, Sendable {
                case sharedInterface = 1, projection, gridLimit, computeSupport, computeCreation
                case maskCreation, noLocalLights, worldGrid
            }
            public let requested: ForwardLighting?
            public let effective: ForwardLighting?
            public let rawFallback: UInt32
            public var fallback: Fallback? { Fallback(rawValue: rawFallback) }
            public let inputLights: UInt32
            public let selectedLights: UInt32
            public let excludedByCap: UInt32
            public let frustumCulled: UInt32
            public let viewCells: UInt32
            public let viewMemberships: UInt32
            public let viewDispatches: UInt32
            public let viewBoundsRebuilt: Bool
            public let viewMaskBytes: UInt64
            public let viewUploadBytes: UInt64

            init(_ value: W3DProfileLightingReport) {
                requested = ForwardLighting(rawValue: value.requested)
                effective = ForwardLighting(rawValue: value.effective)
                rawFallback = value.fallback
                inputLights = value.input_lights
                selectedLights = value.selected_lights
                excludedByCap = value.excluded_by_cap
                frustumCulled = value.frustum_culled
                viewCells = value.view_cells
                viewMemberships = value.view_memberships
                viewDispatches = value.view_dispatches
                viewBoundsRebuilt = value.view_bounds_rebuilt != 0
                viewMaskBytes = value.view_mask_bytes
                viewUploadBytes = value.view_upload_bytes
            }
        }

        public struct Shadow: Equatable, Sendable {
            public enum State: UInt32, Sendable {
                case disabled = 0, recorded, noDrawEvidence
            }
            public let rawState: UInt32
            public var state: State? { State(rawValue: rawState) }
            public let requestedMapSize: UInt32
            public let recordedMapSize: UInt32?
            public let casters: UInt32
            public let drawCalls: UInt32

            init(_ value: W3DProfileShadowReport) {
                rawState = value.state
                requestedMapSize = value.requested_size
                recordedMapSize = value.recorded_size == 0 ? nil : value.recorded_size
                casters = value.casters
                drawCalls = value.draw_calls
            }
        }

        public let rawStage: UInt32
        public var stage: Stage? { Stage(rawValue: rawStage) }
        public let width: UInt32
        public let height: UInt32
        public let sampleCount: UInt32
        public let configuredSampleCount: UInt32
        public let configuredDepthFormat: ProfileDepthFormat?
        public let configuredFeatures: RenderFeatures
        public let configuredFrustumCulling: Bool
        public let configuredToneMapping: ToneMapping?
        public let sceneRevision: UInt64
        public let deviceGeneration: UInt64
        public let features: Features?
        public let lighting: Lighting?
        public let directionalShadow: Shadow
        public let localShadow: Shadow
        public let streamingAttached: Bool
        /// Observed display time, when available from the host.
        public let actualPresentationNanoseconds: UInt64?

        init(_ value: W3DRenderDiagnostics) {
            let flags = value.flags
            rawStage = value.frame_stage
            width = value.width
            height = value.height
            sampleCount = value.sample_count
            configuredSampleCount = value.configured_sample_count
            configuredDepthFormat = ProfileDepthFormat(rawValue: value.configured_depth_format)
            configuredFeatures = RenderFeatures(rawValue:
                value.configured_render_flags & ~W3D_PROFILE_FRUSTUM_CULLING)
            configuredFrustumCulling = value.configured_render_flags & W3D_PROFILE_FRUSTUM_CULLING != 0
            configuredToneMapping = ToneMapping(rawValue: value.configured_tone_mapping)
            sceneRevision = value.scene_revision
            deviceGeneration = value.device_generation
            let status = value.feature_status
            features = flags & W3D_PROFILE_REPORT_FEATURES == 0 ? nil : Features(
                requested: RenderFeatures(rawValue: value.resolved_features),
                effective: RenderFeatures(rawValue: value.effective_features),
                depthPrepass: RenderFeatureStatus(code: status.0),
                occlusionCulling: RenderFeatureStatus(code: status.1),
                tiledLighting: RenderFeatureStatus(code: status.2),
                orderIndependentTransparency: RenderFeatureStatus(code: status.3),
                ambientOcclusion: RenderFeatureStatus(code: value.ambient_occlusion),
                bloom: RenderFeatureStatus(code: value.bloom),
                toneMapping: RenderFeatureStatus(code: value.tone_mapping))
            lighting = flags & W3D_PROFILE_REPORT_LIGHTING == 0 ? nil : Lighting(value.lighting)
            directionalShadow = Shadow(value.shadows.0)
            localShadow = Shadow(value.shadows.1)
            streamingAttached = flags & W3D_PROFILE_REPORT_STREAM_ATTACHED != 0
            actualPresentationNanoseconds = flags & W3D_PROFILE_REPORT_PRESENTATION == 0
                ? nil : value.actual_presentation_ns
        }
    }

    public let requestedRevision: UInt64
    public let appliedRevision: UInt64?
    public let requested: RendererProfile?
    public let isPending: Bool
    public let rawRefusal: UInt32
    public var refusal: Refusal? { Refusal(rawValue: rawRefusal) }
    public let frame: Frame?
    public let budgetViolation: BudgetViolation?

    init?(_ value: W3DRenderDiagnostics) {
        let flags = value.flags
        guard flags & W3D_PROFILE_REPORT_AVAILABLE != 0 else { return nil }
        requestedRevision = value.requested_revision
        appliedRevision = value.applied_revision == 0 ? nil : value.applied_revision
        requested = RendererProfile(value.requested)
        isPending = flags & W3D_PROFILE_REPORT_PENDING != 0
        rawRefusal = value.refusal
        frame = flags & W3D_PROFILE_REPORT_FRAME != 0 && appliedRevision == requestedRevision
            ? Frame(value) : nil
        budgetViolation = flags & W3D_PROFILE_REPORT_BUDGET_VIOLATION == 0 ? nil : BudgetViolation(
            rawLimit: value.budget_limit,
            cap: flags & W3D_PROFILE_REPORT_BUDGET_CAP == 0 ? nil : value.budget_cap,
            required: flags & W3D_PROFILE_REPORT_BUDGET_REQUIRED == 0 ? nil : value.budget_required)
    }
}
