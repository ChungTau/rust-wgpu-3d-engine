import Foundation
import QuartzCore
import WGPU3DEngineFFI

/// Pacing requested by the owning view. This does not change render resolution or quality.
public enum CadenceProfile: UInt32, CaseIterable, Sendable {
    case quality60 = 0, balanced60, saver30, onDemand

    public var targetFramesPerSecond: UInt32? {
        switch self {
        case .quality60, .balanced60: return 60
        case .saver30: return 30
        case .onDemand: return nil
        }
    }
}

public struct CadencePolicy: Equatable, Sendable {
    public enum Adaptation: UInt32, Sendable {
        case fixed = 0, adaptive
    }

    public var profile: CadenceProfile
    public var adaptation: Adaptation

    public init(_ profile: CadenceProfile, adaptation: Adaptation = .fixed) {
        self.profile = profile
        self.adaptation = adaptation
    }
}

/// Power and thermal observations accompanying an owner tick.
public struct CadencePower: Equatable, Sendable {
    public enum Thermal: UInt32, Sendable {
        case unknown = 0, nominal, fair, serious, critical
    }

    public var lowPower: Bool
    public var thermal: Thermal

    public init(lowPower: Bool = false, thermal: Thermal = .unknown) {
        self.lowPower = lowPower
        self.thermal = thermal
    }

    public static var current: Self {
        let process = ProcessInfo.processInfo
        let thermal: Thermal
        switch process.thermalState {
        case .nominal: thermal = .nominal
        case .fair: thermal = .fair
        case .serious: thermal = .serious
        case .critical: thermal = .critical
        @unknown default: thermal = .unknown
        }
        return Self(lowPower: process.isLowPowerModeEnabled, thermal: thermal)
    }
}

/// Display-link times relative to a paired application clock sample.
public struct DisplayLinkTiming: Equatable, Sendable {
    public let hostSampleNanoseconds: UInt64
    public let timestampOffsetNanoseconds: Int64
    public let targetOffsetNanoseconds: Int64
    public let periodNanoseconds: UInt64

    /// The host validates age and deadline against its own clock. Invalid numeric samples
    /// produce a timing record with no deadline so the host can account for them.
    public init(hostSample: UInt64, applicationSample: TimeInterval, timestamp: TimeInterval,
                targetTimestamp: TimeInterval, period: TimeInterval) {
        hostSampleNanoseconds = hostSample
        let timestampOffset = Int64(exactly: ((timestamp - applicationSample) * 1e9).rounded())
        let targetOffset = Int64(exactly: ((targetTimestamp - applicationSample) * 1e9).rounded())
        timestampOffsetNanoseconds = timestampOffset ?? 0
        targetOffsetNanoseconds = targetOffset ?? 0
        if timestampOffset != nil, targetOffset != nil {
            periodNanoseconds = UInt64(exactly: (period * 1e9).rounded()) ?? 0
        } else {
            periodNanoseconds = 0
        }
    }

    /// Samples both clocks now on the calling thread. Supply timestamps from QuartzCore.
    public static func sample(timestamp: TimeInterval, targetTimestamp: TimeInterval,
                              period: TimeInterval) -> Self {
        let applicationSample = CACurrentMediaTime()
        let hostSample = EngineHost.now
        return Self(hostSample: hostSample, applicationSample: applicationSample,
                    timestamp: timestamp, targetTimestamp: targetTimestamp, period: period)
    }
}

public struct CadenceTick: Equatable, Sendable {
    public var policy: CadencePolicy
    public var power: CadencePower
    public var timing: DisplayLinkTiming

    public init(policy: CadencePolicy, power: CadencePower, timing: DisplayLinkTiming) {
        self.policy = policy
        self.power = power
        self.timing = timing
    }

    var cValue: W3DCadenceTick {
        var value = W3DCadenceTick()
        value.size = UInt32(MemoryLayout<W3DCadenceTick>.size)
        value.version = W3D_MOBILE_STRUCT_VERSION
        value.profile = policy.profile.rawValue
        value.adaptation = policy.adaptation.rawValue
        value.low_power = power.lowPower ? 1 : 0
        value.thermal = power.thermal.rawValue
        value.host_sample_ns = timing.hostSampleNanoseconds
        value.timestamp_offset_ns = timing.timestampOffsetNanoseconds
        value.target_offset_ns = timing.targetOffsetNanoseconds
        value.period_ns = timing.periodNanoseconds
        return value
    }
}

/// Process-scope pacing observations. Sampled counters can advance independently.
public struct CadenceStatus: Equatable, Sendable {
    public enum Reason: UInt32, Sendable {
        case requested = 0, lowPower, thermal, cooling
    }

    public struct Effective: Equatable, Sendable {
        public let requested: CadenceProfile?
        public let profile: CadenceProfile?
        public let adaptation: CadencePolicy.Adaptation?
        public let reason: Reason?
        public let power: CadencePower
        public let targetFramesPerSecond: UInt32?
    }

    public let surface: SurfaceHandle?
    public let effective: Effective?
    public let timedTicks: UInt64
    public let mandatoryRequests: UInt64
    public let cadenceRequests: UInt64
    public let late: UInt64
    public let coalesced: UInt64
    public let superseded: UInt64
    public let rateLimited: UInt64
    public let invalidTiming: UInt64
    public let leadBlocked: UInt64
    public let admitted: UInt64
    public let submitted: UInt64
    public let observedFrameCommits: UInt64
    public let completed: UInt64
    public let presentCalls: UInt64
    /// Actual onscreen presentations, only where the host can observe them.
    public let actualPresentation: UInt64?

    init?(_ value: W3DCadenceStatus) {
        let flags = value.flags
        guard flags & W3D_CADENCE_REPORT_AVAILABLE != 0 else { return nil }
        surface = value.surface == 0 ? nil : SurfaceHandle(rawValue: value.surface)
        effective = flags & W3D_CADENCE_REPORT_EFFECTIVE == 0 ? nil : Effective(
            requested: CadenceProfile(rawValue: value.requested_profile),
            profile: CadenceProfile(rawValue: value.effective_profile),
            adaptation: CadencePolicy.Adaptation(rawValue: value.adaptation),
            reason: Reason(rawValue: value.reason),
            power: CadencePower(lowPower: value.low_power != 0,
                                thermal: CadencePower.Thermal(rawValue: value.thermal) ?? .unknown),
            targetFramesPerSecond: value.target_fps == 0 ? nil : value.target_fps)
        timedTicks = value.timed_ticks
        mandatoryRequests = value.mandatory_requests
        cadenceRequests = value.cadence_requests
        late = value.late
        coalesced = value.coalesced
        superseded = value.superseded
        rateLimited = value.rate_limited
        invalidTiming = value.invalid_timing
        leadBlocked = value.lead_blocked
        admitted = value.admitted
        submitted = value.submitted
        observedFrameCommits = value.observed_frame_commits
        completed = value.completed
        presentCalls = value.present_calls
        actualPresentation = flags & W3D_CADENCE_REPORT_PRESENTATION != 0
            ? value.actual_presentation : nil
    }
}

extension EngineHost {
    public static var cadenceStatus: CadenceStatus? {
        var value = W3DCadenceStatus()
        value.size = UInt32(MemoryLayout<W3DCadenceStatus>.size)
        value.version = W3D_MOBILE_STRUCT_VERSION
        guard w3d_host_cadence_status(&value) == W3D_STATUS_OK else { return nil }
        return CadenceStatus(value)
    }
}
