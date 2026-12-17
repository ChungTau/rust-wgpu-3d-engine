import Foundation
import WGPU3DEngineFFI

/// Optional passes of an engine's renderer (`W3DRenderFeature`). All are off by default; set them
/// in ``EngineConfiguration/renderFeatures`` or with ``Engine/setRenderFeatures(_:)``. A feature
/// the device or the build cannot run is ignored, not refused: its counter in ``RenderStats``
/// stays 0, and ``Engine/effectiveRenderFeatures`` says why it did not run.
public struct RenderFeatures: OptionSet, Hashable, Sendable {
    public let rawValue: UInt32

    public init(rawValue: UInt32) {
        self.rawValue = rawValue
    }

    /// Draws the depth of opaque nodes with a built-in shader in a pass of its own before the
    /// main pass, so the main pass shades each pixel's front surface only. Pays when shading is
    /// expensive and opaque surfaces overlap. Needs the depth buffer.
    public static let depthPrepass = RenderFeatures(
        rawValue: W3D_RENDER_FEATURE_DEPTH_PREPASS.rawValue)
    /// Tests every instance of the prepass's nodes with static meshes against the view and a
    /// hierarchical depth buffer on the GPU, and draws only the visible ones (two phases, so no
    /// pixel changes). Turns the depth prepass on. Pays when much of the scene is hidden behind
    /// other opaque geometry.
    public static let occlusionCulling = RenderFeatures(
        rawValue: W3D_RENDER_FEATURE_OCCLUSION_CULLING.rawValue)
    /// Tiled light culling: the built-in lit shaders loop over the local lights that reach each
    /// 16 × 16 pixel tile, up to 256 lights. Turns the depth prepass on.
    public static let tiledLighting = RenderFeatures(
        rawValue: W3D_RENDER_FEATURE_TILED_LIGHTING.rawValue)
    /// Experimental. Order-independent transparency: built-in materials with
    /// ``BlendMode/alpha`` or ``BlendMode/premultiplied`` are combined in tile memory by weighted
    /// blended order-independent transparency instead of being sorted. Needs an Apple GPU; the
    /// iOS simulator ignores it.
    public static let orderIndependentTransparency = RenderFeatures(
        rawValue: W3D_RENDER_FEATURE_ORDER_INDEPENDENT_TRANSPARENCY.rawValue)
}

/// Screen-space ambient occlusion: darkens ambient light where surfaces are close to each other.
/// Set with ``Engine/setAmbientOcclusion(_:)``. It runs the depth prepass and needs the depth
/// buffer; the built-in lit shader applies it.
public struct AmbientOcclusion: Equatable, Sendable {
    /// World-space distance within which surfaces occlude each other. Positive.
    public var radius: Float
    /// Strength, up to 4; 1 is the reference strength. An intensity of 0 turns ambient
    /// occlusion off, as `nil` does in ``Engine/setAmbientOcclusion(_:)``.
    public var intensity: Float
    /// How far, in world units, a surface must rise above the tangent plane before it occludes.
    /// Not negative.
    public var bias: Float

    public init(radius: Float = 0.5, intensity: Float = 1, bias: Float = 0.02) {
        self.radius = radius
        self.intensity = intensity
        self.bias = bias
    }
}

/// One coarser level of detail of a node: `mesh` is drawn instead of the node's own from
/// `distance` (world units from the camera) on. See
/// ``Engine/setLevelsOfDetail(_:cullDistance:hysteresis:of:)``.
public struct LevelOfDetail: Equatable, Sendable {
    /// The renderer's default hysteresis fraction: a node returns to a finer level only once it
    /// is 5% closer than the boundary.
    public static let defaultHysteresis: Float = 0.05

    /// Any mesh of the same engine, in any vertex layout.
    public var mesh: Mesh
    /// Camera distance from which the level is used. Positive.
    public var distance: Float

    public init(mesh: Mesh, distance: Float) {
        self.mesh = mesh
        self.distance = distance
    }

    var cValue: W3DLodLevel {
        W3DLodLevel(mesh: mesh.rawValue, distance: distance, reserved: 0)
    }
}

/// Counters of the most recent frame and CPU and GPU timings over the last 128 presented frames
/// (``Engine/renderStats``). The timings are 0 until sampled or when the engine does not own the
/// current surface.
public struct RenderStats: Equatable, Sendable, Codable {
    /// Draw calls of the depth prepass.
    public var prepassDrawCalls: UInt32
    /// Ambient occlusion passes: 2 with ambient occlusion, otherwise 0.
    public var ambientOcclusionPasses: UInt32
    /// Visible nodes drawn with one of their coarser levels of detail.
    public var nodesLODReduced: UInt32
    /// Visible nodes hidden because they are beyond their cull distance.
    public var nodesLODCulled: UInt32
    /// Draws whose instances occlusion culling tested on the GPU.
    public var occlusionCulledDraws: UInt32
    /// Instances of those draws, all tested.
    public var occlusionTestedInstances: UInt32
    /// Local lights shaded with (see ``Engine/makeLight(_:)``).
    public var localLights: UInt32
    /// Columns of the light grid the frame culled its local lights with (64 × 64), or 0 when
    /// it shaded every local light at every fragment.
    public var lightTiles: UInt32
    /// Draw calls that added to the order-independent transparency sums (also in
    /// ``EngineStats/drawCalls``).
    public var transparencyDrawCalls: UInt32
    /// Median render-thread CPU time, in microseconds, excluding time spent waiting for a drawable.
    public var frameCPUMicrosecondsP50: UInt32
    /// 95th-percentile render-thread CPU time, in microseconds.
    public var frameCPUMicrosecondsP95: UInt32
    /// Median GPU time for the frame's command buffers, in microseconds.
    public var frameGPUMicrosecondsP50: UInt32
    /// 95th-percentile GPU time for the frame's command buffers, in microseconds.
    public var frameGPUMicrosecondsP95: UInt32
    /// Largest upload of one frame, in KiB.
    public var uploadPeakKiB: UInt32
    /// Pending upload data retained from dropped frames, in KiB.
    public var deferredKiB: UInt32
    /// Peak pending upload data retained from dropped frames, in KiB.
    public var deferredPeakKiB: UInt32

    init(_ s: W3DRenderStats) {
        prepassDrawCalls = s.prepass_draw_calls
        ambientOcclusionPasses = s.ambient_occlusion_passes
        nodesLODReduced = s.nodes_lod_reduced
        nodesLODCulled = s.nodes_lod_culled
        occlusionCulledDraws = s.occlusion_culled_draws
        occlusionTestedInstances = s.occlusion_tested_instances
        localLights = s.local_lights
        lightTiles = s.light_tiles
        transparencyDrawCalls = s.transparency_draw_calls
        frameCPUMicrosecondsP50 = s.frame_cpu_p50_us
        frameCPUMicrosecondsP95 = s.frame_cpu_p95_us
        frameGPUMicrosecondsP50 = s.frame_gpu_p50_us
        frameGPUMicrosecondsP95 = s.frame_gpu_p95_us
        uploadPeakKiB = s.upload_peak_kib
        deferredKiB = s.deferred_kib
        deferredPeakKiB = s.deferred_peak_kib
    }

    private enum CodingKeys: String, CodingKey {
        case prepassDrawCalls, ambientOcclusionPasses, nodesLODReduced, nodesLODCulled
        case occlusionCulledDraws, occlusionTestedInstances, localLights, lightTiles
        case transparencyDrawCalls
        case frameCPUMicrosecondsP50, frameCPUMicrosecondsP95
        case frameGPUMicrosecondsP50, frameGPUMicrosecondsP95
        case uploadPeakKiB, deferredKiB, deferredPeakKiB
    }

    public init(from decoder: Decoder) throws {
        let fields = try decoder.container(keyedBy: CodingKeys.self)
        prepassDrawCalls = try fields.decode(UInt32.self, forKey: .prepassDrawCalls)
        ambientOcclusionPasses = try fields.decode(UInt32.self, forKey: .ambientOcclusionPasses)
        nodesLODReduced = try fields.decode(UInt32.self, forKey: .nodesLODReduced)
        nodesLODCulled = try fields.decode(UInt32.self, forKey: .nodesLODCulled)
        occlusionCulledDraws = try fields.decode(UInt32.self, forKey: .occlusionCulledDraws)
        occlusionTestedInstances = try fields.decode(UInt32.self, forKey: .occlusionTestedInstances)
        localLights = try fields.decode(UInt32.self, forKey: .localLights)
        lightTiles = try fields.decode(UInt32.self, forKey: .lightTiles)
        transparencyDrawCalls = try fields.decode(UInt32.self, forKey: .transparencyDrawCalls)
        // Older diagnostics records can omit timings and upload telemetry.
        frameCPUMicrosecondsP50 = try fields.decodeIfPresent(UInt32.self, forKey: .frameCPUMicrosecondsP50) ?? 0
        frameCPUMicrosecondsP95 = try fields.decodeIfPresent(UInt32.self, forKey: .frameCPUMicrosecondsP95) ?? 0
        frameGPUMicrosecondsP50 = try fields.decodeIfPresent(UInt32.self, forKey: .frameGPUMicrosecondsP50) ?? 0
        frameGPUMicrosecondsP95 = try fields.decodeIfPresent(UInt32.self, forKey: .frameGPUMicrosecondsP95) ?? 0
        uploadPeakKiB = try fields.decodeIfPresent(UInt32.self, forKey: .uploadPeakKiB) ?? 0
        deferredKiB = try fields.decodeIfPresent(UInt32.self, forKey: .deferredKiB) ?? 0
        deferredPeakKiB = try fields.decodeIfPresent(UInt32.self, forKey: .deferredPeakKiB) ?? 0
    }

    /// All counters and timings 0.
    public static let zero = RenderStats(W3DRenderStats())

    /// The counters and timings as one line of JSON with sorted keys.
    public var jsonString: String { encodeJSONLine(self) }
}

/// Whether a render feature was in effect in a frame and, if it was requested but not in effect,
/// why (`W3DFeatureStatus`). The raw values are those of the C constants and are stable.
public enum RenderFeatureStatus: RawRepresentable, Sendable, Hashable {
    /// Not requested, not in effect.
    case off
    /// Requested and in effect.
    case on
    /// Not requested, but in effect because another feature in effect needs it (ambient
    /// occlusion, occlusion culling and tiled lighting run the depth prepass).
    case implied
    /// Requested; this build does not include it (order-independent transparency without
    /// ``LibraryCapabilities/orderIndependentTransparency``).
    case unsupportedBuild
    /// Requested; the device cannot run it (its limits, features or GPU), or its pipeline could
    /// not be made.
    case unsupportedDevice
    /// Requested; the engine has no depth buffer (``EngineConfiguration/depthBuffer`` off).
    case noDepthBuffer
    /// Requested; frame hooks with an intermediate format own the output, so the renderer does
    /// not tone map (nor bloom) for them.
    case overridden
    /// Requested; a feature it needs is not in effect (bloom without tone mapping).
    case missingPrerequisite
    /// Requested, not in effect, for a reason a later library added (its C value): the header
    /// says to treat a value this version does not know so.
    case unknown(UInt32)

    /// The C value (`W3DFeatureStatus`).
    public var rawValue: UInt32 {
        switch self {
        case .off: return W3D_FEATURE_STATUS_OFF.rawValue
        case .on: return W3D_FEATURE_STATUS_ON.rawValue
        case .implied: return W3D_FEATURE_STATUS_IMPLIED.rawValue
        case .unsupportedBuild: return W3D_FEATURE_STATUS_UNSUPPORTED_BUILD.rawValue
        case .unsupportedDevice: return W3D_FEATURE_STATUS_UNSUPPORTED_DEVICE.rawValue
        case .noDepthBuffer: return W3D_FEATURE_STATUS_NO_DEPTH_BUFFER.rawValue
        case .overridden: return W3D_FEATURE_STATUS_OVERRIDDEN.rawValue
        case .missingPrerequisite: return W3D_FEATURE_STATUS_MISSING_PREREQUISITE.rawValue
        case .unknown(let code): return code
        }
    }

    /// The status of a C value; one this version does not know is ``unknown(_:)``. Never `nil`.
    public init?(rawValue: UInt32) {
        self.init(code: rawValue)
    }

    /// Whether the feature was in effect: ``on`` or ``implied``. A status this version does not
    /// know (``unknown(_:)``) is requested and not in effect.
    public var isEffective: Bool { self == .on || self == .implied }

    /// Whether the feature was requested but is not in effect: every reason, ``unknown(_:)``
    /// included.
    public var isRefused: Bool { !isEffective && self != .off }

    /// The status of a C value; a value a later library adds reads as ``unknown(_:)``
    /// (requested, not in effect).
    init(code: UInt32) {
        switch code {
        case W3D_FEATURE_STATUS_OFF.rawValue: self = .off
        case W3D_FEATURE_STATUS_ON.rawValue: self = .on
        case W3D_FEATURE_STATUS_IMPLIED.rawValue: self = .implied
        case W3D_FEATURE_STATUS_UNSUPPORTED_BUILD.rawValue: self = .unsupportedBuild
        case W3D_FEATURE_STATUS_UNSUPPORTED_DEVICE.rawValue: self = .unsupportedDevice
        case W3D_FEATURE_STATUS_NO_DEPTH_BUFFER.rawValue: self = .noDepthBuffer
        case W3D_FEATURE_STATUS_OVERRIDDEN.rawValue: self = .overridden
        case W3D_FEATURE_STATUS_MISSING_PREREQUISITE.rawValue: self = .missingPrerequisite
        default: self = .unknown(code)
        }
    }
}

/// The render features an engine's most recent frame ran, against those requested
/// (``Engine/effectiveRenderFeatures``, `w3d_engine_effective_render_features`).
///
/// "Effective" is what the settings, the scene, the build and the device allow; it does not say
/// that the frame had work for a feature (order-independent transparency is ``RenderFeatureStatus/on``
/// in a frame without blended materials). What each pass did is ``RenderStats``.
public struct EffectiveRenderFeatures: Equatable, Sendable {
    /// The features last set (``Engine/setRenderFeatures(_:)``).
    public let requested: RenderFeatures
    /// The features the reported frame was encoded with; empty while no frame is reported.
    public let resolved: RenderFeatures
    /// The features in effect in the reported frame, requested or implied.
    public let effective: RenderFeatures
    /// The latest request has not been through a frame yet: no frame since it (no view attached,
    /// nothing drawn yet, a device being rebuilt), or the render thread has not applied it.
    /// While pending with no frame, ``effective`` is empty and every status is ``RenderFeatureStatus/off``
    /// except what needs no device (``RenderFeatureStatus/unsupportedBuild`` and
    /// ``RenderFeatureStatus/noDepthBuffer``).
    public let isPending: Bool
    /// The engine's encoded-frame count when the report was read: the reported frame is that one
    /// or an earlier one. 0 while no frame is reported.
    public let frame: UInt64
    /// The MSAA sample count requested (``EngineConfiguration/sampleCount``).
    public let requestedSampleCount: Int
    /// The MSAA sample count of the reported frame, below ``requestedSampleCount`` when the
    /// device does not support that; 0 while no frame is reported.
    public let sampleCount: Int
    /// The scene's ambient occlusion (``Engine/setAmbientOcclusion(_:)``): requested while its
    /// intensity is above 0.
    public let ambientOcclusion: RenderFeatureStatus
    /// The scene's bloom (not settable through this API yet: ``RenderFeatureStatus/off``).
    public let bloom: RenderFeatureStatus
    /// Tone mapping (not settable through this API yet: ``RenderFeatureStatus/off``).
    public let toneMapping: RenderFeatureStatus
    /// The status of each ``RenderFeatures`` bit, in bit order.
    private let statuses: [RenderFeatureStatus]

    /// The order of ``statuses``: the C report's `status` index.
    private static let order: [RenderFeatures] = [
        .depthPrepass, .occlusionCulling, .tiledLighting, .orderIndependentTransparency,
    ]

    init(_ r: W3DRenderFeatureReport) {
        requested = RenderFeatures(rawValue: r.requested)
        resolved = RenderFeatures(rawValue: r.resolved)
        effective = RenderFeatures(rawValue: r.effective)
        isPending = r.pending != 0
        frame = r.frame
        requestedSampleCount = Int(r.requested_sample_count)
        sampleCount = Int(r.sample_count)
        ambientOcclusion = RenderFeatureStatus(code: r.ambient_occlusion)
        bloom = RenderFeatureStatus(code: r.bloom)
        toneMapping = RenderFeatureStatus(code: r.tone_mapping)
        let s = r.status
        statuses = [s.0, s.1, s.2, s.3].map(RenderFeatureStatus.init(code:))
    }

    /// The status of one feature; ``RenderFeatureStatus/off`` for a set of none or several.
    public func status(of feature: RenderFeatures) -> RenderFeatureStatus {
        guard let index = Self.order.firstIndex(of: feature) else { return .off }
        return statuses[index]
    }

    /// Whether the reported frame used fewer MSAA samples than requested.
    public var isSampleCountLowered: Bool {
        !isPending && sampleCount > 0 && sampleCount < requestedSampleCount
    }

    /// Nothing known: pending, no frame, every status off.
    public static let pending: EffectiveRenderFeatures = {
        var report = W3DRenderFeatureReport()
        report.pending = 1
        return EffectiveRenderFeatures(report)
    }()
}

extension Engine {
    /// Turns the optional passes of the engine's renderer on and off, from the next frame on.
    /// The scene is kept; attachments and pipelines are made again as needed.
    public func setRenderFeatures(_ features: RenderFeatures) throws {
        try mutate { w3d_engine_set_render_features(rawHandle, features.rawValue) }
        renderFeatures = features
    }

    /// Counters of the most recent frame and CPU and GPU timings over the last 128 presented frames.
    public var renderStats: RenderStats {
        var out = W3DRenderStats()
        guard w3d_engine_render_stats(rawHandle, &out) == W3D_STATUS_OK else { return .zero }
        return RenderStats(out)
    }

    /// Which render features the most recent frame ran, and for each requested one it did not
    /// run, why. ``EffectiveRenderFeatures/isPending`` until a frame with the latest request
    /// was encoded: a change of ``setRenderFeatures(_:)`` shows once the render thread has drawn
    /// a frame with it (with a view attached, the next frame, also on demand). The report is
    /// cleared when the render thread applies new render features, native hooks or a new device,
    /// when it removes native hooks that failed, and when it gives up the writes of dropped frames
    /// and starts its renderer over; a frame that fails otherwise keeps the last report.
    /// ``EffectiveRenderFeatures/pending`` if the engine cannot be read.
    public var effectiveRenderFeatures: EffectiveRenderFeatures {
        var out = W3DRenderFeatureReport()
        guard w3d_engine_effective_render_features(rawHandle, &out) == W3D_STATUS_OK else {
            return .pending
        }
        return EffectiveRenderFeatures(out)
    }

    /// Sets the scene's screen-space ambient occlusion; `nil` turns it off (the default).
    public func setAmbientOcclusion(_ occlusion: AmbientOcclusion?) throws {
        let value = occlusion ?? AmbientOcclusion(radius: 0, intensity: 0, bias: 0)
        try mutate {
            w3d_scene_set_ambient_occlusion(rawHandle, value.radius, value.intensity, value.bias)
        }
    }

    /// Gives a node coarser levels of detail, by strictly increasing distance (at most 64), and
    /// a camera distance beyond the last level's from which it is hidden (`nil`: never). The
    /// distance is measured to the centre of the node's bounds and divided by the scene's
    /// level-of-detail bias (``setLODBias(_:)``). A node returns to a finer level only once it is
    /// closer than the boundary by the `hysteresis` fraction, 0 to 0.5. The node's material,
    /// transform, tint and instances apply at every level.
    public func setLevelsOfDetail(_ levels: [LevelOfDetail], cullDistance: Float? = nil,
                                  hysteresis: Float = LevelOfDetail.defaultHysteresis,
                                  of node: Node) throws {
        if let cullDistance, cullDistance == 0 {
            // 0 means "never" to the C ABI; as a distance it is out of range.
            throw EngineError(.invalidArgument, "the cull distance must be beyond the last level's")
        }
        let raw = levels.map(\.cValue)
        try mutate {
            raw.withUnsafeBufferPointer {
                w3d_node_set_lod(rawHandle, node.rawValue, $0.baseAddress, UInt32(clamping: $0.count),
                                 cullDistance ?? 0, hysteresis)
            }
        }
    }

    /// Sets the scene's level-of-detail bias: the camera's distance to each node is divided by it
    /// before its level is chosen, so 2 keeps finer levels twice as far away and 0.5 switches to
    /// coarser ones at half the distance. Positive and finite; 1 by default.
    public func setLODBias(_ bias: Float) throws {
        try mutate { w3d_scene_set_lod_bias(rawHandle, bias) }
    }

    /// Removes a node's levels of detail: it draws its own mesh at every distance.
    public func clearLevelsOfDetail(of node: Node) throws {
        try setLevelsOfDetail([], of: node)
    }
}
