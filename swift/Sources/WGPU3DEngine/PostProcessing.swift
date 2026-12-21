import WGPU3DEngineFFI

/// The working resolution of the ambient-occlusion estimator.
public enum SSAOResolution: Equatable, Sendable {
    case full
    /// Estimate on 2×2 footprints and resolve at the output resolution.
    case half
    /// A code emitted by a newer library. The current input contract accepts full and half.
    case unknown(UInt32)

    public var rawValue: UInt32 {
        switch self {
        case .full: return W3D_POST_SSAO_FULL
        case .half: return W3D_POST_SSAO_HALF
        case .unknown(let code): return code
        }
    }

    init(code: UInt32) {
        switch code {
        case W3D_POST_SSAO_FULL: self = .full
        case W3D_POST_SSAO_HALF: self = .half
        default: self = .unknown(code)
        }
    }
}

/// Adds filtered light from parts of the scene above a brightness threshold.
public struct BloomSettings: Equatable, Sendable {
    /// Nonnegative intensity. Zero turns bloom off.
    public var intensity: Float
    /// Nonnegative threshold in linear colour after exposure.
    public var threshold: Float
    /// Nonnegative width of the soft transition below the threshold.
    public var knee: Float
    /// Scale of the blur between levels, in 0.25 through 4.
    public var radius: Float

    public init(intensity: Float = 0.1, threshold: Float = 1, knee: Float = 0.5, radius: Float = 1) {
        self.intensity = intensity
        self.threshold = threshold
        self.knee = knee
        self.radius = radius
    }
}

/// Optional post-processing settings paired with a renderer profile.
/// Activate ambient occlusion with ``Engine/setAmbientOcclusion(_:)``.
/// Bloom and exposure use the tone mapper selected by the renderer profile.
public struct PostProcessingSettings: Equatable, Sendable {
    public var ambientOcclusionResolution: SSAOResolution
    /// Maximum number of bloom levels, from 1 through 7.
    public var bloomMaxLevels: UInt32
    /// Nil disables bloom.
    public var bloom: BloomSettings?
    /// Finite nonnegative linear colour multiplier. 1 is neutral.
    public var exposure: Float

    public init(ambientOcclusionResolution: SSAOResolution = .full, bloomMaxLevels: UInt32 = 7,
                bloom: BloomSettings? = nil, exposure: Float = 1) {
        self.ambientOcclusionResolution = ambientOcclusionResolution
        self.bloomMaxLevels = bloomMaxLevels
        self.bloom = bloom
        self.exposure = exposure
    }

    var cValue: W3DPostSettings {
        var value = W3DPostSettings()
        value.size = UInt32(MemoryLayout<W3DPostSettings>.size)
        value.version = W3D_MOBILE_STRUCT_VERSION
        value.ssao_resolution = ambientOcclusionResolution.rawValue
        value.bloom_max_levels = bloomMaxLevels
        value.exposure = exposure
        if let bloom {
            value.flags = W3D_POST_SETTINGS_BLOOM
            value.bloom_intensity = bloom.intensity
            value.bloom_threshold = bloom.threshold
            value.bloom_knee = bloom.knee
            value.bloom_radius = bloom.radius
        }
        return value
    }

    init(_ value: W3DPostSettings) {
        ambientOcclusionResolution = SSAOResolution(code: value.ssao_resolution)
        bloomMaxLevels = value.bloom_max_levels
        exposure = value.exposure
        if value.flags & W3D_POST_SETTINGS_BLOOM != 0 {
            bloom = BloomSettings(intensity: value.bloom_intensity, threshold: value.bloom_threshold,
                                  knee: value.bloom_knee, radius: value.bloom_radius)
        }
    }
}

/// A coherent snapshot of a renderer profile and its matching post-processing evidence.
public struct PostDiagnostics: Equatable, Sendable {
    public struct Frame: Equatable, Sendable {
        public struct AmbientOcclusionWork: Equatable, Sendable {
            public let resolution: SSAOResolution
            public let depthExtent: SIMD2<UInt32>
            public let rawExtent: SIMD2<UInt32>
            public let outputExtent: SIMD2<UInt32>
        }

        public struct BloomWork: Equatable, Sendable {
            public let baseExtent: SIMD2<UInt32>
            public let levels: UInt32
        }

        /// The multiplier configured at encoding. See the matching profile frame's
        /// tone-mapping status for whether the built-in mapper ran.
        public let configuredExposure: Float
        public let ambientOcclusion: AmbientOcclusionWork?
        public let bloom: BloomWork?

        init(_ value: W3DPostDiagnostics) {
            configuredExposure = value.configured_exposure
            ambientOcclusion = value.flags & W3D_POST_REPORT_AO == 0 ? nil : AmbientOcclusionWork(
                resolution: SSAOResolution(code: value.ao_resolution),
                depthExtent: SIMD2(value.ao_depth_extent.0, value.ao_depth_extent.1),
                rawExtent: SIMD2(value.ao_raw_extent.0, value.ao_raw_extent.1),
                outputExtent: SIMD2(value.ao_output_extent.0, value.ao_output_extent.1))
            bloom = value.flags & W3D_POST_REPORT_BLOOM == 0 ? nil : BloomWork(
                baseExtent: SIMD2(value.bloom_base_extent.0, value.bloom_base_extent.1),
                levels: value.bloom_levels)
        }
    }

    public let profile: RenderDiagnostics
    /// Explicit post-processing settings, if supplied with the latest request.
    public let requested: PostProcessingSettings?
    /// Recorded post work up to the stage in `profile.frame`.
    public let frame: Frame?

    init?(_ value: W3DPostDiagnostics) {
        guard let profile = RenderDiagnostics(value.profile) else { return nil }
        self.profile = profile
        requested = value.flags & W3D_POST_REPORT_REQUESTED == 0 ? nil : PostProcessingSettings(value.requested_post)
        frame = profile.frame != nil && !profile.isPending && profile.rawRefusal == 0 ? Frame(value) : nil
    }
}

extension Engine {
    /// Queues a renderer profile and its post controls as one request and returns its revision.
    /// Read ``postDiagnostics`` for admission and fallback information.
    @discardableResult
    public func setRendererProfile(_ profile: RendererProfile, post: PostProcessingSettings) throws -> UInt64 {
        var input = profile.cValue
        var settings = post.cValue
        var revision: UInt64 = 0
        try check(w3d_engine_set_renderer_profile_with_post(rawHandle, &input, &settings, &revision))
        sceneChanged()
        return revision
    }

    /// The latest profile and matching post-processing evidence, read together.
    public var postDiagnostics: PostDiagnostics? {
        var output = W3DPostDiagnostics()
        output.size = UInt32(MemoryLayout<W3DPostDiagnostics>.size)
        output.version = W3D_MOBILE_STRUCT_VERSION
        guard w3d_engine_post_diagnostics(rawHandle, &output) == W3D_STATUS_OK else { return nil }
        return PostDiagnostics(output)
    }
}
