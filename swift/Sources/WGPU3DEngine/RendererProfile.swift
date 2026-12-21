import WGPU3DEngineFFI

/// Depth attachment requested by a renderer profile.
public enum ProfileDepthFormat: UInt32, Sendable {
    case none = 0, depth32Float, depth24Plus, depth24PlusStencil8, depth32FloatStencil8, depth16Unorm
}

/// Tone mapping for the built-in output path.
public enum ToneMapping: UInt32, Sendable {
    case none = 0, clamp, reinhard, aces, neutral
}

/// Requested local light selection and culling.
public enum ForwardLighting: UInt32, Sendable {
    case worldGrid = 0, viewCPU, viewGPU, exhaustive
}

/// Requested renderer settings. The per-frame report describes effective support.
public struct RenderPolicy: Equatable, Sendable {
    public var sampleCount: UInt32 = 4
    public var depthFormat: ProfileDepthFormat = .depth32Float
    public var frustumCulling = true
    public var features: RenderFeatures = []
    public var toneMapping: ToneMapping = .none

    public init() {}
}

/// Directional shadow setup and the requested sizes of directional and local shadow maps.
public struct ShadowSettings: Equatable, Sendable {
    public var directionalMapSize: UInt32 = 0
    public var localMapSize: UInt32 = 0
    public var cascades: UInt32 = 3
    public var distance: Float = 20
    public var splitLambda: Float = 0.75
    public var cascadeBlend: Float = 0.1
    public var depthBias: Float = 1
    public var normalBias: Float = 1.5

    public init() {}
}

/// Optional limits on logical renderer ownership. A present zero differs from no limit.
public struct ResourceBudget: Equatable, Sendable {
    public var sceneCPUBytes: UInt64?
    public var ordinaryUploadBytesPerFrame: UInt64?
    public var streamUploadBytesPerFrame: UInt64?
    public var rendererGPUBytes: UInt64?
    public var materialPipelines: UInt64?
    public var idleUploadBytes: UInt64?
    public var pressureStreamGPUBytes: UInt64?

    public init() {}
}

/// Upload work and retention settings. Configuring them does not attach a stream.
public struct StreamingSettings: Equatable, Sendable {
    /// Optional positive queued upload allowance in bytes.
    public var uploadBudget: UInt64?
    public var deferredLimit: UInt64?

    public init() {}
}

/// One render configuration request. Cadence is configured independently on the hosting view.
public struct RendererProfile: Equatable, Sendable {
    public var policy = RenderPolicy()
    public var lighting: ForwardLighting = .worldGrid
    public var shadows = ShadowSettings()
    public var budget = ResourceBudget()
    public var streaming = StreamingSettings()

    public init() {}

    var cValue: W3DRendererProfile {
        var value = W3DRendererProfile()
        value.size = UInt32(MemoryLayout<W3DRendererProfile>.size)
        value.version = W3D_MOBILE_STRUCT_VERSION
        value.sample_count = policy.sampleCount
        value.depth_format = policy.depthFormat.rawValue
        value.render_flags = policy.features.rawValue
            | (policy.frustumCulling ? W3D_PROFILE_FRUSTUM_CULLING : 0)
        value.tone_mapping = policy.toneMapping.rawValue
        value.forward_lighting = lighting.rawValue
        value.shadow_map_size = shadows.directionalMapSize
        value.local_shadow_map_size = shadows.localMapSize
        value.shadow_cascades = shadows.cascades
        value.shadow_distance = shadows.distance
        value.shadow_split_lambda = shadows.splitLambda
        value.shadow_cascade_blend = shadows.cascadeBlend
        value.shadow_depth_bias = shadows.depthBias
        value.shadow_normal_bias = shadows.normalBias
        let limits = [
            (W3D_PROFILE_BUDGET_SCENE_CPU, budget.sceneCPUBytes),
            (W3D_PROFILE_BUDGET_ORDINARY_UPLOAD, budget.ordinaryUploadBytesPerFrame),
            (W3D_PROFILE_BUDGET_STREAM_UPLOAD, budget.streamUploadBytesPerFrame),
            (W3D_PROFILE_BUDGET_RENDERER_GPU, budget.rendererGPUBytes),
            (W3D_PROFILE_BUDGET_MATERIAL_PIPELINES, budget.materialPipelines),
            (W3D_PROFILE_BUDGET_IDLE_UPLOAD, budget.idleUploadBytes),
            (W3D_PROFILE_BUDGET_PRESSURE_STREAM, budget.pressureStreamGPUBytes),
        ]
        for (flag, limit) in limits where limit != nil { value.budget_flags |= flag }
        value.scene_cpu_bytes = budget.sceneCPUBytes ?? 0
        value.ordinary_upload_bytes_per_frame = budget.ordinaryUploadBytesPerFrame ?? 0
        value.stream_upload_bytes_per_frame = budget.streamUploadBytesPerFrame ?? 0
        value.renderer_gpu_bytes = budget.rendererGPUBytes ?? 0
        value.material_pipelines = budget.materialPipelines ?? 0
        value.idle_upload_bytes = budget.idleUploadBytes ?? 0
        value.pressure_stream_gpu_bytes = budget.pressureStreamGPUBytes ?? 0
        if let target = streaming.uploadBudget {
            value.streaming_flags |= W3D_PROFILE_STREAM_UPLOAD_BUDGET
            value.upload_budget = target
        }
        if let limit = streaming.deferredLimit {
            value.streaming_flags |= W3D_PROFILE_STREAM_DEFERRED_LIMIT
            value.deferred_limit = limit
        }
        return value
    }

    init?(_ value: W3DRendererProfile) {
        guard let depth = ProfileDepthFormat(rawValue: value.depth_format),
              let tone = ToneMapping(rawValue: value.tone_mapping),
              let forward = ForwardLighting(rawValue: value.forward_lighting) else { return nil }
        policy.sampleCount = value.sample_count
        policy.depthFormat = depth
        policy.frustumCulling = value.render_flags & W3D_PROFILE_FRUSTUM_CULLING != 0
        policy.features = RenderFeatures(rawValue: value.render_flags & ~W3D_PROFILE_FRUSTUM_CULLING)
        policy.toneMapping = tone
        lighting = forward
        shadows.directionalMapSize = value.shadow_map_size
        shadows.localMapSize = value.local_shadow_map_size
        shadows.cascades = value.shadow_cascades
        shadows.distance = value.shadow_distance
        shadows.splitLambda = value.shadow_split_lambda
        shadows.cascadeBlend = value.shadow_cascade_blend
        shadows.depthBias = value.shadow_depth_bias
        shadows.normalBias = value.shadow_normal_bias
        func limit(_ bit: UInt32, _ amount: UInt64) -> UInt64? {
            value.budget_flags & bit == 0 ? nil : amount
        }
        budget.sceneCPUBytes = limit(W3D_PROFILE_BUDGET_SCENE_CPU, value.scene_cpu_bytes)
        budget.ordinaryUploadBytesPerFrame =
            limit(W3D_PROFILE_BUDGET_ORDINARY_UPLOAD, value.ordinary_upload_bytes_per_frame)
        budget.streamUploadBytesPerFrame =
            limit(W3D_PROFILE_BUDGET_STREAM_UPLOAD, value.stream_upload_bytes_per_frame)
        budget.rendererGPUBytes = limit(W3D_PROFILE_BUDGET_RENDERER_GPU, value.renderer_gpu_bytes)
        budget.materialPipelines = limit(W3D_PROFILE_BUDGET_MATERIAL_PIPELINES, value.material_pipelines)
        budget.idleUploadBytes = limit(W3D_PROFILE_BUDGET_IDLE_UPLOAD, value.idle_upload_bytes)
        budget.pressureStreamGPUBytes =
            limit(W3D_PROFILE_BUDGET_PRESSURE_STREAM, value.pressure_stream_gpu_bytes)
        if value.streaming_flags & W3D_PROFILE_STREAM_UPLOAD_BUDGET != 0 {
            streaming.uploadBudget = value.upload_budget
        }
        if value.streaming_flags & W3D_PROFILE_STREAM_DEFERRED_LIMIT != 0 {
            streaming.deferredLimit = value.deferred_limit
        }
    }
}

extension Engine {
    /// Queues a profile and returns its revision. An asynchronous refusal or an effective
    /// frame can be read from `renderDiagnostics`. Profile settings are read through
    /// that report. A plain profile restores the Apple post defaults after an explicit
    /// post-processing request, while ambient-occlusion activation remains a scene control.
    /// `renderFeatures` continues to track the legacy setter.
    @discardableResult
    public func setRendererProfile(_ profile: RendererProfile) throws -> UInt64 {
        var input = profile.cValue
        var revision: UInt64 = 0
        try check(w3d_engine_set_renderer_profile(rawHandle, &input, &revision))
        sceneChanged()
        return revision
    }

    /// Current device facts, once the painter has observed a device for a profile.
    public var rendererCapabilities: RendererCapabilities? {
        var output = W3DRendererCapabilities()
        output.size = UInt32(MemoryLayout<W3DRendererCapabilities>.size)
        output.version = W3D_MOBILE_STRUCT_VERSION
        guard w3d_engine_renderer_capabilities(rawHandle, &output) == W3D_STATUS_OK,
              output.available != 0 else { return nil }
        return RendererCapabilities(output)
    }

    /// The latest profile request and its matching frame evidence or refusal.
    public var renderDiagnostics: RenderDiagnostics? {
        var output = W3DRenderDiagnostics()
        output.size = UInt32(MemoryLayout<W3DRenderDiagnostics>.size)
        output.version = W3D_MOBILE_STRUCT_VERSION
        guard w3d_engine_render_diagnostics(rawHandle, &output) == W3D_STATUS_OK else { return nil }
        return RenderDiagnostics(output)
    }
}
