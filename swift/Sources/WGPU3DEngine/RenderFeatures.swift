import Foundation
import WGPU3DEngineFFI

/// Optional passes of an engine's renderer (`W3DRenderFeature`). All are off by default; set them
/// in ``EngineConfiguration/renderFeatures`` or with ``Engine/setRenderFeatures(_:)``. A feature
/// the device or the build cannot run is ignored, not refused: its counter in ``RenderStats``
/// stays 0.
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

/// Counters of the optional passes of an engine's most recent frame (``Engine/renderStats``).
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
    /// Light tiles of tiled lighting: the tiles covering the target (culled only in frames
    /// with local lights).
    public var lightTiles: UInt32
    /// Draw calls that added to the order-independent transparency sums (also in
    /// ``EngineStats/drawCalls``).
    public var transparencyDrawCalls: UInt32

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
    }

    /// All counters 0.
    public static let zero = RenderStats(W3DRenderStats())

    /// The counters as one line of JSON with sorted keys.
    public var jsonString: String { encodeJSONLine(self) }
}

extension Engine {
    /// Turns the optional passes of the engine's renderer on and off, from the next frame on.
    /// The scene is kept; attachments and pipelines are made again as needed.
    public func setRenderFeatures(_ features: RenderFeatures) throws {
        try mutate { w3d_engine_set_render_features(rawHandle, features.rawValue) }
        renderFeatures = features
    }

    /// The counters of the optional passes of the most recent frame.
    public var renderStats: RenderStats {
        var out = W3DRenderStats()
        guard w3d_engine_render_stats(rawHandle, &out) == W3D_STATUS_OK else { return .zero }
        return RenderStats(out)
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
