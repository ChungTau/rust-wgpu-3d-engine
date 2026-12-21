import Foundation
import simd

struct BenchmarkFailure: LocalizedError {
    let errorDescription: String?

    init(_ detail: String) {
        errorDescription = detail
    }
}

struct BenchmarkOptions {
    enum Profile: String {
        case forward, deferred

        var samples: Int { self == .forward ? 4 : 1 }
    }

    enum Mode: String {
        case replay, checkpoints, smoke
    }

    let scene: String
    let density: String
    let profile: Profile
    let mode: Mode
    let targetFPS: Int
    let runID: String
    let measuresFootprint: Bool
    let capturesGeometryMask: Bool
    let ifcMeshLayout: IFCMeshLayout?

    init(arguments: [String]) throws {
        var fields: [String: String] = [:]
        let allowed = Set(["--scene", "--density", "--profile", "--mode", "--target-fps", "--run-id",
                           "--footprint", "--coverage", IFCMeshLayout.argument])
        var args = arguments.makeIterator()
        while let key = args.next() {
            guard allowed.contains(key), fields[key] == nil, let value = args.next(), !value.hasPrefix("--") else {
                throw BenchmarkFailure("Invalid, duplicate, or incomplete launch argument \(key).")
            }
            fields[key] = value
        }
        scene = fields["--scene"] ?? "U01"
        density = fields["--density"] ?? "default"
        runID = fields["--run-id"] ?? UUID().uuidString.lowercased()
        guard scene.range(of: #"^U(0[1-9]|10)$"#, options: .regularExpression) != nil,
              Self.safeComponent(density), Self.safeComponent(runID),
              let profile = Profile(rawValue: fields["--profile"] ?? "forward"),
              let mode = Mode(rawValue: fields["--mode"] ?? "replay"),
              let fps = Int(fields["--target-fps"] ?? "60"), fps == 30 || fps == 60 else {
            throw BenchmarkFailure("Expected U01–U10, a safe density and run ID, forward/deferred, replay/checkpoints/smoke, and 30/60 FPS.")
        }
        if let layout = fields[IFCMeshLayout.argument] {
            guard let requestedLayout = IFCMeshLayout(rawValue: layout), scene == "U03", density == "ifc_v1",
                  mode == .checkpoints, fps == 60, fields["--footprint"] == nil, fields["--coverage"] == nil else {
                throw BenchmarkFailure(
                    "--ifc-mesh-layout standard|static-unlit requires U03/ifc_v1 60 Hz checkpoints without coverage or footprint options."
                )
            }
            #if os(iOS) && !targetEnvironment(simulator)
            throw BenchmarkFailure("--ifc-mesh-layout requires the iOS Simulator.")
            #else
            ifcMeshLayout = requestedLayout
            #endif
        } else {
            ifcMeshLayout = nil
        }
        if let coverage = fields["--coverage"] {
            guard coverage == GeometryMaskCapture.protocolName, mode == .checkpoints, fields["--footprint"] == nil,
                  (scene, density, profile) == ("U03", "1x", .forward) else {
                throw BenchmarkFailure("--coverage geometry-v2 requires U03/1x forward checkpoints without footprint sampling.")
            }
        }
        capturesGeometryMask = fields["--coverage"] != nil
        if let footprint = fields["--footprint"] {
            guard footprint == "task-vm-v1", mode == .replay else {
                throw BenchmarkFailure("--footprint task-vm-v1 requires replay mode.")
            }
            #if targetEnvironment(simulator)
            throw BenchmarkFailure("--footprint task-vm-v1 requires a physical iOS device.")
            #endif
        }
        measuresFootprint = fields["--footprint"] != nil
        #if !targetEnvironment(simulator)
        guard mode != .smoke else { throw BenchmarkFailure("Smoke mode is simulator-only.") }
        #endif
        self.profile = profile
        self.mode = mode
        targetFPS = fps
    }

    private static func safeComponent(_ value: String) -> Bool {
        value.range(of: #"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$"#, options: .regularExpression) != nil
    }
}

struct BenchmarkPack {
    struct Entry: Decodable {
        let scene: String
        let density: String
        let manifest: String
        let manifest_sha256: String
        let replay_sha256: String
    }

    private struct Index: Decodable {
        let suite: String
        let scenes: [Entry]
        let variant: String?
    }

    struct Contract: Decodable {
        let suite: String
        let required_features: [String]
        let camera_policy: String
        let camera_cuts_s: [Double]
        let local_light_count: Int
        let msaa_by_profile: [String: Int]
        let warmup_s: Double
        let pixel_protocol: String?
    }

    private struct ExtensionFields: Decodable {
        struct Dimensions: Decodable {
            let reference_width_px: Int
            let reference_height_px: Int
        }
        let render_config: Dimensions
        let unreal_ios: Contract
    }

    private static let suite = "w3d-unreal-ios/1"
    private static let cameraPolicy = "linear_hold_before_cut_v1"
    private static let supported = Set([
        "instancing", "instance_tint", "lambert", "textured", "local_lights", "lod",
        "alpha_blend", "camera_cut", "sustained", "alpha_mask", "directional_shadows", "pbr",
    ])

    let entry: Entry
    let contract: Contract
    let manifest: SceneManifest
    let assetDir: URL
    let referenceSize: [Int]
    let usesAlignedDrawable: Bool

    var unavailableFeatures: [String] {
        Self.unavailableFeatures(required: contract.required_features, materials: manifest.materials)
    }

    static func unavailableFeatures(required: [String], materials: [SceneManifest.MaterialSpec]) -> [String] {
        var unavailable = Set(required).subtracting(Self.supported)
        for material in materials {
            if SceneManifest.MaterialSpec.Model(rawValue: material.shader_model) == nil {
                unavailable.insert(material.shader_model)
            }
            if !["opaque", "alpha", "mask"].contains(material.blend) {
                unavailable.insert(material.blend)
            }
        }
        return unavailable.sorted()
    }

    func validateMaterials() throws {
        for material in manifest.materials {
            _ = try material.validatedState()
        }
        let required = Set(contract.required_features)
        guard !required.contains("pbr") || manifest.materials.contains(where: { $0.shader_model == "pbr" }),
              !required.contains("alpha_mask") || manifest.materials.contains(where: { $0.blend == "mask" }),
              !required.contains("directional_shadows") || manifest.lighting.directional.casts_shadows == true else {
            throw BenchmarkFailure("Required material or shadow features have no corresponding scene input.")
        }
        switch entry.scene {
        case "U05":
            try validateFoliage()
        case "U08":
            try validatePBRGrid()
        default:
            break
        }
    }

    private func validateFoliage() throws {
        guard manifest.lighting.directional.casts_shadows == true, manifest.materials.count == 2,
              let leaves = manifest.materials.first(where: { $0.id == "leaves" }),
              leaves.shader_model == "lambert", leaves.blend == "mask", leaves.alpha_cutoff == 0.5,
              leaves.cull == "none", leaves.depth_test, leaves.depth_write, leaves.texture_id == "leaf_mask",
              let mask = manifest.textures.first(where: { $0.id == "leaf_mask" }),
              mask.width == 64, mask.height == 64, mask.srgb, !mask.mipmaps,
              mask.filter == "linear", mask.address_mode == "clamp",
              let hedges = manifest.nodes.first(where: { $0.id == "hedges" }),
              hedges.visible, hedges.material_id == leaves.id, hedges.instance_group_id == "leaf_cards",
              let cards = manifest.instances.first(where: { $0.id == "leaf_cards" }),
              cards.count == 364, !cards.dynamic, manifest.nodes.count == 2,
              manifest.nodes.allSatisfy({ $0.casts_shadows != false })
        else { throw BenchmarkFailure("U05 requires the authored two-sided 0.5 mask, 364 leaf cards, and directional casters.") }
    }

    private func validatePBRGrid() throws {
        guard manifest.materials.count == 13, manifest.nodes.count == 13,
              manifest.materials.allSatisfy({ $0.shader_model == "pbr" && $0.blend == "opaque"
                  && $0.texture_id == "tile" && $0.depth_test && $0.depth_write }),
              let tile = manifest.textures.first(where: { $0.id == "tile" }),
              tile.width == 2048, tile.height == 2048, tile.srgb,
              matchesPBR(id: "stage", mesh: "floor", metallic: 0, roughness: 0.8) else {
            throw BenchmarkFailure("U08 requires 13 PBR materials, the authored floor, and the 2048×2048 sRGB texture.")
        }
        let samples = manifest.materials.filter { $0.id.hasPrefix("sample_") }
        guard let template = samples.first, samples.count == 12,
              samples.allSatisfy({ $0.base_color == template.base_color && $0.cull == template.cull }) else {
            throw BenchmarkFailure("U08 sample surfaces must share their non-PBR-factor material settings.")
        }
        for (row, metallic) in [Float(0), 0.5, 1].enumerated() {
            for (column, roughness) in [Float(0.12), 0.38, 0.64, 0.90].enumerated() {
                let id = "sample_\(row)_\(column)"
                guard matchesPBR(id: id, mesh: "sphere", metallic: metallic, roughness: roughness) else {
                    throw BenchmarkFailure("U08 PBR pair or node mismatch for \(id).")
                }
            }
        }
    }

    private func matchesPBR(id: String, mesh: String, metallic: Float, roughness: Float) -> Bool {
        manifest.materials.contains { $0.id == id && $0.metallic == metallic && $0.roughness == roughness }
            && manifest.nodes.contains { $0.id == id && $0.material_id == id && $0.mesh_id == mesh
                && $0.visible && $0.instance_group_id == nil }
    }

    init(options: BenchmarkOptions) throws {
        guard let bundle = Bundle.main.url(forResource: "GeneratedAssets", withExtension: nil) else {
            throw BenchmarkFailure("The app bundle is missing its generated workload directory.")
        }
        let decoder = JSONDecoder()
        let inventory = try decoder.decode(Index.self, from: Data(contentsOf: bundle.appendingPathComponent("index.json")))
        let candidates = inventory.scenes.filter { $0.scene == options.scene && $0.density == options.density }
        guard inventory.suite == Self.suite, candidates.count == 1, let entry = candidates.first,
              entry.manifest == "\(options.scene)/\(options.density)/manifest.json" else {
            throw BenchmarkFailure("Requested workload \(options.scene)/\(options.density) is not in the staged index.")
        }
        assetDir = try ManifestLoader.directoryURL(scene: options.scene, density: options.density)
        let data = try ManifestLoader.loadVerifiedData(from: assetDir, file: "manifest.json", expectedSHA256: entry.manifest_sha256)
        let manifest = try decoder.decode(SceneManifest.self, from: data)
        let fields = try decoder.decode(ExtensionFields.self, from: data)
        let contract = fields.unreal_ios
        let config = manifest.render_config
        let path = manifest.camera_path
        let referenceSize = [fields.render_config.reference_width_px, fields.render_config.reference_height_px]
        let alignedVariant = switch (entry.scene, entry.density) {
        case ("U03", "1x"): "u03_ios4_v1"
        case ("U03", "ifc_v1"): "ifc_ios4_v1"
        default: ""
        }
        let aligned = !alignedVariant.isEmpty && inventory.variant == alignedVariant
            && contract.pixel_protocol == "ios4_1208x2624_v1" && referenceSize == [1208, 2624]
        let nativeVariant: String? = entry.density == "ifc_v1" ? "ifc_v1" : nil
        let native = inventory.variant == nativeVariant && contract.pixel_protocol == nil && referenceSize == [1206, 2622]
        guard (aligned || native), !aligned || inventory.scenes.count == 1,
              entry.density != "ifc_v1" || (entry.scene == "U03" && inventory.scenes.count == 1)
        else { throw BenchmarkFailure("The viewport size, pixel protocol, and pack variant do not agree.") }
        guard (manifest.scene_id, manifest.density_label) == (options.scene, options.density),
              manifest.schema_version == "1.0.0", contract.suite == Self.suite,
              contract.camera_policy == Self.cameraPolicy,
              contract.msaa_by_profile == ["forward": 4, "deferred": 1],
              contract.local_light_count == manifest.lighting.local_lights.count,
              config.initialize_renderer, config.orientation == "portrait",
              config.render_scale == 1.0, !config.hdr, !config.dynamic_resolution,
              config.color_space == "srgb_target_linear_math",
              config.duration_s.isFinite, config.duration_s > 0,
              contract.warmup_s.isFinite, contract.warmup_s > 0,
              path.loop_duration_s.isFinite, path.loop_duration_s > 0,
              path.keyframes.first?.t == 0, !manifest.checkpoints.isEmpty,
              zip(path.keyframes, path.keyframes.dropFirst()).allSatisfy({ $0.t < $1.t }),
              contract.camera_cuts_s.allSatisfy({ cut in path.keyframes.contains(where: { $0.t == cut }) })
        else { throw BenchmarkFailure("Invalid workload manifest, profile, or camera policy.") }
        if options.capturesGeometryMask {
            try GeometryMaskCapture.validatePack(aligned: aligned, manifestHash: entry.manifest_sha256,
                                                 replayHash: entry.replay_sha256,
                                                 checkpoints: manifest.checkpoints.map(\.id))
        }
        if options.ifcMeshLayout != nil {
            try IFCMeshLayout.validatePack(aligned: aligned, targetFPS: config.target_fps,
                                           checkpoints: manifest.checkpoints.map(\.id))
        }
        self.entry = entry
        self.contract = contract
        self.manifest = manifest
        self.referenceSize = referenceSize
        usesAlignedDrawable = aligned
    }
}

enum IFCMeshLayout: String {
    case standard
    case staticUnlit = "static-unlit"

    static let argument = "--ifc-mesh-layout"

    static func validatePack(aligned: Bool, targetFPS: Int, checkpoints: [String]) throws {
        guard aligned, targetFPS == 60, checkpoints == ["CP01", "CP02", "CP03"] else {
            throw BenchmarkFailure("--ifc-mesh-layout requires the aligned IFC pack at 60 Hz with CP01–CP03.")
        }
    }

    private static func fallbackReason(for spec: SceneManifest.MeshSpec, in manifest: SceneManifest) throws -> String? {
        guard spec.usage == "static" else { return "mesh_usage" }
        guard !manifest.lod_config.contains(where: { group in group.levels.contains { $0.mesh_id == spec.id } })
        else { return "lod_level" }
        let uses = manifest.nodes.filter { $0.mesh_id == spec.id }
        guard uses.count == 1, let node = uses.first else { return "mesh_node_count" }
        guard node.instance_group_id == nil else { return "instancing" }
        guard node.lod_group_id == nil else { return "node_lod" }
        guard manifest.lighting.directional.casts_shadows != true, node.casts_shadows != true
        else { return "shadow_casting" }
        let materials = manifest.materials.filter { $0.id == node.material_id }
        guard materials.count == 1, let material = materials.first else { return "material_reference" }
        guard case .unlit = try material.validatedState().shading, material.blend == "opaque"
        else { return "material_mode" }
        return material.texture_id == nil ? nil : "material_texture"
    }

    struct MeshObservation {
        let id: String
        let source: String
        let sha256: String
        let stride: Int
        let vertices: Int
        let indices: Int
        let loaderNS: UInt64
        let creationNS: UInt64
        let fallback: String?

        var sourceVertexBytes: Int { vertices * 48 }
        var submittedVertexBytes: Int { vertices * stride }
        var indexBytes: Int { indices * MemoryLayout<UInt32>.stride }

        var report: [String: Any] {
            var record: [String: Any] = [
                "mesh": id, "source": source, "source_sha256": sha256, "vertex_stride": stride,
                "vertices": vertices, "indices": indices, "decoded_vertex_bytes": sourceVertexBytes,
                "submitted_vertex_bytes": submittedVertexBytes, "submitted_index_bytes": indexBytes,
                "logical_submitted_bytes": submittedVertexBytes + indexBytes, "read_verify_decode_ns": loaderNS,
                "create_mesh_ns": creationNS,
            ]
            if let fallback { record["fallback_reason"] = fallback }
            return record
        }
    }

    func createMesh<Mesh>(
        spec: SceneManifest.MeshSpec, payload: DecodedMeshPayload, manifest: SceneManifest, loaderNS: UInt64,
        standard: () throws -> Mesh, staticUnlit: () throws -> (mesh: Mesh, vertexStride: Int)
    ) throws -> (mesh: Mesh, observation: MeshObservation) {
        guard payload.vertexCount > 0, payload.vertexCount == spec.vertex_count,
              payload.vertexBytes.count % 48 == 0, payload.vertexBytes.count / 48 == payload.vertexCount,
              !payload.indices.isEmpty, payload.indices.count == spec.index_count,
              payload.indices.count % 3 == 0, payload.indices.count / 3 == spec.triangle_count else {
            throw BenchmarkFailure("IFC mesh \(spec.id) decoded counts differ from the authored indexed triangles.")
        }
        let fallback = self == .staticUnlit ? try Self.fallbackReason(for: spec, in: manifest) : nil
        let start = DispatchTime.now().uptimeNanoseconds
        let result: (mesh: Mesh, vertexStride: Int)
        if self == .staticUnlit, fallback == nil {
            do {
                result = try staticUnlit()
            } catch {
                throw BenchmarkFailure("Static Unlit mesh \(spec.id) creation failed: \(error.localizedDescription)")
            }
        } else {
            result = (try standard(), 48)
        }
        let elapsed = DispatchTime.now().uptimeNanoseconds - start
        return (result.mesh, MeshObservation(
            id: spec.id, source: spec.binary_file, sha256: spec.sha256, stride: result.vertexStride,
            vertices: payload.vertexCount, indices: payload.indices.count,
            loaderNS: loaderNS, creationNS: elapsed, fallback: fallback
        ))
    }

    func report(meshes: [MeshObservation], sceneBuildNS: UInt64?, sceneToFirstHostPresentNS: UInt64?) -> [String: Any] {
        let submittedVertices = meshes.reduce(0) { $0 + $1.submittedVertexBytes }
        let indices = meshes.reduce(0) { $0 + $1.indexBytes }
        var report: [String: Any] = [
            "requested_layout": rawValue, "meshes": meshes.map(\.report),
            "mesh_count": meshes.count, "fallback_meshes": meshes.count(where: { $0.fallback != nil }),
            "vertices": meshes.reduce(0) { $0 + $1.vertices }, "indices": meshes.reduce(0) { $0 + $1.indices },
            "decoded_vertex_bytes": meshes.reduce(0) { $0 + $1.sourceVertexBytes }, "decoded_index_bytes": indices,
            "submitted_vertex_bytes": submittedVertices, "submitted_index_bytes": indices,
            "logical_submitted_bytes": submittedVertices + indices,
            "read_verify_decode_ns": meshes.reduce(UInt64(0)) { $0 + $1.loaderNS },
            "create_mesh_ns": meshes.reduce(UInt64(0)) { $0 + $1.creationNS },
        ]
        report["scene_build_ns"] = sceneBuildNS
        report["scene_ready_to_first_host_present_ns"] = sceneToFirstHostPresentNS
        return report
    }
}

struct GeometryMaskCapture {
    static let protocolName = "geometry-v2"
    static let manifestHash = "04a052f5a2b5746bd85672803673e690c25eaf4108b97df826460aa7bdbdde8c"
    static let replayHash = "8a248f21e183294a6df10ab7ded0603f98921906a31d80463c0924f8aa85d66e"

    enum Role: String, CaseIterable {
        case viewport, black, white, restored

        func clearColor(original: SIMD4<Float>) -> SIMD4<Float> {
            switch self {
            case .viewport, .restored: original
            case .black: SIMD4(0, 0, 0, 1)
            case .white: SIMD4(1, 1, 1, 1)
            }
        }

        func filename(checkpoint: String) -> String {
            let suffix = self == .viewport ? "" : "_\(rawValue)"
            return "U03_1x_\(checkpoint)\(suffix).png"
        }
    }

    static func validatePack(aligned: Bool, manifestHash: String, replayHash: String, checkpoints: [String]) throws {
        let expected = (1...12).map { String(format: "CP%02d", $0) }
        guard aligned, manifestHash == Self.manifestHash, replayHash == Self.replayHash, checkpoints == expected else {
            throw BenchmarkFailure("geometry-v2 requires the original aligned U03/1x pack and all twelve checkpoints.")
        }
    }

    let checkpoint: String
    let originalClear: SIMD4<Float>
    private(set) var lastFrame: UInt64
    private var frames: [[String: Any]] = []

    init(checkpoint: String, originalClear: SIMD4<Float>, previousFrame: UInt64) {
        self.checkpoint = checkpoint
        self.originalClear = originalClear
        lastFrame = previousFrame
    }

    mutating func record(_ role: Role, file: String, sha256: String, width: Int, height: Int,
                         frameIndex: UInt64) throws {
        let expected = Role.allCases
        guard frames.count < expected.count, role == expected[frames.count], frameIndex > lastFrame,
              file == role.filename(checkpoint: checkpoint), (width, height) == (1208, 2624) else {
            throw BenchmarkFailure("Invalid geometry-v2 readback for \(checkpoint)/\(role.rawValue).")
        }
        let clear = role.clearColor(original: originalClear)
        frames.append(["role": role.rawValue, "file": file, "sha256": sha256, "width": width, "height": height,
                       "frame_index": frameIndex, "clear_rgb": [clear.x, clear.y, clear.z], "applied": true])
        lastFrame = frameIndex
    }

    func report() throws -> [String: Any] {
        guard frames.count == Role.allCases.count else {
            throw BenchmarkFailure("Incomplete geometry-v2 readbacks for \(checkpoint).")
        }
        return ["protocol": Self.protocolName, "checkpoint": checkpoint, "frames": frames]
    }
}

enum LinearReplay {
    static func pose(_ path: SceneManifest.CameraPathSpec, cuts: [Double], at time: Double) -> CameraPose {
        let phase = max(time, 0).truncatingRemainder(dividingBy: path.loop_duration_s)
        let frames = path.keyframes
        for (from, to) in zip(frames, frames.dropFirst()) where phase < to.t {
            if cuts.contains(to.t) { return CameraReplay.pose(from: from) }
            let a = CameraReplay.pose(from: from)
            let b = CameraReplay.pose(from: to)
            let u = Float((phase - from.t) / (to.t - from.t))
            return CameraPose(eye: a.eye + (b.eye - a.eye) * u,
                              target: a.target + (b.target - a.target) * u,
                              up: simd_normalize(a.up + (b.up - a.up) * u))
        }
        return CameraReplay.pose(from: frames[frames.count - 1])
    }
}
