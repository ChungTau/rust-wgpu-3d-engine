import Foundation
import simd
import WGPU3DEngine

@MainActor
final class BenchSceneController {
    let engine: Engine
    let manifest: SceneManifest
    private var dynamicGroups: [(node: Node, base: [Instance], updateCount: Int)] = []
    /// The render features the manifest asks for. Main ignores a feature the build or device
    /// cannot run (L3); BenchRunner checks `engine.effectiveRenderFeatures` against this set.
    private(set) var requestedRenderFeatures: RenderFeatures = []
    private(set) var registeredLocalLights = 0
    private(set) var registeredMeshes = 0
    private(set) var registeredMeshTriangles = 0
    private(set) var registeredNodes = 0

    struct TypedMaterial {
        let id: String
        let textureID: String?
        let metallic: Float?
        let roughness: Float?
        let cutoff: Float?
    }

    private(set) var typedMaterials: [TypedMaterial] = []
    private(set) var textureSizes: [String: SIMD2<Int>] = [:]
    private(set) var srgbTextures: Set<String> = []
    private(set) var registeredMaskedInstances = 0
    private(set) var registeredShadowCastingNodes = 0
    private(set) var directionalProfile: RendererProfile?
    private(set) var profileRevision: UInt64?
    #if targetEnvironment(simulator)
    private var pbrSamples: [(node: Node, material: Material)] = []
    private var pbrReference: Material?
    #endif

    typealias MeshFactory = (
        SceneManifest.MeshSpec, DecodedMeshPayload, UInt64, () throws -> Mesh
    ) throws -> Mesh

    init(engine: Engine, manifest: SceneManifest, assetDir: URL, meshFactory: MeshFactory? = nil) throws {
        self.engine = engine
        self.manifest = manifest
        try buildScene(assetDir: assetDir, meshFactory: meshFactory)
    }

    private func buildScene(assetDir: URL, meshFactory: MeshFactory?) throws {
        let rc = manifest.render_config
        try engine.setClearColor(CameraReplay.vec4(rc.clear_color))

        var features: RenderFeatures = []
        if rc.depth_prepass == true { features.insert(.depthPrepass) }
        if rc.occlusion_culling == true { features.insert(.occlusionCulling) }
        if rc.tiled_lighting == true { features.insert(.tiledLighting) }
        if rc.order_independent_transparency == true { features.insert(.orderIndependentTransparency) }
        requestedRenderFeatures = features
        let dir = manifest.lighting.directional
        if dir.casts_shadows == true {
            guard let samples = UInt32(exactly: engine.configuration.sampleCount) else {
                throw ManifestError.invalidBinary("invalid engine sample count for directional shadows")
            }
            var profile = RendererProfile()
            profile.policy.sampleCount = samples
            profile.policy.depthFormat = engine.configuration.depthBuffer ? .depth32Float : .none
            profile.policy.features = features
            profile.shadows.directionalMapSize = 1024
            profile.shadows.cascades = 1
            profile.shadows.distance = 70
            directionalProfile = profile
            profileRevision = try engine.setRendererProfile(profile)
        } else if !features.isEmpty {
            try engine.setRenderFeatures(features)
        }

        // Lighting
        try engine.setDirectionalLight(
            direction: CameraReplay.vec3(dir.direction),
            color: CameraReplay.vec3(dir.color),
            intensity: dir.intensity
        )
        let amb = manifest.lighting.ambient
        try engine.setAmbientLight(color: CameraReplay.vec3(amb.color), intensity: amb.intensity)

        // Local-light colours are sRGB-encoded in the manifest (METHODOLOGY.md, "Light colour"):
        // Unity assigns them to `Light.color` and URP shades with `color.linear`, so decode them
        // the same way. Directional and ambient colours stay linear: Unity passes those as raw
        // shader vectors.
        for light in manifest.lighting.local_lights {
            let color = ManifestColor.srgbToLinear(light.color)
            let pos = CameraReplay.vec3(light.position)
            if light.kind == "spot" {
                let ldir = CameraReplay.vec3(light.direction ?? [0, -1, 0])
                _ = try engine.makeLight(
                    .spot(
                        at: pos,
                        direction: ldir,
                        innerAngle: light.inner_angle_rad ?? 0.35,
                        outerAngle: light.outer_angle_rad ?? 0.6,
                        color: color,
                        intensity: light.intensity,
                        range: light.range
                    )
                )
            } else {
                _ = try engine.makeLight(
                    .point(at: pos, color: color, intensity: light.intensity, range: light.range)
                )
            }
            registeredLocalLights += 1
        }

        // Camera
        let cp = manifest.camera_path
        try engine.setPerspective(
            fovY: cp.fov_y_deg * .pi / 180.0,
            near: cp.near,
            far: cp.far
        )
        let initialPose = CameraReplay.evaluate(path: cp, timeSeconds: 0.0)
        try engine.lookAt(eye: initialPose.eye, target: initialPose.target, up: initialPose.up)

        // Textures
        var textures: [String: Texture] = [:]
        for texSpec in manifest.textures {
            let raw = try ManifestLoader.loadVerifiedData(from: assetDir, file: texSpec.binary_file, expectedSHA256: texSpec.sha256)
            let payload = try ManifestLoader.decodeTexture(data: raw)
            guard payload.width == texSpec.width, payload.height == texSpec.height,
                  payload.srgb == texSpec.srgb, textures[texSpec.id] == nil else {
                throw ManifestError.invalidBinary("duplicate texture or inconsistent metadata for \(texSpec.id)")
            }
            let filter: TextureFilter = texSpec.filter == "nearest" ? .nearest : .linear
            let addr: AddressMode = switch texSpec.address_mode {
            case "clamp": .clampToEdge
            case "mirror": .mirrorRepeat
            default: .repeat
            }
            let opts = TextureOptions(srgb: payload.srgb, mipmaps: texSpec.mipmaps, filter: filter, addressMode: addr)
            textures[texSpec.id] = try engine.makeTexture(
                rgba8: payload.rgbaBytes,
                width: payload.width,
                height: payload.height,
                options: opts
            )
            textureSizes[texSpec.id] = SIMD2(payload.width, payload.height)
            if payload.srgb { srgbTextures.insert(texSpec.id) }
        }

        // Materials
        var materials: [String: Material] = [:]
        var maskedMaterials: Set<String> = []
        for spec in manifest.materials {
            let state = try spec.validatedState()
            guard materials[spec.id] == nil,
                  spec.texture_id.map({ textures[$0] != nil }) ?? true else {
                throw ManifestError.invalidMaterial(spec.id, "duplicate ID or unknown base texture")
            }
            let color = CameraReplay.vec4(spec.base_color)
            let texture = spec.texture_id.flatMap { textures[$0] }
            let cull: CullMode = switch state.cull {
            case .none: .none
            case .front: .front
            case .back: .back
            }
            let blend: BlendMode = switch state.blend {
            case .opaque, .mask: .opaque
            case .alpha: .alpha
            case .premultiplied: .premultiplied
            case .additive: .additive
            }
            let material: Material
            switch state.shading {
            case .unlit, .lambert:
                var descriptor: MaterialDescriptor = spec.shader_model == "unlit"
                    ? .unlit(color: color, texture: texture) : .lit(color: color, texture: texture)
                descriptor.blend = blend
                descriptor.cull = cull
                descriptor.depthTest = spec.depth_test
                descriptor.depthWrite = spec.depth_write
                material = try engine.makeMaterial(descriptor)
            case .mask(let cutoff):
                var descriptor = AlphaMaskMaterialDescriptor(baseColor: color, alphaCutoff: cutoff, texture: texture)
                descriptor.cull = cull
                descriptor.depthTest = spec.depth_test
                descriptor.depthWrite = spec.depth_write
                material = try engine.makeMaskMaterial(descriptor)
                maskedMaterials.insert(spec.id)
                typedMaterials.append(TypedMaterial(id: spec.id, textureID: spec.texture_id,
                                                    metallic: nil, roughness: nil, cutoff: descriptor.alphaCutoff))
            case let .pbr(metallic, roughness, cutoff):
                var descriptor = PBRMaterialDescriptor(baseColor: color, metallic: metallic, roughness: roughness)
                descriptor.baseColorTexture = texture
                descriptor.alphaCutoff = cutoff
                descriptor.blend = blend
                descriptor.cull = cull
                descriptor.depthTest = spec.depth_test
                descriptor.depthWrite = spec.depth_write
                material = try engine.makePBRMaterial(descriptor)
                if cutoff != nil { maskedMaterials.insert(spec.id) }
                typedMaterials.append(TypedMaterial(id: spec.id, textureID: spec.texture_id,
                                                    metallic: descriptor.metallic, roughness: descriptor.roughness,
                                                    cutoff: descriptor.alphaCutoff))
            }
            materials[spec.id] = material
        }

        // Meshes (decoded directly as StandardVertex byte layout 48B)
        let standardAttrs = [
            VertexAttribute(.position, format: .float32x3, offset: 0, shaderLocation: 0),
            VertexAttribute(.normal, format: .float32x3, offset: 12, shaderLocation: 1),
            VertexAttribute(.texcoord(0), format: .float32x2, offset: 24, shaderLocation: 2),
            VertexAttribute(.color(0), format: .float32x4, offset: 32, shaderLocation: 3),
        ]
        var meshes: [String: Mesh] = [:]
        for meshSpec in manifest.meshes {
            let loadStart = meshFactory.map { _ in DispatchTime.now().uptimeNanoseconds }
            let raw = try ManifestLoader.loadVerifiedData(from: assetDir, file: meshSpec.binary_file, expectedSHA256: meshSpec.sha256)
            let payload = try ManifestLoader.decodeMesh(data: raw)
            let loadElapsed = loadStart.map { DispatchTime.now().uptimeNanoseconds - $0 }
            let makeStandard = {
                try self.engine.makeMesh(
                    vertexData: payload.vertexBytes,
                    stride: 48,
                    attributes: standardAttrs,
                    indices: .uint32(payload.indices),
                    topology: .triangleList,
                    usage: meshSpec.usage == "dynamic" ? .dynamic : .static
                )
            }
            if let meshFactory, let loadElapsed {
                meshes[meshSpec.id] = try meshFactory(meshSpec, payload, loadElapsed, makeStandard)
            } else {
                meshes[meshSpec.id] = try makeStandard()
            }
            registeredMeshes += 1
            registeredMeshTriangles += payload.indices.count / 3
        }

        // Instance payloads
        var instancePayloads: [String: (instances: [Instance], dynamic: Bool, updateFraction: Double)] = [:]
        for igSpec in manifest.instances {
            let raw = try ManifestLoader.loadVerifiedData(from: assetDir, file: igSpec.binary_file, expectedSHA256: igSpec.sha256)
            let decoded = try ManifestLoader.decodeInstances(data: raw)
            var items: [Instance] = []
            items.reserveCapacity(decoded.count)
            for i in 0..<decoded.count {
                let slice = Array(decoded.transformCols[(i * 16)..<((i + 1) * 16)])
                items.append(Instance(transform: CameraReplay.mat4(slice), tint: decoded.tints[i]))
            }
            instancePayloads[igSpec.id] = (items, igSpec.dynamic, igSpec.update_fraction ?? 0.0)
        }

        // LOD configs
        var lodSpecsById: [String: SceneManifest.LODGroupSpec] = [:]
        for lod in manifest.lod_config {
            lodSpecsById[lod.id] = lod
        }

        // Nodes
        for nodeSpec in manifest.nodes {
            guard let mesh = meshes[nodeSpec.mesh_id], let mat = materials[nodeSpec.material_id] else {
                throw ManifestError.invalidBinary("unknown mesh or material for node \(nodeSpec.id)")
            }
            let node = try engine.makeNode(
                mesh: mesh,
                material: mat,
                transform: CameraReplay.mat4(nodeSpec.transform_cols)
            )
            if nodeSpec.tint != [1, 1, 1, 1] {
                try engine.setTint(CameraReplay.vec4(nodeSpec.tint), of: node)
            }
            if !nodeSpec.visible {
                try engine.setVisible(false, of: node)
            }
            if let casts = nodeSpec.casts_shadows ?? dir.casts_shadows {
                try engine.setCastsShadows(casts, of: node)
                if casts { registeredShadowCastingNodes += 1 }
            }
            var instances = 1
            if let igId = nodeSpec.instance_group_id {
                guard let ig = instancePayloads[igId] else {
                    throw ManifestError.invalidBinary("unknown instance group for node \(nodeSpec.id)")
                }
                try engine.setInstances(ig.instances, of: node)
                instances = ig.instances.count
                if ig.dynamic && ig.updateFraction > 0.0 {
                    let count = max(1, Int((Double(ig.instances.count) * ig.updateFraction).rounded()))
                    dynamicGroups.append((node: node, base: ig.instances, updateCount: min(count, ig.instances.count)))
                }
            }
            if let lodId = nodeSpec.lod_group_id, let lodSpec = lodSpecsById[lodId] {
                let levels: [LevelOfDetail] = lodSpec.levels.compactMap { lvl in
                    guard let m = meshes[lvl.mesh_id] else { return nil }
                    return LevelOfDetail(mesh: m, distance: lvl.distance)
                }
                try engine.setLevelsOfDetail(
                    levels,
                    cullDistance: lodSpec.cull_distance,
                    hysteresis: lodSpec.hysteresis,
                    of: node
                )
            }
            registeredNodes += 1
            #if targetEnvironment(simulator)
            if manifest.scene_id == "U08" && nodeSpec.id.hasPrefix("sample_") {
                pbrSamples.append((node, mat))
                if nodeSpec.id == "sample_1_1" { pbrReference = mat }
            }
            #endif
            if nodeSpec.visible && maskedMaterials.contains(nodeSpec.material_id) {
                registeredMaskedInstances += instances
            }
        }
    }

    @discardableResult
    func setDirectionalShadowsEnabled(_ enabled: Bool) throws -> UInt64 {
        guard var profile = directionalProfile else {
            throw ManifestError.invalidBinary("the workload has no directional shadow request")
        }
        if !enabled { profile.shadows.directionalMapSize = 0 }
        let revision = try engine.setRendererProfile(profile)
        profileRevision = revision
        return revision
    }

    #if targetEnvironment(simulator)
    /// Image-only control. Keep geometry and the floor while using one authored sample's
    /// parameters for every sphere.
    func setPBRControlEnabled(_ enabled: Bool) throws {
        guard let pbrReference, pbrSamples.count == 12 else {
            throw ManifestError.invalidBinary("the PBR image control requires 12 registered sample nodes")
        }
        for sample in pbrSamples {
            try engine.setMaterial(enabled ? pbrReference : sample.material, of: sample.node)
        }
    }
    #endif

    func update(elapsedSeconds: Double) throws {
        let pose = CameraReplay.evaluate(path: manifest.camera_path, timeSeconds: elapsedSeconds)
        try engine.lookAt(eye: pose.eye, target: pose.target, up: pose.up)

        // Update dynamic instance subset if S04
        if !dynamicGroups.isEmpty {
            let phase = Float(elapsedSeconds)
            for idx in dynamicGroups.indices {
                var updated = dynamicGroups[idx].base
                let limit = dynamicGroups[idx].updateCount
                for i in 0..<limit {
                    let dy = 0.25 * sin(phase * 2.5 + Float(i) * 0.1)
                    var mat = updated[i].transform
                    mat.columns.3.y += dy
                    updated[i].transform = mat
                }
                try engine.setInstances(updated, of: dynamicGroups[idx].node)
            }
        }
    }

    func setCheckpoint(_ index: Int) throws {
        guard index >= 0 && index < manifest.checkpoints.count else { return }
        let pose = CameraReplay.pose(from: manifest.checkpoints[index])
        try engine.lookAt(eye: pose.eye, target: pose.target, up: pose.up)
    }

    func applyInteractiveNudge(deltaYawRad: Float = 0.08) throws {
        // Move camera slightly along +X relative to current checkpoint/start to verify interactive frame update
        let pose = CameraReplay.evaluate(path: manifest.camera_path, timeSeconds: 0.0)
        let offset = SIMD3<Float>(sin(deltaYawRad) * 1.5, 0.15, (cos(deltaYawRad) - 1.0) * 1.5)
        try engine.lookAt(eye: pose.eye + offset, target: pose.target, up: pose.up)
    }
}

/// Colour conversions for manifest values.
enum ManifestColor {
    /// IEC 61966-2-1 sRGB -> linear, the piecewise curve of Unity's `Mathf.GammaToLinearSpace`
    /// (`Color.linear`) for values in [0, 1]. The manifest schema keeps light colours in [0, 1];
    /// Unity's handling of HDR colours above 1 is not mirrored.
    static func srgbToLinear(_ c: Float) -> Float {
        c <= 0.04045 ? c / 12.92 : powf((c + 0.055) / 1.055, 2.4)
    }

    static func srgbToLinear(_ rgb: [Float]) -> SIMD3<Float> {
        let c = CameraReplay.vec3(rgb)
        return SIMD3<Float>(srgbToLinear(c.x), srgbToLinear(c.y), srgbToLinear(c.z))
    }
}
