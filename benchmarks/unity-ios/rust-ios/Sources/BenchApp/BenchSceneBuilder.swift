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

    init(engine: Engine, manifest: SceneManifest, assetDir: URL) throws {
        self.engine = engine
        self.manifest = manifest
        try buildScene(assetDir: assetDir)
    }

    private func buildScene(assetDir: URL) throws {
        let rc = manifest.render_config
        try engine.setClearColor(CameraReplay.vec4(rc.clear_color))

        var features: RenderFeatures = []
        if rc.depth_prepass == true { features.insert(.depthPrepass) }
        if rc.occlusion_culling == true { features.insert(.occlusionCulling) }
        if rc.tiled_lighting == true { features.insert(.tiledLighting) }
        if rc.order_independent_transparency == true { features.insert(.orderIndependentTransparency) }
        requestedRenderFeatures = features
        if !features.isEmpty {
            try engine.setRenderFeatures(features)
        }

        // Lighting
        let dir = manifest.lighting.directional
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
        }

        // Materials
        var materials: [String: Material] = [:]
        for matSpec in manifest.materials {
            let color = CameraReplay.vec4(matSpec.base_color)
            let tex = matSpec.texture_id.flatMap { textures[$0] }
            var desc: MaterialDescriptor = switch matSpec.shader_model {
            case "unlit": .unlit(color: color, texture: tex)
            default: .lit(color: color, texture: tex)
            }
            desc.blend = switch matSpec.blend {
            case "alpha": .alpha
            case "premultiplied": .premultiplied
            case "additive": .additive
            default: .opaque
            }
            desc.cull = switch matSpec.cull {
            case "none": .none
            case "front": .front
            default: .back
            }
            desc.depthTest = matSpec.depth_test
            desc.depthWrite = matSpec.depth_write
            materials[matSpec.id] = try engine.makeMaterial(desc)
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
            let raw = try ManifestLoader.loadVerifiedData(from: assetDir, file: meshSpec.binary_file, expectedSHA256: meshSpec.sha256)
            let payload = try ManifestLoader.decodeMesh(data: raw)
            let usage: MeshUsage = meshSpec.usage == "dynamic" ? .dynamic : .static
            meshes[meshSpec.id] = try engine.makeMesh(
                vertexData: payload.vertexBytes,
                stride: 48,
                attributes: standardAttrs,
                indices: .uint32(payload.indices),
                topology: .triangleList,
                usage: usage
            )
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
            guard let mesh = meshes[nodeSpec.mesh_id], let mat = materials[nodeSpec.material_id] else { continue }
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
            if let igId = nodeSpec.instance_group_id, let ig = instancePayloads[igId] {
                try engine.setInstances(ig.instances, of: node)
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
        }
    }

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
