import CryptoKit
import Foundation
import simd

struct SceneManifest: Decodable, Sendable {
    struct RenderConfig: Decodable, Sendable {
        let initialize_renderer: Bool
        let orientation: String
        let render_scale: Float
        let msaa: Int
        let color_space: String
        let hdr: Bool
        let dynamic_resolution: Bool
        let target_fps: Int
        let clear_color: [Float]
        let duration_s: Double
        let depth_prepass: Bool?
        let occlusion_culling: Bool?
        let tiled_lighting: Bool?
        let order_independent_transparency: Bool?
    }

    struct DirectionalLightSpec: Decodable, Sendable {
        let direction: [Float]
        let color: [Float]
        let intensity: Float
        let casts_shadows: Bool?
    }

    struct AmbientLightSpec: Decodable, Sendable {
        let color: [Float]
        let intensity: Float
    }

    struct LocalLightSpec: Decodable, Sendable {
        let id: String
        let kind: String
        let position: [Float]
        let direction: [Float]?
        let color: [Float]
        let intensity: Float
        let range: Float
        let inner_angle_rad: Float?
        let outer_angle_rad: Float?
    }

    struct LightingSpec: Decodable, Sendable {
        let directional: DirectionalLightSpec
        let ambient: AmbientLightSpec
        let local_lights: [LocalLightSpec]
    }

    struct TextureSpec: Decodable, Sendable {
        let id: String
        let width: Int
        let height: Int
        let srgb: Bool
        let mipmaps: Bool
        let filter: String
        let address_mode: String
        let binary_file: String
        let sha256: String
    }

    struct MaterialSpec: Decodable, Sendable {
        enum Model: String { case unlit, lambert, pbr }
        enum Blend: String { case opaque, mask, alpha, premultiplied, additive }
        enum Cull: String { case none, back, front }

        enum Shading {
            case unlit
            case lambert
            case mask(cutoff: Float)
            case pbr(metallic: Float, roughness: Float, cutoff: Float?)
        }

        struct State {
            let shading: Shading
            let blend: Blend
            let cull: Cull
        }

        let id: String
        let shader_model: String
        let base_color: [Float]
        let texture_id: String?
        let blend: String
        let cull: String
        let depth_test: Bool
        let depth_write: Bool
        let alpha_cutoff: Float?
        let metallic: Float?
        let roughness: Float?

        func validatedState() throws -> State {
            guard let model = Model(rawValue: shader_model), let blend = Blend(rawValue: self.blend),
                  let cull = Cull(rawValue: self.cull), base_color.count == 4,
                  base_color.allSatisfy({ $0.isFinite })
            else { throw ManifestError.invalidMaterial(id, "unknown mode or invalid base colour") }

            if blend == .mask {
                guard model != .unlit, let alpha_cutoff, alpha_cutoff > 0, alpha_cutoff <= 1 else {
                    throw ManifestError.invalidMaterial(id, "alpha mask requires Lambert or PBR and a cutoff in (0, 1]")
                }
            } else if alpha_cutoff != nil {
                throw ManifestError.invalidMaterial(id, "alpha cutoff requires mask blending")
            }

            let shading: Shading
            switch model {
            case .pbr:
                guard let metallic, let roughness, (0...1).contains(metallic), (0...1).contains(roughness) else {
                    throw ManifestError.invalidMaterial(id, "PBR requires metallic and roughness in [0, 1]")
                }
                shading = .pbr(metallic: metallic, roughness: roughness, cutoff: alpha_cutoff)
            case .unlit, .lambert:
                guard metallic == nil, roughness == nil else {
                    throw ManifestError.invalidMaterial(id, "metallic and roughness require PBR")
                }
                if let alpha_cutoff {
                    shading = .mask(cutoff: alpha_cutoff)
                } else {
                    shading = model == .unlit ? .unlit : .lambert
                }
            }
            return State(shading: shading, blend: blend, cull: cull)
        }
    }

    struct MeshSpec: Decodable, Sendable {
        let id: String
        let vertex_count: Int
        let index_count: Int
        let triangle_count: Int
        let usage: String
        let binary_file: String
        let sha256: String
    }

    struct NodeSpec: Decodable, Sendable {
        let id: String
        let mesh_id: String
        let material_id: String
        let transform_cols: [Float]
        let tint: [Float]
        let visible: Bool
        let instance_group_id: String?
        let lod_group_id: String?
        let casts_shadows: Bool?
    }

    struct InstanceGroupSpec: Decodable, Sendable {
        let id: String
        let count: Int
        let dynamic: Bool
        let update_fraction: Double?
        let binary_file: String
        let sha256: String
    }

    struct Keyframe: Decodable, Sendable {
        let t: Double
        let eye: [Float]
        let target: [Float]
        let up: [Float]
    }

    struct CameraPathSpec: Decodable, Sendable {
        let fov_y_deg: Float
        let near: Float
        let far: Float
        let loop_duration_s: Double
        let keyframes: [Keyframe]
    }

    struct Checkpoint: Decodable, Sendable {
        let id: String
        let label: String
        let t: Double
        let eye: [Float]
        let target: [Float]
        let up: [Float]
    }

    struct LODLevelSpec: Decodable, Sendable {
        let mesh_id: String
        let distance: Float
    }

    struct LODGroupSpec: Decodable, Sendable {
        let id: String
        let hysteresis: Float
        let cull_distance: Float?
        let levels: [LODLevelSpec]
    }

    struct AssetHashes: Decodable, Sendable {
        let manifest_content_sha256: String
        let payloads: [String: String]
    }

    let schema_version: String
    let scene_id: String
    let scene_version: String
    let density_label: String
    let seed: UInt64
    let render_config: RenderConfig
    let lighting: LightingSpec
    let textures: [TextureSpec]
    let materials: [MaterialSpec]
    let meshes: [MeshSpec]
    let nodes: [NodeSpec]
    let instances: [InstanceGroupSpec]
    let camera_path: CameraPathSpec
    let checkpoints: [Checkpoint]
    let lod_config: [LODGroupSpec]
    let asset_hashes: AssetHashes
}

enum ManifestError: LocalizedError, CustomStringConvertible {
    case missingManifest(String)
    case hashMismatch(file: String, expected: String, actual: String)
    case invalidBinary(String)
    case invalidMaterial(String, String)

    var errorDescription: String? { description }

    var description: String {
        switch self {
        case let .missingManifest(msg): return "Missing manifest: \(msg)"
        case let .hashMismatch(file, exp, act): return "SHA-256 mismatch for \(file): \(act) != \(exp)"
        case let .invalidBinary(msg): return "Invalid binary payload: \(msg)"
        case let .invalidMaterial(id, msg): return "Invalid material \(id): \(msg)"
        }
    }
}

struct DecodedMeshPayload {
    let vertexBytes: Data
    let indices: [UInt32]
    let vertexCount: Int
}

struct DecodedTexturePayload {
    let width: Int
    let height: Int
    let rgbaBytes: Data
    let srgb: Bool
}

struct DecodedInstancePayload {
    let transformCols: [Float] // 16 floats per instance
    let tints: [SIMD4<Float>]
    let count: Int
}

enum ManifestLoader {
    static func directoryURL(scene: String, density: String) throws -> URL {
        let key = "\(scene)_\(density)"
        guard let root = Bundle.main.url(forResource: "GeneratedAssets", withExtension: nil) else {
            throw ManifestError.missingManifest("GeneratedAssets folder missing from app bundle")
        }
        let dir = root.appendingPathComponent(key, isDirectory: true)
        guard FileManager.default.fileExists(atPath: dir.appendingPathComponent("manifest.json").path) else {
            throw ManifestError.missingManifest("manifest.json not found for \(key)")
        }
        return dir
    }

    static func loadManifest(from dir: URL) throws -> SceneManifest {
        let data = try Data(contentsOf: dir.appendingPathComponent("manifest.json"))
        return try JSONDecoder().decode(SceneManifest.self, from: data)
    }

    static func loadVerifiedData(from dir: URL, file: String, expectedSHA256: String) throws -> Data {
        let data = try Data(contentsOf: dir.appendingPathComponent(file))
        let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        guard digest == expectedSHA256 else {
            throw ManifestError.hashMismatch(file: file, expected: expectedSHA256, actual: digest)
        }
        return data
    }

    static func decodeMesh(data: Data) throws -> DecodedMeshPayload {
        guard data.count >= 32 else { throw ManifestError.invalidBinary("mesh too short") }
        let magic = String(decoding: data[0..<4], as: UTF8.self)
        guard magic == "W3DB" else { throw ManifestError.invalidBinary("bad magic \(magic)") }
        let kind = readUInt32(data, offset: 8)
        guard kind == 1 else { throw ManifestError.invalidBinary("expected kind 1, got \(kind)") }
        let vcount = Int(readUInt32(data, offset: 16))
        let icount = Int(readUInt32(data, offset: 20))
        let stride = Int(readUInt32(data, offset: 24))
        guard stride == 48, data.count == 32 + vcount * 48 + icount * 4 else {
            throw ManifestError.invalidBinary("mesh size mismatch")
        }
        let vertexBytes = data.subdata(in: 32..<(32 + vcount * 48))
        var indices = [UInt32](repeating: 0, count: icount)
        if icount > 0 {
            data.withUnsafeBytes { raw in
                let base = raw.baseAddress!.advanced(by: 32 + vcount * 48)
                indices.withUnsafeMutableBytes { dst in
                    dst.copyMemory(from: UnsafeRawBufferPointer(start: base, count: icount * 4))
                }
            }
        }
        return DecodedMeshPayload(vertexBytes: vertexBytes, indices: indices, vertexCount: vcount)
    }

    static func decodeTexture(data: Data) throws -> DecodedTexturePayload {
        guard data.count >= 32 else { throw ManifestError.invalidBinary("texture too short") }
        let kind = readUInt32(data, offset: 8)
        guard kind == 2 else { throw ManifestError.invalidBinary("expected kind 2, got \(kind)") }
        let width = Int(readUInt32(data, offset: 16))
        let height = Int(readUInt32(data, offset: 20))
        let flags = readUInt32(data, offset: 24)
        let byteCount = Int(readUInt32(data, offset: 28))
        guard data.count == 32 + byteCount, byteCount == width * height * 4 else {
            throw ManifestError.invalidBinary("texture byte size mismatch")
        }
        let rgba = data.subdata(in: 32..<(32 + byteCount))
        return DecodedTexturePayload(width: width, height: height, rgbaBytes: rgba, srgb: (flags & 1) != 0)
    }

    static func decodeInstances(data: Data) throws -> DecodedInstancePayload {
        guard data.count >= 32 else { throw ManifestError.invalidBinary("instances too short") }
        let kind = readUInt32(data, offset: 8)
        guard kind == 3 else { throw ManifestError.invalidBinary("expected kind 3, got \(kind)") }
        let count = Int(readUInt32(data, offset: 16))
        let stride = Int(readUInt32(data, offset: 20))
        guard stride == 80, data.count == 32 + count * 80 else {
            throw ManifestError.invalidBinary("instances size mismatch")
        }
        var transforms = [Float](repeating: 0, count: count * 16)
        var tints = [SIMD4<Float>](repeating: .one, count: count)
        data.withUnsafeBytes { raw in
            let floats = raw.baseAddress!.advanced(by: 32).assumingMemoryBound(to: Float.self)
            for i in 0..<count {
                let src = i * 20
                let dst = i * 16
                for k in 0..<16 {
                    transforms[dst + k] = floats[src + k]
                }
                tints[i] = SIMD4<Float>(floats[src + 16], floats[src + 17], floats[src + 18], floats[src + 19])
            }
        }
        return DecodedInstancePayload(transformCols: transforms, tints: tints, count: count)
    }

    private static func readUInt32(_ data: Data, offset: Int) -> UInt32 {
        data.withUnsafeBytes { raw in
            raw.loadUnaligned(fromByteOffset: offset, as: UInt32.self)
        }
    }
}
