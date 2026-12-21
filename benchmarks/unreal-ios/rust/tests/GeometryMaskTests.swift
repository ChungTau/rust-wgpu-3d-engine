import Foundation

@main
struct GeometryMaskTests {
    static func main() throws {
        let base = ["--scene", "U03", "--density", "1x", "--profile", "forward", "--mode", "checkpoints"]
        let optIn = ["--coverage", "geometry-v2"]
        try check(!(try BenchmarkOptions(arguments: base)).capturesGeometryMask, "checkpoint opt-in changed")
        try check(!(try BenchmarkOptions(arguments: [])).capturesGeometryMask, "default replay opt-in changed")
        for pace in ["30", "60"] {
            let options = try BenchmarkOptions(arguments: base + optIn + ["--target-fps", pace])
            try check(options.capturesGeometryMask && options.profile.samples == 4, "valid opt-in rejected")
        }
        let invalid = [
            base + ["--coverage"], base + ["--coverage", "geometry-v1"], base + optIn + optIn,
            base + ["--covrage", "geometry-v2"], base + optIn + ["--footprint", "task-vm-v1"],
            base + optIn + ["--checkpoint", "CP02"], ["--scene", "U03", "--density", "1x"] + optIn,
            ["--scene", "U03", "--density", "1x", "--mode", "smoke"] + optIn,
            ["--scene", "U03", "--density", "1x", "--mode", "checkpoints", "--profile", "deferred"] + optIn,
            ["--scene", "U03", "--density", "ifc_v1", "--mode", "checkpoints"] + optIn,
            ["--scene", "U03", "--density", "dense", "--mode", "checkpoints"] + optIn,
            ["--scene", "U05", "--density", "1x", "--mode", "checkpoints"] + optIn,
        ]
        for args in invalid {
            try expectRefusal("launch arguments \(args)") { _ = try BenchmarkOptions(arguments: args) }
        }

        let checkpoints = (1...12).map { String(format: "CP%02d", $0) }
        let manifestHash = GeometryMaskCapture.manifestHash
        let replayHash = GeometryMaskCapture.replayHash
        try GeometryMaskCapture.validatePack(aligned: true, manifestHash: manifestHash,
                                             replayHash: replayHash, checkpoints: checkpoints)
        for (aligned, manifest, replay, cameras) in [(false, manifestHash, replayHash, checkpoints),
                                                     (true, "changed", replayHash, checkpoints),
                                                     (true, manifestHash, "changed", checkpoints),
                                                     (true, manifestHash, replayHash, Array(checkpoints.reversed()))] {
            try expectRefusal("modified pack") {
                try GeometryMaskCapture.validatePack(aligned: aligned, manifestHash: manifest,
                                                     replayHash: replay, checkpoints: cameras)
            }
        }

        let clear = SIMD4<Float>(0.045, 0.05, 0.065, 1)
        var mask = GeometryMaskCapture(checkpoint: "CP02", originalClear: clear, previousFrame: 50)
        try expectRefusal("empty evidence") { _ = try mask.report() }
        try expectRefusal("phase skipped") { try record(.black, frame: 51, in: &mask) }
        try expectRefusal("cross-checkpoint stale readback") { try record(.viewport, frame: 50, in: &mask) }
        try expectRefusal("wrong capture dimensions") { try record(.viewport, frame: 51, width: 1206, in: &mask) }
        try expectRefusal("wrong checkpoint filename") {
            try record(.viewport, frame: 51, file: "U03_1x_CP01.png", in: &mask)
        }
        try record(.viewport, frame: 51, in: &mask)
        try expectRefusal("duplicate readback") { try record(.black, frame: 51, in: &mask) }
        try record(.black, frame: 53, in: &mask)
        try record(.white, frame: 57, in: &mask)
        try expectRefusal("missing restore") { _ = try mask.report() }
        try record(.restored, frame: 61, in: &mask)
        try expectRefusal("second restore") { try record(.restored, frame: 62, in: &mask) }
        let report = try mask.report()
        let frames = report["frames"] as? [[String: Any]]
        let expected: [[Float]] = [[clear.x, clear.y, clear.z], [0, 0, 0], [1, 1, 1], [clear.x, clear.y, clear.z]]
        try check(report["protocol"] as? String == "geometry-v2" && report["checkpoint"] as? String == "CP02"
                   && frames?.compactMap { $0["role"] as? String } == ["viewport", "black", "white", "restored"]
                   && frames?.compactMap { $0["clear_rgb"] as? [Float] } == expected
                   && frames?.compactMap { $0["frame_index"] as? UInt64 } == [51, 53, 57, 61]
                   && frames?.allSatisfy { $0["applied"] as? Bool == true } == true,
                  "geometry-v2 report did not preserve the fixed sequence and acknowledged frame indices")
        print("30 geometry-v2 argument, pack, and readback evidence cases passed")
        try checkIFCMeshLayout()
    }

    private static func checkIFCMeshLayout() throws {
        let base = ["--scene", "U03", "--density", "ifc_v1", "--mode", "checkpoints"]
        let flag = IFCMeshLayout.argument
        let packed = [flag, "static-unlit"]
        try check((try BenchmarkOptions(arguments: base)).ifcMeshLayout == nil, "ordinary IFC changed")
        for profile in ["forward", "deferred"] {
            for layout in [IFCMeshLayout.standard, .staticUnlit] {
                let options = try BenchmarkOptions(arguments: base + ["--profile", profile, flag, layout.rawValue])
                try check(options.ifcMeshLayout == layout, "valid local layout rejected")
            }
        }
        let invalid = [
            base + [flag], base + [flag, "packed"], base + packed + packed,
            base + packed + ["--target-fps", "30"], base + packed + ["--footprint", "task-vm-v1"],
            base + packed + ["--coverage", "geometry-v2"], packed,
            ["--scene", "U03", "--density", "ifc_v1"] + packed,
            ["--scene", "U03", "--density", "ifc_v1", "--mode", "smoke"] + packed,
            ["--scene", "U03", "--density", "1x", "--mode", "checkpoints"] + packed,
            ["--scene", "U05", "--density", "ifc_v1", "--mode", "checkpoints"] + packed,
        ]
        for args in invalid {
            try expectRefusal("IFC layout launch arguments \(args)") { _ = try BenchmarkOptions(arguments: args) }
        }

        let checkpoints = ["CP01", "CP02", "CP03"]
        try IFCMeshLayout.validatePack(aligned: true, targetFPS: 60, checkpoints: checkpoints)
        for (aligned, fps, ids) in [(false, 60, checkpoints), (true, 30, checkpoints),
                                    (true, 60, Array(checkpoints.dropLast())), (true, 60, checkpoints.reversed().map { $0 })] {
            try expectRefusal("unsupported IFC pack") {
                try IFCMeshLayout.validatePack(aligned: aligned, targetFPS: fps, checkpoints: ids)
            }
        }

        try checkIFCMeshCreation()
        print("IFC mesh layout argument, routing, fallback, and accounting cases passed")
    }

    private static func checkIFCMeshCreation() throws {
        let payload = DecodedMeshPayload(vertexBytes: Data(count: 144), indices: [2, 0, 1], vertexCount: 3)
        let manifest = try ifcManifest()
        let spec = manifest.meshes[0]
        let standard: () throws -> String = { "ordinary" }
        let compact: () throws -> (mesh: String, vertexStride: Int) = { ("packed", 20) }

        let control = try IFCMeshLayout.standard.createMesh(
            spec: spec, payload: payload, manifest: manifest, loaderNS: 17, standard: standard, staticUnlit: compact
        )
        let packed = try IFCMeshLayout.staticUnlit.createMesh(
            spec: spec, payload: payload, manifest: manifest, loaderNS: 19, standard: standard, staticUnlit: compact
        )
        try check(control.mesh == "ordinary" && control.observation.stride == 48 && control.observation.fallback == nil,
                  "standard control used the compact path")
        let report = IFCMeshLayout.staticUnlit.report(
            meshes: [packed.observation], sceneBuildNS: 41, sceneToFirstHostPresentNS: 67
        )
        try check(packed.mesh == "packed" && packed.observation.stride == 20
                    && packed.observation.indexBytes == 12 && packed.observation.fallback == nil
                    && report["logical_submitted_bytes"] as? Int == 72 && report["decoded_vertex_bytes"] as? Int == 144
                    && report["read_verify_decode_ns"] as? UInt64 == 19 && report["scene_build_ns"] as? UInt64 == 41
                    && report["scene_ready_to_first_host_present_ns"] as? UInt64 == 67,
                  "reported accounting ignored the returned stride or clock scopes")

        let fallbacks: [(String, String, [String: Any])] = [
            ("mesh_usage", "mesh", ["usage": "dynamic"]),
            ("lod_level", "manifest", ["lod_config": [["id": "test_lod", "hysteresis": 0,
                                                        "levels": [["mesh_id": "mesh", "distance": 10]]]]]),
            ("mesh_node_count", "manifest", ["nodes": []]),
            ("instancing", "node", ["instance_group_id": "instanced"]),
            ("node_lod", "node", ["lod_group_id": "test_lod"]),
            ("shadow_casting", "node", ["casts_shadows": true]),
            ("material_reference", "node", ["material_id": "different"]),
            ("material_mode", "material", ["shader_model": "lambert"]),
            ("material_mode", "material", ["blend": "alpha"]),
            ("material_texture", "material", ["texture_id": "authored"]),
        ]
        for (reason, section, edit) in fallbacks {
            let fixture = try ifcManifest(section: section, edit: edit)
            let result = try IFCMeshLayout.staticUnlit.createMesh(
                spec: fixture.meshes[0], payload: payload, manifest: fixture, loaderNS: 19,
                standard: standard, staticUnlit: { throw BenchmarkFailure("fallback entered the packed API") }
            )
            try check(result.mesh == "ordinary" && result.observation.stride == 48 && result.observation.fallback == reason,
                      "incorrect fallback for \(section) \(edit)")
        }
        let wrongCounts = DecodedMeshPayload(vertexBytes: payload.vertexBytes, indices: [0, 2], vertexCount: 3)
        try expectRefusal("mismatched decoded counts") {
            _ = try IFCMeshLayout.staticUnlit.createMesh(
                spec: spec, payload: wrongCounts, manifest: manifest, loaderNS: 0, standard: standard, staticUnlit: compact
            )
        }
        try expectRefusal("eligible mesh refused by production API") {
            _ = try IFCMeshLayout.staticUnlit.createMesh(
                spec: spec, payload: payload, manifest: manifest, loaderNS: 0, standard: standard,
                staticUnlit: { throw BenchmarkFailure("synthetic API refusal") }
            )
        }
    }

    private static func ifcManifest(section: String = "", edit: [String: Any] = [:]) throws -> SceneManifest {
        var mesh: [String: Any] = ["id": "mesh", "vertex_count": 3, "index_count": 3, "triangle_count": 1,
                                   "usage": "static", "binary_file": "mesh.w3db", "sha256": "original"]
        var node: [String: Any] = ["id": "node", "mesh_id": "mesh", "material_id": "surface", "visible": true,
                                  "transform_cols": [], "tint": [1, 1, 1, 1]]
        var material: [String: Any] = ["id": "surface", "shader_model": "unlit", "blend": "opaque", "cull": "back",
                                      "base_color": [1, 1, 1, 1], "depth_test": true, "depth_write": true]
        if section == "mesh" { mesh.merge(edit) { _, replacement in replacement } }
        if section == "node" { node.merge(edit) { _, replacement in replacement } }
        if section == "material" { material.merge(edit) { _, replacement in replacement } }
        var values: [String: Any] = [
            "schema_version": "1.0.0", "scene_id": "U03", "scene_version": "1", "density_label": "ifc_v1", "seed": 0,
            "render_config": ["initialize_renderer": true, "orientation": "portrait", "render_scale": 1, "msaa": 4,
                              "color_space": "srgb_target_linear_math", "hdr": false, "dynamic_resolution": false,
                              "target_fps": 60, "clear_color": [0, 0, 0, 1], "duration_s": 30],
            "lighting": ["directional": ["direction": [0, 0, 1], "color": [1, 1, 1], "intensity": 0],
                         "ambient": ["color": [1, 1, 1], "intensity": 0], "local_lights": []],
            "textures": [], "materials": [material], "meshes": [mesh], "nodes": [node], "instances": [],
            "camera_path": ["fov_y_deg": 45, "near": 1, "far": 100, "loop_duration_s": 30, "keyframes": []],
            "checkpoints": [], "lod_config": [], "asset_hashes": ["manifest_content_sha256": "", "payloads": [:]],
        ]
        if section == "manifest" { values.merge(edit) { _, replacement in replacement } }
        return try JSONDecoder().decode(SceneManifest.self, from: JSONSerialization.data(withJSONObject: values))
    }

    private static func record(_ role: GeometryMaskCapture.Role, frame: UInt64, width: Int = 1208,
                               file: String? = nil, in mask: inout GeometryMaskCapture) throws {
        try mask.record(role, file: file ?? role.filename(checkpoint: mask.checkpoint),
                        sha256: String(repeating: "a", count: 64), width: width, height: 2624, frameIndex: frame)
    }

    private static func check(_ condition: Bool, _ message: String) throws {
        guard condition else { throw BenchmarkFailure(message) }
    }

    private static func expectRefusal(_ message: String, _ body: () throws -> Void) throws {
        do { try body() }
        catch is BenchmarkFailure { return }
        throw BenchmarkFailure("Expected refusal for \(message)")
    }
}
