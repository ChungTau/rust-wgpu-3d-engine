import Foundation

/// Standalone schema checks. The simulator smoke exercises refusals through the packaged app.
@main
struct MaterialRulesTests {
    static func main() throws {
        for model in ["unlit", "lambert"] {
            for blend in ["opaque", "alpha", "additive", "premultiplied"] {
                let material = try fixture(model: model, blend: blend)
                let state = try material.validatedState()
                try check(state.blend.rawValue == blend && material.alpha_cutoff == nil
                          && material.metallic == nil && material.roughness == nil,
                          "old material fields changed")
                switch (model, state.shading) {
                case ("unlit", .unlit), ("lambert", .lambert): break
                default: throw BenchmarkFailure("legacy shader changed for \(model)")
                }
            }
        }

        let mask = try fixture(model: "lambert", blend: "mask", extra: ["alpha_cutoff": 0.5])
        guard case let .mask(cutoff) = try mask.validatedState().shading, cutoff == 0.5 else {
            throw BenchmarkFailure("Lambert cutout did not preserve its alpha cutoff")
        }
        let pbr = try fixture(model: "pbr", blend: "mask",
                              extra: ["alpha_cutoff": 0.5, "metallic": 0.75, "roughness": 0.28])
        guard case let .pbr(metallic, roughness, cutoff) = try pbr.validatedState().shading,
              metallic == 0.75, roughness == 0.28, cutoff == 0.5 else {
            throw BenchmarkFailure("PBR cutout did not preserve typed factors")
        }

        let invalid: [(String, String, [String: Any])] = [
            ("unlit", "mask", ["alpha_cutoff": 0.5]),
            ("lambert", "mask", [:]),
            ("lambert", "mask", ["alpha_cutoff": 0]),
            ("lambert", "mask", ["alpha_cutoff": 1.1]),
            ("lambert", "opaque", ["alpha_cutoff": 0.5]),
            ("lambert", "opaque", ["metallic": 0.5]),
            ("pbr", "opaque", ["metallic": 0.5]),
            ("pbr", "opaque", ["metallic": 2, "roughness": 0.5]),
            ("pbr", "opaque", ["metallic": 0.5, "roughness": -0.1]),
            ("unlit", "unknown", [:]),
            ("unknown", "opaque", [:]),
            ("lambert", "opaque", ["cull": "unknown"]),
        ]
        for (model, blend, extra) in invalid {
            let material = try fixture(model: model, blend: blend, extra: extra)
            do {
                _ = try material.validatedState()
                throw BenchmarkFailure("invalid \(model)/\(blend) accepted with \(extra)")
            } catch ManifestError.invalidMaterial {
                continue
            }
        }

        let future = try fixture(model: "test_shader", blend: "opaque")
        let premultiplied = try fixture(model: "lambert", blend: "premultiplied")
        try check(BenchmarkPack.unavailableFeatures(required: ["pbr", "alpha_mask", "directional_shadows"],
                                                     materials: [mask, pbr]).isEmpty,
                  "the implemented features were reported as unsupported")
        try check(BenchmarkPack.unavailableFeatures(required: ["test_feature"],
                                                     materials: [future, premultiplied])
                  == ["premultiplied", "test_feature", "test_shader"],
                  "unavailable shaders or Unreal opacity modes fell back")
        print("24 material schema and compatibility cases passed")
    }

    private static func fixture(model: String, blend: String,
                                extra: [String: Any] = [:]) throws -> SceneManifest.MaterialSpec {
        var values: [String: Any] = [
            "id": "fixture", "shader_model": model, "blend": blend, "cull": "none",
            "base_color": [1.0, 0.5, 0.25, 1.0], "depth_test": true, "depth_write": true,
        ]
        values.merge(extra) { _, value in value }
        let data = try JSONSerialization.data(withJSONObject: values)
        return try JSONDecoder().decode(SceneManifest.MaterialSpec.self, from: data)
    }

    private static func check(_ condition: Bool, _ message: String) throws {
        guard condition else { throw BenchmarkFailure(message) }
    }
}
