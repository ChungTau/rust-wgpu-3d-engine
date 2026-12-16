import Foundation
import simd

struct CameraPose: Sendable {
    let eye: SIMD3<Float>
    let target: SIMD3<Float>
    let up: SIMD3<Float>
}

enum CameraReplay {
    static func smoothstep(_ t: Double) -> Double {
        let clamped = min(1.0, max(0.0, t))
        return clamped * clamped * (3.0 - 2.0 * clamped)
    }

    static func evaluate(path: SceneManifest.CameraPathSpec, timeSeconds: Double) -> CameraPose {
        let kfs = path.keyframes
        guard !kfs.isEmpty else {
            return CameraPose(eye: [0, 3, 10], target: [0, 0.5, 0], up: [0, 1, 0])
        }
        if kfs.count == 1 || path.loop_duration_s <= 0 {
            return pose(from: kfs[0])
        }
        let t = fmod(max(0.0, timeSeconds), path.loop_duration_s)
        if t <= kfs[0].t {
            return pose(from: kfs[0])
        }
        for idx in 0..<(kfs.count - 1) {
            let a = kfs[idx]
            let b = kfs[idx + 1]
            if a.t <= t && t <= b.t {
                let span = b.t - a.t
                let alpha = Float(span > 1e-9 ? smoothstep((t - a.t) / span) : 0.0)
                let eye = simd_mix(vec3(a.eye), vec3(b.eye), SIMD3<Float>(repeating: alpha))
                let target = simd_mix(vec3(a.target), vec3(b.target), SIMD3<Float>(repeating: alpha))
                let upRaw = simd_mix(vec3(a.up), vec3(b.up), SIMD3<Float>(repeating: alpha))
                let len = simd_length(upRaw)
                let up = len > 1e-6 ? (upRaw / len) : SIMD3<Float>(0, 1, 0)
                return CameraPose(eye: eye, target: target, up: up)
            }
        }
        return pose(from: kfs[kfs.count - 1])
    }

    static func pose(from kf: SceneManifest.Keyframe) -> CameraPose {
        CameraPose(eye: vec3(kf.eye), target: vec3(kf.target), up: vec3(kf.up))
    }

    static func pose(from cp: SceneManifest.Checkpoint) -> CameraPose {
        CameraPose(eye: vec3(cp.eye), target: vec3(cp.target), up: vec3(cp.up))
    }

    static func vec3(_ arr: [Float]) -> SIMD3<Float> {
        guard arr.count >= 3 else { return .zero }
        return SIMD3<Float>(arr[0], arr[1], arr[2])
    }

    static func vec4(_ arr: [Float]) -> SIMD4<Float> {
        guard arr.count >= 4 else { return .one }
        return SIMD4<Float>(arr[0], arr[1], arr[2], arr[3])
    }

    static func mat4(_ cols: [Float]) -> simd_float4x4 {
        guard cols.count >= 16 else { return matrix_identity_float4x4 }
        return simd_float4x4(
            SIMD4<Float>(cols[0], cols[1], cols[2], cols[3]),
            SIMD4<Float>(cols[4], cols[5], cols[6], cols[7]),
            SIMD4<Float>(cols[8], cols[9], cols[10], cols[11]),
            SIMD4<Float>(cols[12], cols[13], cols[14], cols[15])
        )
    }
}
