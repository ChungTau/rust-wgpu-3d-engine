import Foundation
import simd
import WGPU3DEngine

/// Large texture uploads for device checks of the host's lifecycle guarantees (launch
/// arguments `--stress-textures N`, `--stress-reupload`, `--release-cpu-copies`):
///
/// - N textures of 4096 x 4096 RGBA8 (64 MiB each) on small quads, added at launch. With
///   `--release-cpu-copies` and N >= 5, backgrounding the app during its first frames drops
///   frames with more than 256 MiB of deferred writes, which must all draw on return.
/// - With `--stress-reupload`, one more such texture is replaced every second, so that a
///   close (resign, background) often lands while a large upload is in its frame section.
/// - To compare peak uploads with and without a budget, run multiple launch textures with
///   and without `--upload-budget-mib 16`. Each texture exceeds that budget and can go
///   through in one frame. Use `--stress-no-mipmaps` to measure base-level uploads.
///   Read `renderStats.uploadPeakKiB` in the periodic diagnostics.
@MainActor
final class StressUploads {
    static let side = 4096
    private let engine: Engine
    private let textureOptions: TextureOptions
    private let quad: Mesh
    private var reupload: (texture: Texture, material: Material, node: Node)?
    private var timer: Timer?
    private(set) var replaced = 0

    init(engine: Engine, textures: Int, reupload: Bool, mipmaps: Bool) throws {
        self.engine = engine
        textureOptions = TextureOptions(mipmaps: mipmaps)
        quad = try engine.makeMesh(.quad(width: 0.3, height: 0.3))
        for i in 0..<textures {
            let x = Float(i % 8) * 0.35 - 1.2
            let y = 2.2 + Float(i / 8) * 0.35
            _ = try place(seed: UInt8(i), at: [x, y, -2.5])
        }
        if reupload {
            self.reupload = try place(seed: 200, at: [1.6, 2.2, -2.5])
            timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
                MainActor.assumeIsolated { self?.replace() }
            }
        }
    }

    func stop() {
        timer?.invalidate()
        timer = nil
    }

    private func place(seed: UInt8, at position: SIMD3<Float>) throws
        -> (texture: Texture, material: Material, node: Node)
    {
        let texture = try engine.makeTexture(rgba8: Self.pixels(seed: seed),
                                             width: Self.side, height: Self.side,
                                             options: textureOptions)
        let material = try engine.makeMaterial(.unlit(color: .one, texture: texture))
        var transform = matrix_identity_float4x4
        transform.columns.3 = SIMD4(position, 1)
        let node = try engine.makeNode(mesh: quad, material: material, transform: transform)
        return (texture, material, node)
    }

    /// A new texture, material and node in place of the last ones.
    private func replace() {
        guard let old = reupload else { return }
        do {
            replaced += 1
            let new = try place(seed: UInt8(truncatingIfNeeded: 200 + replaced),
                                at: [1.6, 2.2, -2.5])
            try engine.destroy(old.node)
            try engine.destroy(old.material)
            try engine.destroy(old.texture)
            reupload = new
        } catch {
            stop()
        }
    }

    /// Horizontal bands whose colour depends on `seed`, built row by row (memcpy speed even in a
    /// Debug build, so the main thread keeps ticking).
    static func pixels(seed: UInt8) -> Data {
        var data = Data(capacity: side * side * 4)
        for band in 0..<(side / 256) {
            let b = UInt8(truncatingIfNeeded: band)
            let pixel: [UInt8] = [seed &* 37 &+ b &* 16, seed &* 91, b &* 23, 255]
            var row = Data(count: side * 4)
            row.withUnsafeMutableBytes { raw in
                for x in 0..<side {
                    raw[x * 4] = pixel[0]
                    raw[x * 4 + 1] = pixel[1]
                    raw[x * 4 + 2] = pixel[2]
                    raw[x * 4 + 3] = pixel[3]
                }
            }
            for _ in 0..<256 {
                data.append(row)
            }
        }
        return data
    }
}
