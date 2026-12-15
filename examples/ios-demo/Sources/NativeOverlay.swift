import Foundation
import Metal
import WGPU3DEngine

/// Native Metal work in every frame (experimental): at the end of the frame, a render pass of
/// the app's own draws a rainbow ring over the output in the bottom-right corner, with a pipeline
/// state the app built from its own MSL. Every call comes from the engine's render thread; the
/// main thread only reads the counters, so the state is behind a lock.
final class NativeOverlay: NativeMetalHooks, @unchecked Sendable {
    /// What the main thread may read.
    struct Snapshot: Sendable {
        var ready = 0
        var encoded = 0
        var dropped = 0
        var appleGPUFamily = 0
        var tileShaders = false
        var error: String?
    }

    private let lock = NSLock()
    private var snapshotValue = Snapshot()
    /// Built in `deviceReady`, used and replaced on the render thread only.
    private var pipeline: MTLRenderPipelineState?

    private static let segments = 48

    var snapshot: Snapshot {
        lock.withLock { snapshotValue }
    }

    func stages() -> NativeStages { .afterFrame }

    func deviceReady(_ info: NativeDeviceInfo) {
        var error: String?
        do {
            let library = try info.device.makeLibrary(source: Self.source, options: nil)
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.label = "native overlay"
            descriptor.vertexFunction = library.makeFunction(name: "overlay_vertex")
            descriptor.fragmentFunction = library.makeFunction(name: "overlay_fragment")
            descriptor.colorAttachments[0].pixelFormat = info.outputFormat
            pipeline = try info.device.makeRenderPipelineState(descriptor: descriptor)
        } catch let failure {
            pipeline = nil
            error = "\(failure)"
        }
        lock.withLock {
            snapshotValue.ready += 1
            snapshotValue.appleGPUFamily = info.appleGPUFamily
            snapshotValue.tileShaders = info.tileShaders
            snapshotValue.error = error
        }
    }

    func deviceLost() {
        pipeline = nil
    }

    func encode(_ frame: NativeFrameInfo, pass: NativePass) -> Bool {
        lock.withLock { snapshotValue.encoded += 1 }
        // Without a pipeline (it failed to build) the frame goes on without the overlay.
        guard let pipeline else { return true }
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = frame.output
        descriptor.colorAttachments[0].loadAction = .load
        descriptor.colorAttachments[0].storeAction = .store
        guard let encoder = pass.renderEncoder(descriptor: descriptor) else { return false }
        var parameters = SIMD4<Float>(
            frame.timeSeconds, Float(frame.width) / Float(max(frame.height, 1)), 0, 0)
        encoder.setRenderPipelineState(pipeline)
        encoder.setVertexBytes(&parameters, length: MemoryLayout<SIMD4<Float>>.size, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: Self.segments * 6)
        return true
    }

    func frameDropped() {
        lock.withLock { snapshotValue.dropped += 1 }
    }

    /// A ring of `segments` quads, generated from the vertex id: `p.x` is the time in seconds,
    /// `p.y` the output's aspect ratio (width / height).
    private static let source = """
        #include <metal_stdlib>
        using namespace metal;

        struct Out {
            float4 position [[position]];
            float4 color;
        };

        static float3 hue(float h) {
            float3 k = fract(float3(h) + float3(0.0, 2.0 / 3.0, 1.0 / 3.0));
            return clamp(abs(k * 6.0 - 3.0) - 1.0, 0.0, 1.0);
        }

        vertex Out overlay_vertex(uint vid [[vertex_id]], constant float4& p [[buffer(0)]]) {
            const float segments = \(segments).0;
            uint corner = vid % 6;
            float segment = float(vid / 6) + ((corner == 2 || corner == 3 || corner == 5) ? 1.0 : 0.0);
            bool outer = corner == 1 || corner == 4 || corner == 5;
            float angle = segment / segments * 2.0 * M_PI_F;
            float radius = (outer ? 1.0 : 0.72) + 0.08 * sin(angle * 6.0 + p.x * 3.0);
            float2 local = float2(cos(angle), sin(angle)) * radius * 0.12;
            float2 center = float2(1.0 - 0.17 / p.y, -0.8);
            Out out;
            out.position = float4(center.x + local.x / p.y, center.y + local.y, 0.0, 1.0);
            out.color = float4(hue(segment / segments + p.x * 0.2), 1.0);
            return out;
        }

        fragment float4 overlay_fragment(Out in [[stage_in]]) {
            return in.color;
        }
        """
}
