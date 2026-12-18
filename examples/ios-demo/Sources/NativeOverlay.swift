import Foundation
import Metal
import WGPU3DEngine

/// Native Metal work in every frame (experimental), with pipeline states the app built from its
/// own MSL:
///
/// - after the main pass, on GPUs with tile shaders (not the simulator), a render pass of the
///   app's own pixelates a disc of the scene: a tile kernel reads each 16 x 16 tile of the colour
///   attachment from tile memory (an implicit imageblock), averages it in threadgroup memory and
///   writes the average back, without a copy of the scene in a texture;
/// - at the end of the frame, a render pass draws a rainbow ring over the output in the
///   bottom-right corner.
///
/// Every call comes from the engine's render thread; the main thread only reads the counters,
/// so they are behind a lock.
final class NativeOverlay: NativeMetalHooks, @unchecked Sendable {
    /// What the main thread may read.
    struct Snapshot: Equatable, Encodable, Sendable {
        var ready = 0
        var encoded = 0
        /// Stages that ran the tile kernel.
        var tileEncoded = 0
        var dropped = 0
        var appleGPUFamily = 0
        var tileShaders = false
        var error: String?
        var width = 0
        var height = 0
        var sizeChanges = 0
    }

    private let fixedTime: Float?
    private let lock = NSLock()
    private var snapshotValue = Snapshot()
    /// Built in `deviceReady`, used and replaced on the render thread only.
    private var pipeline: MTLRenderPipelineState?
    /// The tile pipeline, on GPUs with tile shaders. Render thread only.
    private var mosaic: MTLRenderPipelineState?

    private static let segments = 48
    /// Tile size in pixels (each side), and the threadgroup memory of one tile: a float4 a pixel.
    private static let tile = 16
    private static let tileMemory = tile * tile * MemoryLayout<SIMD4<Float>>.size

    init(fixedTime: Float? = nil) {
        self.fixedTime = fixedTime
    }

    var snapshot: Snapshot {
        lock.withLock { snapshotValue }
    }

    /// Asked on the render thread, like every other call: the tile stage only once its pipeline
    /// exists (from the second frame on, since `deviceReady` comes with the first stage).
    func stages() -> NativeStages {
        mosaic == nil ? .afterFrame : [.afterMainPass, .afterFrame]
    }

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
            mosaic = nil
            if info.tileShaders {
                let tiles = try info.device.makeLibrary(source: Self.tileSource, options: nil)
                let tile = MTLTileRenderPipelineDescriptor()
                tile.label = "native mosaic"
                tile.tileFunction = tiles.makeFunction(name: "mosaic")!
                tile.colorAttachments[0].pixelFormat = info.sceneColorFormat
                tile.threadgroupSizeMatchesTileSize = true
                mosaic = try info.device.makeRenderPipelineState(
                    tileDescriptor: tile, options: [], reflection: nil)
            }
        } catch let failure {
            pipeline = nil
            mosaic = nil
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
        mosaic = nil
    }

    func encode(_ frame: NativeFrameInfo, pass: NativePass) -> Bool {
        if frame.stage == .afterMainPass {
            return encodeMosaic(frame, pass: pass)
        }
        lock.withLock {
            snapshotValue.encoded += 1
            if fixedTime != nil,
               frame.width != snapshotValue.width || frame.height != snapshotValue.height {
                snapshotValue.width = frame.width
                snapshotValue.height = frame.height
                snapshotValue.sizeChanges += 1
            }
        }
        // Without a pipeline (it failed to build) the frame goes on without the overlay.
        guard let pipeline else { return true }
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = frame.output
        descriptor.colorAttachments[0].loadAction = .load
        descriptor.colorAttachments[0].storeAction = .store
        guard let encoder = pass.renderEncoder(descriptor: descriptor) else { return false }
        var parameters = SIMD4<Float>(
            fixedTime ?? frame.timeSeconds, Float(frame.width) / Float(max(frame.height, 1)), 0, 0)
        encoder.setRenderPipelineState(pipeline)
        encoder.setVertexBytes(&parameters, length: MemoryLayout<SIMD4<Float>>.size, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: Self.segments * 6)
        return true
    }

    /// Pixelates a disc of the scene colour with the tile kernel.
    private func encodeMosaic(_ frame: NativeFrameInfo, pass: NativePass) -> Bool {
        guard let mosaic else { return true }
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = frame.sceneColor
        descriptor.colorAttachments[0].loadAction = .load
        descriptor.colorAttachments[0].storeAction = .store
        descriptor.tileWidth = Self.tile
        descriptor.tileHeight = Self.tile
        descriptor.threadgroupMemoryLength = Self.tileMemory
        guard let encoder = pass.renderEncoder(descriptor: descriptor) else { return false }
        let width = Float(frame.width)
        let height = Float(frame.height)
        let time = fixedTime ?? frame.timeSeconds
        var disc = SIMD4<Float>(
            width * (0.3 + 0.08 * sin(time * 0.6)), height * 0.45,
            0.2 * min(width, height), 0)
        encoder.setRenderPipelineState(mosaic)
        encoder.setTileBytes(&disc, length: MemoryLayout<SIMD4<Float>>.size, index: 0)
        encoder.setThreadgroupMemoryLength(Self.tileMemory, offset: 0, index: 0)
        encoder.dispatchThreadsPerTile(MTLSize(width: Self.tile, height: Self.tile, depth: 1))
        lock.withLock { snapshotValue.tileEncoded += 1 }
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

    /// The tile kernel: `p.xy` is the disc's centre in pixels, `p.z` its radius in pixels. A
    /// tile whose centre lies in the disc gets its average colour; the others are left as they
    /// are (the whole threadgroup returns together, before any barrier).
    private static let tileSource = """
        #include <metal_stdlib>
        using namespace metal;

        struct Pixel {
            half4 color [[color(0)]];
        };

        kernel void mosaic(imageblock<Pixel, imageblock_layout_implicit> pixels,
                           constant float4& p [[buffer(0)]],
                           threadgroup float4* sums [[threadgroup(0)]],
                           ushort2 lid [[thread_position_in_threadgroup]],
                           ushort2 size [[threads_per_threadgroup]],
                           uint2 tile [[threadgroup_position_in_grid]]) {
            float2 center = (float2(tile) + 0.5) * float2(size);
            if (distance(center, p.xy) > p.z) {
                return;
            }
            uint index = lid.y * size.x + lid.x;
            uint count = size.x * size.y;
            Pixel pixel = pixels.read(lid);
            sums[index] = float4(pixel.color);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint stride = count / 2; stride > 0; stride /= 2) {
                if (index < stride) { sums[index] += sums[index + stride]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            pixel.color = half4(sums[0] / float(count));
            pixels.write(pixel, lid);
        }
        """
}
