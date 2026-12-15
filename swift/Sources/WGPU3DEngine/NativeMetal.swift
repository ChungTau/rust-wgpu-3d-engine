import Metal
import simd
import WGPU3DEngineFFI

/// Experimental: a point in a frame where native Metal work runs.
public enum NativeStage: UInt32, Sendable {
    /// Before the main pass. The scene colour texture's contents are undefined.
    case beforeMainPass = 1
    /// After the main pass and its MSAA resolve: the scene colour texture holds the scene.
    case afterMainPass = 2
    /// At the end of the frame, after everything else.
    case afterFrame = 4
}

/// Experimental: a set of ``NativeStage``s.
public struct NativeStages: OptionSet, Sendable {
    public let rawValue: UInt32

    public init(rawValue: UInt32) {
        self.rawValue = rawValue
    }

    public static let beforeMainPass = NativeStages(rawValue: NativeStage.beforeMainPass.rawValue)
    public static let afterMainPass = NativeStages(rawValue: NativeStage.afterMainPass.rawValue)
    public static let afterFrame = NativeStages(rawValue: NativeStage.afterFrame.rawValue)
    public static let all: NativeStages = [.beforeMainPass, .afterMainPass, .afterFrame]
}

/// Experimental: the Metal device, as ``NativeMetalHooks/deviceReady(_:)`` sees it.
public struct NativeDeviceInfo {
    /// The device. Keep only objects created on it.
    public let device: MTLDevice
    /// The pixel format of ``NativeFrameInfo/sceneColor``.
    public let sceneColorFormat: MTLPixelFormat
    /// The pixel format of ``NativeFrameInfo/output``.
    public let outputFormat: MTLPixelFormat
    /// The highest `MTLGPUFamily.appleN` the device supports (0: none).
    public let appleGPUFamily: Int
    /// Tile shaders and imageblocks are available (Apple GPU family 4 or later, not the
    /// simulator).
    public let tileShaders: Bool
    /// The process runs in the iOS simulator.
    public let simulator: Bool
}

/// Experimental: one stage of one frame, as ``NativeMetalHooks/encode(_:pass:)`` sees it.
/// The textures are valid for that call only.
public struct NativeFrameInfo {
    public let stage: NativeStage
    /// Output size in pixels.
    public let width: Int
    public let height: Int
    /// Scene time in seconds.
    public let timeSeconds: Float
    /// Frames encoded before this one.
    public let frameIndex: UInt64
    /// The camera's view matrix.
    public let view: simd_float4x4
    /// The camera's projection matrix for the output's aspect (depth 0...1).
    public let projection: simd_float4x4
    /// The texture the main pass renders into (single-sampled).
    public let sceneColor: MTLTexture
    /// The frame's output texture (the drawable's).
    public let output: MTLTexture
}

/// Experimental: one stage being encoded, valid only during ``NativeMetalHooks/encode(_:pass:)``
/// and on the thread that called it.
///
/// Each method returns an encoder on the stage's command buffer, valid until the next one is
/// asked for or `encode` returns, and ends the encoder returned before; the engine ends the last.
/// Never call `endEncoding` on them, and keep none of them.
public struct NativePass {
    let raw: UnsafeMutableRawPointer?

    /// A render command encoder for `descriptor`, or nil if Metal refused one.
    public func renderEncoder(descriptor: MTLRenderPassDescriptor) -> MTLRenderCommandEncoder? {
        withExtendedLifetime(descriptor) {
            let object = Unmanaged.passUnretained(descriptor).toOpaque()
            return borrowed(w3d_native_pass_render_encoder(raw, object))
        }
    }

    /// A compute command encoder, or nil if Metal refused one.
    public func computeEncoder() -> MTLComputeCommandEncoder? {
        borrowed(w3d_native_pass_compute_encoder(raw))
    }

    /// A blit command encoder, or nil if Metal refused one.
    public func blitEncoder() -> MTLBlitCommandEncoder? {
        borrowed(w3d_native_pass_blit_encoder(raw))
    }
}

/// The Objective-C object behind a borrowed pointer, as `T`.
private func borrowed<T>(_ pointer: UnsafeMutableRawPointer?) -> T? {
    guard let pointer else { return nil }
    return Unmanaged<AnyObject>.fromOpaque(pointer).takeUnretainedValue() as? T
}

/// A column-major matrix of the C ABI as `simd_float4x4`. Built element by element: the tuple
/// is only 4-byte aligned, and a typed load of `simd_float4x4` needs 16.
func matrix(_ tuple: (Float, Float, Float, Float, Float, Float, Float, Float,
                      Float, Float, Float, Float, Float, Float, Float, Float))
    -> simd_float4x4
{
    let t = tuple
    return simd_float4x4(SIMD4(t.0, t.1, t.2, t.3), SIMD4(t.4, t.5, t.6, t.7),
                         SIMD4(t.8, t.9, t.10, t.11), SIMD4(t.12, t.13, t.14, t.15))
}

/// Experimental: native Metal work encoded into stages of every frame of an engine
/// (``Engine/setNativeHooks(_:)``).
///
/// Every method is called on the engine's render thread, never on the main thread, while a
/// frame is encoded and before it is submitted. Each stage is a command buffer of its own that
/// the engine submits with the rest of the frame, or drops with it. Implementations must:
///
/// - encode only into the encoders ``NativePass`` returns, and never end them;
/// - keep no encoder, texture or pass beyond the call;
/// - never reach a command buffer, command queue or drawable (no commit, present, wait or
///   handlers), and make no command queue of their own;
/// - not block: no waiting for the GPU or the main thread. Compile shaders and make pipeline
///   states in ``deviceReady(_:)``.
///
/// Breaking these defeats what keeps GPU work from running in the background and surfaces from
/// being freed while in use. The engine checks after every stage that its command buffer was not
/// enqueued.
///
/// ## Trust tier
///
/// Native hooks are the trusted tier of the engine's extensions. They receive the `MTLDevice`
/// and Metal encoders, and a device can make command queues of its own: nothing the library does
/// can prevent that, so the rules above are a contract the hooks keep, not a sandbox. The
/// extension tiers of the Swift and C APIs:
///
/// - Restricted: the scene API (meshes, textures, buffers, WGSL shaders validated before the
///   call returns, materials, nodes, lights). It never hands out a device, a command queue or
///   any object that leads to one. An application that installs no native hooks stays in this
///   tier; there is no restricted hook in Swift or C.
/// - Trusted: native hooks (``Engine/setNativeHooks(_:)``), present only with
///   ``LibraryCapabilities/nativeMetal``.
/// - Trusted input: shaders with an MSL fragment stage
///   (``Engine/makeShader(wgsl:mslFragment:name:)``). They receive no queue, but their Metal
///   Shading Language reaches Metal unchecked, under the safety contract of that function.
public protocol NativeMetalHooks: AnyObject, Sendable {
    /// The stages to encode this frame.
    func stages() -> NativeStages
    /// A device is ready, or the frame's pixel formats changed: make pipeline states.
    func deviceReady(_ info: NativeDeviceInfo)
    /// The device is gone: forget every object created on it.
    func deviceLost()
    /// Encodes one stage. Returning false drops the frame, removes the hooks and queues an error
    /// (``Engine/drainErrors()``).
    func encode(_ frame: NativeFrameInfo, pass: NativePass) -> Bool
    /// The frame last encoded was dropped: none of its stages will run.
    func frameDropped()
}

extension NativeMetalHooks {
    public func deviceLost() {}
    public func frameDropped() {}
}

/// The hooks behind the C context pointer.
private final class NativeBox {
    let hooks: any NativeMetalHooks

    init(_ hooks: any NativeMetalHooks) {
        self.hooks = hooks
    }

    static func from(_ context: UnsafeMutableRawPointer?) -> any NativeMetalHooks {
        Unmanaged<NativeBox>.fromOpaque(context!).takeUnretainedValue().hooks
    }
}

extension Engine {
    /// Experimental: installs native Metal work into every frame; nil removes it. The hooks
    /// replaced or removed are released on the render thread after their last call (or on the
    /// main thread, when the engine is released before any view of it opened a surface). A stage
    /// that fails removes its hooks. Hooks are trusted code (see "Trust tier" in
    /// ``NativeMetalHooks``).
    public func setNativeHooks(_ hooks: (any NativeMetalHooks)?) throws {
        guard let hooks else {
            try check(w3d_engine_set_native_hooks(rawHandle, nil))
            sceneChanged()
            return
        }
        let context = Unmanaged.passRetained(NativeBox(hooks)).toOpaque()
        var table = W3DNativeHooks(
            context: context,
            stages: { context in NativeBox.from(context).stages().rawValue },
            device_ready: { context, info in
                guard let info = info?.pointee,
                      let device: MTLDevice = borrowed(info.device),
                      let color = MTLPixelFormat(rawValue: UInt(info.scene_color_format)),
                      let output = MTLPixelFormat(rawValue: UInt(info.output_format))
                else { return }
                NativeBox.from(context).deviceReady(NativeDeviceInfo(
                    device: device, sceneColorFormat: color, outputFormat: output,
                    appleGPUFamily: Int(info.apple_gpu_family), tileShaders: info.tile_shaders,
                    simulator: info.simulator))
            },
            device_lost: { context in NativeBox.from(context).deviceLost() },
            encode: { context, frame, pass in
                guard let frame = frame?.pointee,
                      let stage = NativeStage(rawValue: frame.stage),
                      let sceneColor: MTLTexture = borrowed(frame.scene_color),
                      let output: MTLTexture = borrowed(frame.output)
                else { return false }
                let info = NativeFrameInfo(
                    stage: stage, width: Int(frame.width), height: Int(frame.height),
                    timeSeconds: frame.time_seconds, frameIndex: frame.frame_index,
                    view: matrix(frame.view), projection: matrix(frame.projection),
                    sceneColor: sceneColor, output: output)
                return NativeBox.from(context).encode(info, pass: NativePass(raw: pass))
            },
            frame_dropped: { context in NativeBox.from(context).frameDropped() },
            release: { context in
                guard let context else { return }
                Unmanaged<NativeBox>.fromOpaque(context).release()
            })
        let status = w3d_engine_set_native_hooks(rawHandle, &table)
        if status != W3D_STATUS_OK {
            // Not installed: the library never calls release.
            Unmanaged<NativeBox>.fromOpaque(context).release()
        }
        try check(status)
        sceneChanged()
    }
}
