import CoreGraphics
import CryptoKit
import Foundation
import ImageIO
import Metal
import QuartzCore
import UIKit
import WGPU3DEngine

/// In-app checkpoint capture (`--mode checkpoints --capture-frames`): reads back the drawable the
/// engine rendered a frame into, as Unity's `--mode checkpoints` reads its back buffer
/// (`ReadPixels`). The image is the app's own frame only: no status bar, home indicator or other
/// system overlay, which a screenshot of the screen (the UI tests' fallback) also shows.
///
/// How: a native Metal hook (``NativeMetalHooks``, the engine's public experimental API) asks for
/// the `afterFrame` stage only while a capture is requested, and blits that frame's output texture
/// (the drawable's) into a shared buffer on the frame's own command buffer. The main thread then
/// waits until that command buffer has completed (`EngineHost.diagnostics`) and writes the bytes
/// as a PNG. The hook never waits, commits or touches a queue (the hooks' contract).
///
/// The drawable must allow blits: wgpu sets `CAMetalLayer.framebufferOnly` when it configures the
/// surface, so the app clears it on the engine view's layer (``prepareLayer()``) in this mode
/// only, and the hook refuses a frame whose output is still framebuffer-only (the next one is
/// used once the main thread has cleared it again).
final class DrawableCapture: NativeMetalHooks, @unchecked Sendable {
    enum State: Equatable {
        case idle
        /// The main thread asked for the next frame (`request`).
        case requested(id: Int)
        /// The blit was encoded into the frame `frameIndex`; not yet known to have run.
        case encoded(id: Int, frameIndex: UInt64)
        /// The frame could not be read back (format, size); the reason is `refusal`.
        case refused(id: Int)
    }

    /// One read-back frame, as the main thread takes it once the GPU has run the blit.
    struct Frame {
        let width: Int
        let height: Int
        let bytesPerRow: Int
        let pixelFormat: MTLPixelFormat
        let frameIndex: UInt64
        let bytes: Data
    }

    private let lock = NSLock()
    private var state: State = .idle
    private var nextId = 0
    private var buffer: MTLBuffer?
    private var width = 0
    private var height = 0
    private var pixelFormat: MTLPixelFormat = .invalid
    private var framebufferOnlyRefusals = 0
    private var droppedRetries = 0
    private var refusal: String?

    private func locked<T>(_ body: () -> T) -> T {
        lock.lock()
        defer { lock.unlock() }
        return body()
    }

    // MARK: NativeMetalHooks (render thread)

    func stages() -> NativeStages {
        locked {
            if case .requested = state { return [.afterFrame] }
            return []
        }
    }

    func deviceReady(_ info: NativeDeviceInfo) {}

    func deviceLost() {
        locked {
            buffer = nil
            if case let .encoded(id, _) = state { state = .requested(id: id) }
        }
    }

    func encode(_ frame: NativeFrameInfo, pass: NativePass) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard case let .requested(id) = state, frame.stage == .afterFrame else { return true }
        let output = frame.output
        if output.isFramebufferOnly {
            // The layer was (re)configured framebuffer-only; the main thread clears it again.
            framebufferOnlyRefusals += 1
            return true
        }
        switch output.pixelFormat {
        case .bgra8Unorm, .bgra8Unorm_srgb, .rgba8Unorm, .rgba8Unorm_srgb:
            break
        default:
            refusal = "unsupported drawable pixel format \(output.pixelFormat.rawValue) (8-bit BGRA/RGBA only)"
            state = .refused(id: id)
            return true
        }
        let w = output.width
        let h = output.height
        let bytesPerRow = w * 4
        let length = bytesPerRow * h
        if buffer == nil || buffer!.length < length || buffer!.device !== output.device {
            buffer = output.device.makeBuffer(length: length, options: .storageModeShared)
        }
        guard let buffer, let blit = pass.blitEncoder() else {
            refusal = "no read-back buffer or blit encoder"
            state = .refused(id: id)
            return true
        }
        blit.copy(
            from: output,
            sourceSlice: 0,
            sourceLevel: 0,
            sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: w, height: h, depth: 1),
            to: buffer,
            destinationOffset: 0,
            destinationBytesPerRow: bytesPerRow,
            destinationBytesPerImage: length
        )
        width = w
        height = h
        pixelFormat = output.pixelFormat
        state = .encoded(id: id, frameIndex: frame.frameIndex)
        return true
    }

    func frameDropped() {
        locked {
            // The frame with the blit will not run: read back the next one instead.
            if case let .encoded(id, _) = state {
                state = .requested(id: id)
                droppedRetries += 1
            }
        }
    }

    // MARK: Main thread

    /// Asks for the next frame; returns the request id.
    func request() -> Int {
        locked {
            nextId += 1
            state = .requested(id: nextId)
            refusal = nil
            return nextId
        }
    }

    var currentState: State { locked { state } }
    var refusalReason: String? { locked { refusal } }
    var counters: (framebufferOnlyRefusals: Int, droppedRetries: Int) {
        locked { (framebufferOnlyRefusals, droppedRetries) }
    }

    /// The read-back bytes of request `id`, if its blit was encoded; call only once the command
    /// buffer it was encoded into has completed. Returns the capture to idle.
    func take(id: Int) -> Frame? {
        locked {
            guard case let .encoded(encodedId, frameIndex) = state, encodedId == id, let buffer else { return nil }
            let bytesPerRow = width * 4
            let data = Data(bytes: buffer.contents(), count: bytesPerRow * height)
            state = .idle
            return Frame(width: width, height: height, bytesPerRow: bytesPerRow, pixelFormat: pixelFormat, frameIndex: frameIndex, bytes: data)
        }
    }

    func cancel() {
        locked { state = .idle }
    }

    /// Lets the drawables of every engine view be blit sources (wgpu configures them
    /// framebuffer-only). Returns how many layers were changed; 0 if they already allowed it or no
    /// engine view is on screen yet.
    @MainActor
    static func prepareLayer() -> Int {
        var changed = 0
        for case let scene as UIWindowScene in UIApplication.shared.connectedScenes {
            for window in scene.windows {
                for view in engineViews(in: window) where view.metalLayer.framebufferOnly {
                    view.metalLayer.framebufferOnly = false
                    changed += 1
                }
            }
        }
        return changed
    }

    @MainActor
    private static func engineViews(in view: UIView) -> [EngineUIView] {
        if let engineView = view as? EngineUIView { return [engineView] }
        return view.subviews.flatMap { engineViews(in: $0) }
    }

    /// Writes `frame` as an 8-bit sRGB PNG (no alpha) at `url`; returns its SHA-256 (hex).
    static func writePNG(_ frame: Frame, to url: URL) throws -> String {
        let alphaInfo: CGImageAlphaInfo
        let byteOrder: CGBitmapInfo
        switch frame.pixelFormat {
        case .bgra8Unorm, .bgra8Unorm_srgb:
            (alphaInfo, byteOrder) = (.noneSkipFirst, .byteOrder32Little)
        default:
            (alphaInfo, byteOrder) = (.noneSkipLast, .byteOrder32Big)
        }
        guard let provider = CGDataProvider(data: frame.bytes as CFData),
              let space = CGColorSpace(name: CGColorSpace.sRGB),
              let image = CGImage(
                  width: frame.width,
                  height: frame.height,
                  bitsPerComponent: 8,
                  bitsPerPixel: 32,
                  bytesPerRow: frame.bytesPerRow,
                  space: space,
                  bitmapInfo: CGBitmapInfo(rawValue: byteOrder.rawValue | alphaInfo.rawValue),
                  provider: provider,
                  decode: nil,
                  shouldInterpolate: false,
                  intent: .defaultIntent
              )
        else {
            throw NSError(domain: "DrawableCapture", code: 1, userInfo: [NSLocalizedDescriptionKey: "cannot make an image of the read-back frame"])
        }
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil) else {
            throw NSError(domain: "DrawableCapture", code: 2, userInfo: [NSLocalizedDescriptionKey: "cannot create \(url.lastPathComponent)"])
        }
        CGImageDestinationAddImage(dest, image, nil)
        guard CGImageDestinationFinalize(dest) else {
            throw NSError(domain: "DrawableCapture", code: 3, userInfo: [NSLocalizedDescriptionKey: "cannot write \(url.lastPathComponent)"])
        }
        let written = try Data(contentsOf: url)
        return SHA256.hash(data: written).map { String(format: "%02x", $0) }.joined()
    }
}
