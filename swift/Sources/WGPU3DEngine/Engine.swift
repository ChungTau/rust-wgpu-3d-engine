import Foundation
import QuartzCore
import WGPU3DEngineFFI

/// Something that drives ticks and wants to know when the engine needs one (a hosting view).
@MainActor
protocol TickTarget: AnyObject {
    /// The host changed: resume service for lifecycle or ownership.
    func setNeedsTick()
    /// Work for the scene arrived. A view waiting for visibility or ownership need not tick.
    func sceneNeedsTick()
}

/// A scene with its renderer.
///
/// Create resources (meshes, textures, buffers, shaders, materials), add nodes that draw them,
/// place the camera and the lights, and show the engine in an `EngineUIView` or `EngineView`
/// (iOS). Every scene change is applied asynchronously, in order, by the render thread before it
/// encodes the next frame; problems found there are read with ``drainErrors()``.
///
/// Changes that carry data (meshes, vertices, textures, storage buffers and writes to them,
/// shaders, instances, immediate data) throw ``EngineError/Code-swift.enum/refused`` when the
/// changes waiting for the render thread would pass 512 MiB with them. Nothing changed: try again
/// later, once the render thread has applied what waits (it starts with the first view shown).
///
/// All members run on the main actor, because the C ABI requires the UI thread. Releasing the
/// last reference destroys the engine and every resource it owns. If a surface of the engine is
/// still being retired at that moment, the destruction waits for the retirement.
@MainActor
public final class Engine {
    /// The C handle (`W3DEngine`), for code that calls the C ABI directly.
    public nonisolated let rawHandle: UInt64

    /// The settings the engine was created with.
    public let configuration: EngineConfiguration

    /// The optional passes in use: ``EngineConfiguration/renderFeatures`` at first, then the last
    /// set with ``setRenderFeatures(_:)``.
    public internal(set) var renderFeatures: RenderFeatures

    /// Hosting views to wake when the scene changes. Weak.
    private let tickTargets = NSHashTable<AnyObject>.weakObjects()

    /// Creates an engine with an empty scene.
    ///
    /// The first engine of the process checks that the linked library implements the header's
    /// ABI revision, and (on iOS) installs the lifecycle observer.
    public init(configuration: EngineConfiguration = EngineConfiguration()) throws {
        try EngineHost.verifyABI()
        EngineHost.installLifecycleObserver()
        var config = configuration.cValue
        var handle: W3DEngine = 0
        try check(w3d_engine_create(&config, &handle))
        self.rawHandle = handle
        self.configuration = configuration
        self.renderFeatures = []
        if !configuration.renderFeatures.isEmpty {
            try setRenderFeatures(configuration.renderFeatures)
        }
    }

    deinit {
        SurfaceArbiter.engineReleased(rawHandle)
    }

    // MARK: Frames

    /// Asks for one more frame (on-demand mode). Scene changes do this automatically.
    public func requestFrame() {
        _ = w3d_engine_request_frame(rawHandle)
        sceneChanged()
    }

    /// The engine's counters.
    public var stats: EngineStats {
        var out = W3DEngineStats()
        guard w3d_engine_stats(rawHandle, &out) == W3D_STATUS_OK else { return .zero }
        return EngineStats(out)
    }

    /// Removes and returns every queued render-thread error of this engine, oldest first (for
    /// example a device rejecting a shader). Messages longer than 8 KiB are truncated.
    public func drainErrors() -> [String] {
        var messages: [String] = []
        var buffer = [CChar](repeating: 0, count: 8192)
        while true {
            var length = 0
            let status = buffer.withUnsafeMutableBufferPointer {
                w3d_engine_poll_error(rawHandle, $0.baseAddress, $0.count, &length)
            }
            guard status == W3D_STATUS_OK, length > 0 else { break }
            messages.append(decodeCString(buffer))
        }
        return messages
    }

    // MARK: Ticking (custom hosts)

    /// Drives the engine once per display refresh. `EngineUIView` calls this for you; use it
    /// directly only to host the engine in a view of your own (or a window-less layer).
    ///
    /// When the conditions hold (application settled and active, view shown, nothing detaching)
    /// the tick opens a surface on `layer` and retains the layer; ``TickResult/opened`` then
    /// names it. From then on keep the layer (and its view) alive until
    /// ``EngineHost/destroy(_:)`` retires that surface, never change the layer's drawable size
    /// yourself, and return `NSNull()` from the layer delegate's `action(for:forKey:)`.
    ///
    /// Configures the host with its defaults if the application did not configure it.
    public func tick(layer: CAMetalLayer?, view: ViewState) throws -> TickResult {
        try performTick(layer: layer, view: view, cadence: nil)
    }

    /// Drives the same view and ownership path with an explicit pacing request and clock sample.
    public func tick(layer: CAMetalLayer?, view: ViewState, cadence: CadenceTick) throws -> TickResult {
        try performTick(layer: layer, view: view, cadence: cadence)
    }

    private func performTick(layer: CAMetalLayer?, view: ViewState, cadence: CadenceTick?) throws -> TickResult {
        EngineHost.ensureConfigured()
        var state = view.cValue
        var out = W3DTick()
        try withExtendedLifetime(layer) {
            let pointer = layer.map { Unmanaged.passUnretained($0).toOpaque() }
            if let cadence {
                var timing = cadence.cValue
                try check(w3d_engine_tick_timed(rawHandle, pointer, &state, &timing, &out))
            } else {
                try check(w3d_engine_tick(rawHandle, pointer, &state, &out))
            }
        }
        let result = TickResult(out)
        if let opened = result.opened {
            EngineHost.report(.opened, opened)
        }
        return result
    }

    // MARK: Wake-up

    func addTickTarget(_ target: TickTarget) {
        tickTargets.add(target)
    }

    func removeTickTarget(_ target: TickTarget) {
        tickTargets.remove(target)
    }

    /// Every successful scene change ends here: the views showing this engine resume ticking, so
    /// that an on-demand frame follows.
    func sceneChanged() {
        if tickTargets.count == 1, let target = tickTargets.anyObject as? TickTarget {
            target.sceneNeedsTick()
            return
        }
        for case let target as TickTarget in tickTargets.allObjects {
            target.sceneNeedsTick()
        }
    }

    /// Runs a C call that changes the scene: throws on failure, wakes the views on success.
    func mutate(_ call: () -> W3DStatus) throws {
        try check(call())
        sceneChanged()
    }
}
