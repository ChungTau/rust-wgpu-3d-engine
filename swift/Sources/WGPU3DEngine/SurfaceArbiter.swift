import Foundation
import WGPU3DEngineFFI

/// The process-wide owner of surfaces: who holds the one live surface, the surfaces being
/// retired, and the engines whose destruction must wait for a retirement.
///
/// * **Owner.** The hosting view whose tick opened the live surface is held strongly until the
///   surface is detached: the library retained its layer, and the view (the layer's delegate)
///   must outlive it. Other views do not tick while an owner exists: the library would only
///   refuse them (`W3D_REFUSAL_ALREADY_OPEN`, leaving the owner's surface untouched), so they
///   pause their display links instead, and are woken when the owner lets go.
/// * **Reaper.** A detached surface moves here together with strong references to its engine and
///   its view. A timer on the main run loop ticks the engine without a layer and polls
///   `w3d_surface_destroy` until the surface retires, then lets go of both. If that was the last
///   reference to the engine, the engine is destroyed right then.
/// * **Deferred destruction.** An engine released while a surface of it is not retired is
///   refused by the library; its handle is kept here and destroyed on a later timer pass.
@MainActor
final class SurfaceArbiter {
    static let shared = SurfaceArbiter()

    private struct Retiring {
        let surface: SurfaceHandle
        let engine: Engine
        /// The hosting view (and so the layer): released on the main thread after retirement.
        let keepAlive: AnyObject?
        var polls = 0
    }

    /// Polls at display rate for this many passes, then slows down (a surface that takes longer
    /// waits for unusually late GPU work, or will never retire).
    private static let fastPolls = 240
    private static let fastInterval: TimeInterval = 1.0 / 60.0
    private static let slowInterval: TimeInterval = 0.25

    private(set) var owner: AnyObject?
    private(set) var ownerSurface: SurfaceHandle?
    private var retiring: [Retiring] = []
    /// Surfaces the host keeps for the rest of the process, with what must outlive them.
    private var keptForProcess: [Retiring] = []
    private var pendingEngines: [UInt64] = []
    private let targets = NSHashTable<AnyObject>.weakObjects()
    private var timer: Timer?
    private var timerInterval: TimeInterval = 0

    private init() {}

    // MARK: Views

    /// Registers a hosting view for lifecycle wake-ups. Weak.
    func register(_ target: TickTarget) {
        targets.add(target)
    }

    /// Resumes ticking in every registered view.
    func wakeAll() {
        for case let target as TickTarget in targets.allObjects {
            target.setNeedsTick()
        }
    }

    /// Whether `view` must not tick because another view holds the live surface.
    func isBlocked(_ view: AnyObject) -> Bool {
        guard let owner else { return false }
        return owner !== view
    }

    /// `view`'s tick opened `surface`: it is the owner until it detaches.
    func claim(_ view: AnyObject, surface: SurfaceHandle) {
        owner = view
        ownerSurface = surface
    }

    /// The host retired `view`'s surface by itself (after a loss): it no longer owns one.
    func ownerLost(_ view: AnyObject) {
        guard owner === view else { return }
        owner = nil
        ownerSurface = nil
        wakeAll()
    }

    /// `surface` was detached (`w3d_surface_detach` already called): keep `engine` and
    /// `keepAlive` until it retires. A surface already retiring (or kept for the process) is not
    /// enqueued again: every surface retires exactly once.
    func retire(_ surface: SurfaceHandle, engine: Engine, keepAlive: AnyObject?) {
        if ownerSurface == surface {
            owner = nil
            ownerSurface = nil
        }
        let known = retiring.contains { $0.surface == surface }
            || keptForProcess.contains { $0.surface == surface }
        if !known {
            retiring.append(Retiring(surface: surface, engine: engine, keepAlive: keepAlive))
            schedule()
        }
        wakeAll()
    }

    /// Whether `surface` is detached and not retired yet.
    func isRetiring(_ surface: SurfaceHandle) -> Bool {
        retiring.contains { $0.surface == surface }
    }

    /// Number of surfaces waiting to retire.
    var retiringCount: Int { retiring.count }

    // MARK: Engines

    /// Called from `Engine.deinit`, on any thread.
    nonisolated static func engineReleased(_ handle: UInt64) {
        if Thread.isMainThread {
            MainActor.assumeIsolated { shared.destroyEngine(handle) }
        } else {
            DispatchQueue.main.async {
                MainActor.assumeIsolated { shared.destroyEngine(handle) }
            }
        }
    }

    private func destroyEngine(_ handle: UInt64) {
        if w3d_engine_destroy(handle) == W3D_STATUS_REFUSED {
            pendingEngines.append(handle)
            schedule()
        }
    }

    // MARK: Reaper

    private func schedule() {
        let needed = !retiring.isEmpty || !pendingEngines.isEmpty
        guard needed else {
            timer?.invalidate()
            timer = nil
            return
        }
        let fast = retiring.contains { $0.polls < Self.fastPolls }
        let interval = fast ? Self.fastInterval : Self.slowInterval
        if timer != nil && timerInterval == interval { return }
        timer?.invalidate()
        let timer = Timer(timeInterval: interval, repeats: true) { _ in
            MainActor.assumeIsolated { SurfaceArbiter.shared.step() }
        }
        RunLoop.main.add(timer, forMode: .common)
        self.timer = timer
        timerInterval = interval
    }

    /// One pass of the reaper. Also driven by tests.
    func step() {
        var released: [Retiring] = []
        var index = 0
        while index < retiring.count {
            retiring[index].polls += 1
            let entry = retiring[index]
            entry.engine.tickWithoutLayer()
            if let outcome = poll(entry.surface) {
                retiring.remove(at: index)
                switch outcome {
                case .released:
                    released.append(entry)
                case .kept:
                    keptForProcess.append(entry)
                }
                if let view = entry.keepAlive as? SurfaceRetirementObserver {
                    view.surfaceDidRetire(entry.surface)
                }
            } else {
                index += 1
            }
        }
        pendingEngines.removeAll { w3d_engine_destroy($0) != W3D_STATUS_REFUSED }
        let changed = !released.isEmpty
        schedule()
        // Last: dropping these may run the view's and the engine's deinit, which may call back.
        released.removeAll()
        if changed {
            wakeAll()
        }
    }

    private enum Outcome {
        /// Retired (or forgotten by the host): its layer was released.
        case released
        /// The host keeps the surface and its layer for the rest of the process.
        case kept
    }

    /// Asks the library once; nil while the surface is still in use.
    private func poll(_ surface: SurfaceHandle) -> Outcome? {
        do {
            if try EngineHost.destroy(surface) != .refused {
                return .released
            }
        } catch let error as EngineError where error.code == .invalidHandle {
            EngineHost.report(.retiredByHost, surface)
            return .released
        } catch {
            // Fall through to the status: a halted host may refuse with another code.
        }
        let status = EngineHost.status
        if status.surface != surface {
            // The host retired it by itself (after a loss) and has forgotten it.
            EngineHost.report(.retiredByHost, surface)
            return .released
        }
        if status.state == .retained || status.halt >= .failed {
            EngineHost.report(.keptForProcess, surface)
            return .kept
        }
        return nil
    }
}

/// A hosting view that wants to know when its detached surface retired.
@MainActor
protocol SurfaceRetirementObserver: AnyObject {
    func surfaceDidRetire(_ surface: SurfaceHandle)
}
