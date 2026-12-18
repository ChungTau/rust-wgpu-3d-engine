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
///   its view. The render thread checks GPU completion and drops the surface independently.
///   One-shot timers poll the result and release the view and engine on the main thread.
/// * **Deferred destruction.** An engine released while a surface of it is not retired is
///   refused by the library; its handle is kept here and destroyed on a later timer pass.
@MainActor
final class SurfaceArbiter {
    static let shared = SurfaceArbiter()

    private struct Retiring {
        let surface: SurfaceHandle
        let engine: AnyObject
        /// The hosting view (and so the layer): released on the main thread after retirement.
        let keepAlive: AnyObject?
        var polls = 0
    }

    /// Keep the usual handoff at display rate, then back off for unusually late GPU work.
    private static let fastPolls = 12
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
    private(set) var appPhase: AppPhase = .inactive
    private var stepping = false
    // The host issues increasing generations and opens the next only once the previous
    // layer is released. This also rejects a stale reenqueue from a retirement callback.
    private var latestFinished: UInt64 = 0
    private let destroy: (SurfaceHandle) throws -> RetireResult
    private let readStatus: () -> HostStatus
    private let report: (SurfaceEvent.Kind, SurfaceHandle) -> Void
    private let automaticPolling: Bool

    private convenience init() {
        self.init(destroy: EngineHost.destroySurface, status: { EngineHost.status },
                  report: EngineHost.report, automaticPolling: true)
    }

    init(destroy: @escaping (SurfaceHandle) throws -> RetireResult,
         status: @escaping () -> HostStatus,
         report: @escaping (SurfaceEvent.Kind, SurfaceHandle) -> Void,
         automaticPolling: Bool = false) {
        self.destroy = destroy
        self.readStatus = status
        self.report = report
        self.automaticPolling = automaticPolling
    }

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

    func setAppPhase(_ phase: AppPhase) {
        guard phase != appPhase else { return }
        appPhase = phase
        schedule()
        wakeAll()
    }

    /// A generation must be fully retired before any other view can open a surface.
    func isBlocked(_ view: AnyObject) -> Bool {
        if let owner { return owner !== view }
        return !retiring.isEmpty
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
    /// enqueued again. Returns whether the surface still has a retirement pending.
    @discardableResult
    func retire(_ surface: SurfaceHandle, engine: AnyObject,
                keepAlive: AnyObject?) -> Bool {
        let owned = ownerSurface == surface
        if owned {
            owner = nil
            ownerSurface = nil
        }
        if isRetiring(surface) { return true }
        guard surface.rawValue > latestFinished else {
            if owned { wakeAll() }
            return false
        }
        retiring.append(Retiring(surface: surface, engine: engine, keepAlive: keepAlive))
        schedule()
        return true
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
        guard automaticPolling, !stepping else { return }
        guard appPhase != .background, !retiring.isEmpty || !pendingEngines.isEmpty else {
            timer?.invalidate()
            timer = nil
            return
        }
        let fast = retiring.contains { $0.polls < Self.fastPolls }
        let interval = fast ? Self.fastInterval : Self.slowInterval
        if timer != nil && timerInterval == interval { return }
        timer?.invalidate()
        let timer = Timer(timeInterval: interval, repeats: false) { [weak self] _ in
            MainActor.assumeIsolated { self?.step() }
        }
        timer.tolerance = interval * 0.1
        RunLoop.main.add(timer, forMode: .common)
        self.timer = timer
        timerInterval = interval
    }

    /// One pass of the reaper. A callback can run the main run loop or destroy another surface.
    func step() {
        guard !stepping, appPhase != .background else { return }
        timer?.invalidate()
        timer = nil
        stepping = true
        defer {
            stepping = false
            schedule()
        }
        for surface in retiring.map(\.surface) {
            guard appPhase != .background else { return }
            guard let index = retiring.firstIndex(where: { $0.surface == surface }) else {
                continue
            }
            retiring[index].polls += 1
            poll(surface)
        }
        // An engine's native hooks can call back into the library during destruction.
        guard appPhase != .background else { return }
        let pending = pendingEngines
        pendingEngines.removeAll()
        for handle in pending {
            destroyEngine(handle)
        }
    }

    /// Commits a terminal result before invoking observers. Also used when a caller explicitly
    /// destroys a surface that the reaper was tracking.
    @discardableResult
    func finish(_ surface: SurfaceHandle, event: SurfaceEvent.Kind) -> Bool {
        guard let index = retiring.firstIndex(where: { $0.surface == surface }) else {
            return false
        }
        let entry = retiring.remove(at: index)
        latestFinished = max(latestFinished, surface.rawValue)
        let kept = event == .keptForProcess
        if kept {
            keptForProcess.append(entry)
        }
        schedule()

        // The view clears its retirement state before the application sees the surface event.
        // Keep the view and engine alive through both callbacks.
        withExtendedLifetime(entry) {
            (entry.keepAlive as? SurfaceRetirementObserver)?.surfaceDidRetire(surface)
            report(event, surface)
        }
        wakeAll()
        return true
    }

    private func poll(_ surface: SurfaceHandle) {
        do {
            if let event = try destroy(surface).retirementEvent {
                finish(surface, event: event)
                return
            }
        } catch let error as EngineError where error.code == .invalidHandle {
            // This generation came from a tick. Its C registry entry can only have gone
            // away once Rust released the layer.
            finish(surface, event: .retiredByHost)
            return
        } catch {
            // An unavailable destroy is insufficient to release the layer.
        }
        let status = readStatus()
        guard status.surface == surface,
              let index = retiring.firstIndex(where: { $0.surface == surface }) else { return }
        if status.state == .retained ||
            (status.halt == .poisoned && status.state != .dropped && status.state != .droppedWithError) {
            finish(surface, event: .keptForProcess)
        } else if status.halt >= .retained {
            // Failed can still retire once all its work is accounted for. Poll slowly
            // for the host's proof, even after an arbitrarily long wait.
            retiring[index].polls = Self.fastPolls
        }
    }
}

/// A hosting view that wants to know when its detached surface retired.
@MainActor
protocol SurfaceRetirementObserver: AnyObject {
    func surfaceDidRetire(_ surface: SurfaceHandle)
}
