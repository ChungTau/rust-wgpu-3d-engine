import Foundation

struct FootprintThermalWindow {
    enum State: String {
        case nominal, fair, serious, critical
    }

    struct Report {
        var observed = false
        var states: [String] = []
    }

    private let duration: Double
    private var active = false
    private var opened = false
    private var established = false
    private var valid = false
    private var sawChange = false
    private var states: Set<State> = []
    private var lastSlot = -1
    private var lastTick = 0.0
    private var lastRead = 0.0

    init(duration: Int) {
        self.duration = Double(duration)
    }

    mutating func open() {
        guard !opened else { return }
        opened = true
        active = true
        valid = true
    }

    mutating func establish(observerAvailable: Bool, clock: () -> Double, read: () -> State?) {
        guard active else { return }
        valid = valid && !established && observerAvailable
        established = true
        capture(earliest: 0, before: 1, clock: clock, read: read)
    }

    mutating func sample(elapsed: Double, clock: () -> Double, read: () -> State?) {
        guard active else { return }
        guard elapsed.isFinite, elapsed >= lastTick, elapsed < duration else {
            valid = false
            return
        }
        lastTick = elapsed
        let slot = Int(elapsed)
        guard slot > lastSlot else { return }
        valid = valid && slot == lastSlot + 1
        lastSlot = slot
        capture(earliest: elapsed, before: Double(slot + 1), clock: clock, read: read)
    }

    mutating func changed(read: () -> State?) {
        guard active else { return }
        sawChange = true
        observe(read())
    }

    mutating func close(elapsed: Double?, clock: () -> Double, read: () -> State?) -> Report {
        guard active else { return Report() }
        defer { active = false }
        if let elapsed {
            let deadline = duration + 0.050
            valid = valid && elapsed.isFinite && elapsed >= duration && elapsed <= deadline
            capture(earliest: elapsed, before: .infinity, clock: clock, read: read)
            valid = valid && lastRead <= deadline
        }
        // A notification whose state has already reverted cannot establish stability.
        let accountedForChange = !sawChange || states.count > 1
        return Report(observed: elapsed != nil && established && valid && Double(lastSlot + 1) == duration && accountedForChange,
                      states: states.map(\.rawValue).sorted())
    }

    private mutating func capture(earliest: Double, before upper: Double,
                                  clock: () -> Double, read: () -> State?) {
        let start = clock()
        observe(read())
        let end = clock()
        valid = valid && start.isFinite && end.isFinite && start >= earliest && start >= lastRead &&
            end >= start && end < upper
        lastRead = end
    }

    private mutating func observe(_ state: State?) {
        if let state {
            states.insert(state)
        } else {
            valid = false
        }
    }
}

#if os(iOS)
/// NotificationCenter delivers on the posting thread. The lock serializes its reads
/// with boundary samples and freezes the report before the observer is unregistered.
final class FootprintThermalObserver: @unchecked Sendable {
    private let process = ProcessInfo.processInfo
    private let center = NotificationCenter.default
    private let lock = NSLock()
    private let clock: @Sendable () -> Double
    private var window: FootprintThermalWindow
    private var token: (any NSObjectProtocol)?

    init(duration: Int, clock: @escaping @Sendable () -> Double) {
        self.clock = clock
        window = FootprintThermalWindow(duration: duration)
        window.open()
        // Foundation requires a thermalState read before registering.
        _ = readState()
        token = center.addObserver(forName: ProcessInfo.thermalStateDidChangeNotification,
                                   object: process, queue: nil) { [weak self] _ in
            self?.observeChange()
        }
        lock.withLock {
            window.establish(observerAvailable: token != nil, clock: clock, read: readState)
        }
    }

    deinit {
        if let token { center.removeObserver(token) }
    }

    func sample(elapsed: Double) {
        lock.withLock { window.sample(elapsed: elapsed, clock: clock, read: readState) }
    }

    func close(elapsed: Double?) -> FootprintThermalWindow.Report {
        let report = lock.withLock { window.close(elapsed: elapsed, clock: clock, read: readState) }
        if let token {
            center.removeObserver(token)
            self.token = nil
        }
        return report
    }

    private func observeChange() {
        lock.withLock { window.changed(read: readState) }
    }

    private func readState() -> FootprintThermalWindow.State? {
        switch process.thermalState {
        case .nominal: .nominal
        case .fair: .fair
        case .serious: .serious
        case .critical: .critical
        @unknown default: nil
        }
    }
}
#endif
