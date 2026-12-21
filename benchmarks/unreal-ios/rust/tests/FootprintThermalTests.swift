@main
struct FootprintThermalTests {
    private typealias Window = FootprintThermalWindow

    static func main() {
        completeWindow()
        transientChange()
        unavailableSource()
        missingOrLateTiming()
        closingReadDeadline()
        interruptedWindow()
        print("6 footprint thermal tests passed")
    }

    private static func opened(duration: Int = 2, observer: Bool = true,
                               state: Window.State? = .nominal) -> Window {
        var window = Window(duration: duration)
        window.open()
        window.establish(observerAvailable: observer, clock: { 0.0001 }, read: { state })
        return window
    }

    private static func sample(_ window: inout Window, _ tick: Double, readAt: Double? = nil) {
        window.sample(elapsed: tick, clock: { readAt ?? tick + 0.0002 }, read: { .nominal })
    }

    private static func finish(_ window: inout Window, at tick: Double = 2.010,
                               endRead: Double? = nil) -> Window.Report {
        window.close(elapsed: tick, clock: { endRead ?? tick + 0.0001 }, read: { .nominal })
    }

    private static func completeWindow() {
        var window = opened(duration: 30)
        for slot in 0..<30 {
            sample(&window, slot == 0 ? 0 : Double(slot) + 0.013)
            window.sample(elapsed: Double(slot) + 0.25, clock: { fatalError("duplicate slot") },
                          read: { fatalError("duplicate sample") })
        }
        let result = finish(&window, at: 30.036)
        precondition(result.observed && result.states == ["nominal"])
    }

    private static func transientChange() {
        var window = opened()
        sample(&window, 0)
        window.changed { .fair }
        window.changed { .serious }
        window.changed { .fair }
        window.changed { .nominal }
        sample(&window, 1.01)
        let result = finish(&window)
        precondition(result.observed && result.states == ["fair", "nominal", "serious"])

        var reverted = opened()
        sample(&reverted, 0)
        reverted.changed { .nominal }
        sample(&reverted, 1.01)
        precondition(!finish(&reverted).observed)
    }

    private static func unavailableSource() {
        for (observer, state) in [(false, Window.State.nominal), (true, nil)] {
            var window = opened(observer: observer, state: state)
            sample(&window, 0)
            sample(&window, 1)
            precondition(!finish(&window).observed)
        }
    }

    private static func missingOrLateTiming() {
        for (secondTick, readAt, end, endRead) in [
            (1.0, 2.0, 2.0, 2.0001), (1.0, 1.001, 2.051, 2.052),
            (1.0, 1.001, 2.010, 2.009), (Double.nan, 1.001, 2.010, 2.011),
        ] {
            var window = opened()
            sample(&window, 0)
            sample(&window, secondTick, readAt: readAt)
            precondition(!finish(&window, at: end, endRead: endRead).observed)
        }
        var missing = opened(duration: 3)
        sample(&missing, 0)
        sample(&missing, 2)
        precondition(!finish(&missing, at: 3).observed)
    }

    private static func closingReadDeadline() {
        let deadline = 30.050
        for (start, end, observed) in [
            (90.0, 90.0, false),
            (30.020, deadline.nextUp, false),
            (30.020, deadline, true),
            (30.020, 30.019, false),
            (Double.nan, 30.020, false),
            (30.020, Double.infinity, false),
        ] {
            var window = opened(duration: 30)
            for slot in 0..<30 {
                sample(&window, Double(slot))
            }
            var clock = [start, end].makeIterator()
            let result = window.close(elapsed: 30.010, clock: { clock.next()! }, read: { .fair })
            precondition(result.observed == observed && result.states == ["fair", "nominal"])
        }
    }

    private static func interruptedWindow() {
        var window = opened()
        sample(&window, 0)
        window.changed { .critical }
        let result = window.close(elapsed: nil, clock: { fatalError("aborted clock") },
                                  read: { fatalError("aborted sample") })
        precondition(!result.observed && result.states == ["critical", "nominal"])
        window.changed { fatalError("closed observer") }
        precondition(finish(&window).states.isEmpty)
        var next = Window(duration: 2)
        precondition(finish(&next).states.isEmpty)
    }
}
