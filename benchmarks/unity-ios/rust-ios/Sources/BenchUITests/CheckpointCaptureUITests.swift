import XCTest

/// Fallback capture (`capture-checkpoints --method xcuitest`): compositor screenshots via
/// XCUIScreen at the checkpoints of the gated scenes (S02, S07, S09). They show system overlays;
/// the default capture reads the frames back in the app (BenchApp/DrawableCapture.swift).
///
/// Each shot is anchored to the app's own checkpoint signal, not to a sleep: the app
/// (`--mode checkpoints`) steps through the manifest's checkpoints and reports through an
/// accessibility element which one it holds, once that pose has been presented
/// (`BenchRunner.checkpointSignal`). The test waits until the app reports checkpoint n held,
/// takes the screenshot, and reads the signal again: the shot counts only if the app still held
/// n, so it shows n. A checkpoint the test did not see held (the app moved past it, or reported
/// another scene or count) fails the test; nothing is skipped or renamed. The indices the app
/// reported are attached as `<scene>_<density>_checkpoints` (JSON), which `capture-checkpoints`
/// checks again (`image_compare.checkpoint_index_problems`).
final class CheckpointCaptureUITests: XCTestCase {
    static let signalIdentifier = "w3d-checkpoint-signal"
    /// How long to wait for the app to report one checkpoint held (startup included for the first).
    static let heldTimeoutSeconds: TimeInterval = 60.0
    static let pollIntervalSeconds: TimeInterval = 0.05

    /// `W3D-CP scene=S09 density=1x index=3 count=12 state=held` (BenchRunner.checkpointSignalText).
    struct CheckpointSignal: Equatable {
        let scene: String
        let density: String
        let index: Int
        let count: Int
        let state: String

        init?(label: String) {
            var fields: [String: String] = [:]
            for token in label.split(separator: " ").dropFirst() {
                let kv = token.split(separator: "=", maxSplits: 1)
                if kv.count == 2 { fields[String(kv[0])] = String(kv[1]) }
            }
            guard label.hasPrefix("W3D-CP "),
                  let scene = fields["scene"], let density = fields["density"],
                  let index = fields["index"].flatMap(Int.init), let count = fields["count"].flatMap(Int.init),
                  let state = fields["state"]
            else { return nil }
            self.scene = scene
            self.density = density
            self.index = index
            self.count = count
            self.state = state
        }
    }

    @MainActor
    func testCaptureS09Checkpoints() throws {
        try captureScene(scene: "S09", density: "1x", checkpointCount: 12)
    }

    @MainActor
    func testCaptureS02Checkpoints() throws {
        try captureScene(scene: "S02", density: "default", checkpointCount: 4)
    }

    @MainActor
    func testCaptureS07Checkpoints() throws {
        try captureScene(scene: "S07", density: "16", checkpointCount: 1)
    }

    @MainActor
    private func captureScene(scene: String, density: String, checkpointCount: Int) throws {
        let app = XCUIApplication()
        app.launchArguments = [
            "--scene", scene,
            "--density", density,
            "--mode", "checkpoints",
            "--checkpoint-dwell", "3.5",
            "--run-id", "uitest-\(scene)-\(density)",
        ]
        app.launch()
        let element = app.staticTexts[Self.signalIdentifier]
        XCTAssertTrue(element.waitForExistence(timeout: Self.heldTimeoutSeconds), "the app shows no checkpoint signal (\(Self.signalIdentifier))")

        var shots: [[String: Any]] = []
        var failure: String?
        capture: for expected in 1...checkpointCount {
            let before: CheckpointSignal
            switch waitForHeld(element, scene: scene, density: density, count: checkpointCount, index: expected) {
            case .success(let signal):
                before = signal
            case .failure(let why):
                failure = why.description
                break capture
            }
            let shot = XCUIScreen.main.screenshot()
            let afterLabel = element.label
            let after = CheckpointSignal(label: afterLabel)
            shots.append([
                "expected": expected,
                "reported_before": before.index,
                "reported_after": after?.index ?? -1,
                "state_after": after?.state ?? afterLabel,
            ])
            guard after == before else {
                failure = "checkpoint \(expected): the app moved on while the screenshot was taken (now \(afterLabel))"
                break capture
            }
            let attachment = XCTAttachment(screenshot: shot)
            attachment.name = String(format: "%@_%@_CP%02d", scene, density, before.index)
            attachment.lifetime = .keepAlways
            add(attachment)
        }
        // The indices the app reported, attached even when the capture failed.
        let record: [String: Any] = ["scene": scene, "density": density, "count": checkpointCount, "shots": shots]
        let data = try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys])
        let indices = XCTAttachment(data: data, uniformTypeIdentifier: "public.json")
        indices.name = "\(scene)_\(density)_checkpoints"
        indices.lifetime = .keepAlways
        add(indices)
        if let failure {
            XCTFail(failure)
        }
    }

    /// Polls the signal until the app reports checkpoint `index` of this scene held. Fails if the
    /// app reports another scene or count, a later checkpoint or the end (`index` was missed), or
    /// does not reach it in time.
    @MainActor
    private func waitForHeld(_ element: XCUIElement, scene: String, density: String, count: Int, index: Int) -> Result<CheckpointSignal, CaptureFailure> {
        let deadline = Date().addingTimeInterval(Self.heldTimeoutSeconds)
        var last = ""
        while Date() < deadline {
            last = element.exists ? element.label : "(no signal)"
            if let signal = CheckpointSignal(label: last) {
                if signal.scene != scene || signal.density != density || signal.count != count {
                    return .failure(CaptureFailure("checkpoint \(index): the app reports \(last), not \(scene) \(density) with \(count) checkpoints"))
                }
                if signal.index == index && signal.state == "held" {
                    return .success(signal)
                }
                if signal.index > index || signal.state == "done" {
                    return .failure(CaptureFailure("checkpoint \(index) missed: the app reports \(last)"))
                }
            }
            Thread.sleep(forTimeInterval: Self.pollIntervalSeconds)
        }
        return .failure(CaptureFailure("checkpoint \(index) not held within \(Self.heldTimeoutSeconds) s (last signal: \(last))"))
    }
}

struct CaptureFailure: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}
