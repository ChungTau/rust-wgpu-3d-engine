import XCTest

/// Captures compositor screenshots via XCUIScreen at deterministic checkpoints for S02 and S09.
final class CheckpointCaptureUITests: XCTestCase {
    @MainActor
    func testCaptureS09Checkpoints() throws {
        try captureScene(scene: "S09", density: "1x", checkpointCount: 12)
    }

    @MainActor
    func testCaptureS02Checkpoints() throws {
        try captureScene(scene: "S02", density: "default", checkpointCount: 4)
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

        // Wait for startup (~0.37s) so first capture lands dead-center inside CP01 [0.37s..3.87s]
        Thread.sleep(forTimeInterval: 2.0)
        for index in 0..<checkpointCount {
            let shot = XCUIScreen.main.screenshot()
            let attachment = XCTAttachment(screenshot: shot)
            attachment.name = String(format: "%@_%@_CP%02d", scene, density, index + 1)
            attachment.lifetime = .keepAlways
            add(attachment)
            if index + 1 < checkpointCount {
                Thread.sleep(forTimeInterval: 3.5)
            }
        }
    }
}
