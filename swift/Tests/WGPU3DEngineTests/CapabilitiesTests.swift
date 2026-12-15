import WGPU3DEngineFFI
import XCTest
@testable import WGPU3DEngine

final class CapabilitiesTests: XCTestCase {
    func testCapabilitiesMatchTheBuild() {
        let capabilities = EngineHost.capabilities
        let known: LibraryCapabilities = [.nativeMetal, .mslFragment, .orderIndependentTransparency]
        XCTAssertTrue(capabilities.subtracting(known).isEmpty, "only known bits")
        // The package's XCFramework is built with the experimental-metal feature (the default).
        XCTAssertTrue(capabilities.contains(.nativeMetal))
        #if targetEnvironment(simulator)
        // The simulator's GPU runs neither MSL fragment stages nor order-independent transparency.
        XCTAssertFalse(capabilities.contains(.mslFragment))
        XCTAssertFalse(capabilities.contains(.orderIndependentTransparency))
        #else
        XCTAssertTrue(capabilities.contains(.mslFragment))
        XCTAssertTrue(capabilities.contains(.orderIndependentTransparency))
        #endif
        // A constant of the build, independent of the ABI revision.
        XCTAssertEqual(EngineHost.capabilities, capabilities)
        XCTAssertEqual(capabilities.rawValue, w3d_library_capabilities())
        XCTAssertEqual(EngineHost.abiVersion, EngineHost.headerABIVersion)
    }

    func testCapabilitiesCanBeReadOffTheMainThread() {
        let read = expectation(description: "read on another thread")
        let expected = EngineHost.capabilities.rawValue
        DispatchQueue.global().async {
            XCTAssertEqual(EngineHost.capabilities.rawValue, expected)
            read.fulfill()
        }
        wait(for: [read], timeout: 5)
    }
}
