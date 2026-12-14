// swift-tools-version: 5.9
//
// Swift package of rust-wgpu-3d-engine.
//
// The Rust library reaches Swift as the binary target WGPU3DEngineFFI, in one of two forms:
//
// - On `main` (contributors): the XCFramework built locally by
//   `tools/build/build-xcframework.sh`, which is never committed. Run the script once before
//   `swift build`, `swift test` or opening an app that depends on a checkout of this
//   package, and again after changing the Rust code.
// - At a release tag `vX.Y.Z` (consumers): the prebuilt XCFramework attached to the GitHub
//   release, downloaded by SwiftPM and checked against its checksum. Depend on a version,
//   for example `.package(url: "https://github.com/ChungTau/rust-wgpu-3d-engine",
//   from: "0.1.0")`; no Rust toolchain is needed. The tag's commit differs from `main` only
//   in the block between the BEGIN/END markers below, written by
//   `tools/release/prepare-release.sh`.
import PackageDescription

let package = Package(
    name: "WGPU3DEngine",
    platforms: [
        .iOS(.v15),
        .macOS(.v12),
    ],
    products: [
        .library(name: "WGPU3DEngine", targets: ["WGPU3DEngine"]),
    ],
    targets: [
        // The C ABI (`include/w3d_engine.h`) and the Rust static library, one slice per platform.
        // BEGIN binary-target: release v0.1.0, the XCFramework attached to the GitHub release.
        // Written by tools/release/prepare-release.sh; on `main` this block is the local build.
        .binaryTarget(
            name: "WGPU3DEngineFFI",
            url: "https://github.com/ChungTau/rust-wgpu-3d-engine/releases/download/v0.1.0/WGPU3DEngineFFI.xcframework.zip",
            checksum: "7e8664711101807ba2ff19a82e682fb71b312ffd1e76f9d2d9be210afba2640e"
        ),
        // END binary-target
        .target(
            name: "WGPU3DEngine",
            dependencies: ["WGPU3DEngineFFI"],
            path: "swift/Sources/WGPU3DEngine",
            linkerSettings: [
                // What the Rust static library needs, beyond libSystem and libobjc (which every
                // Swift target links). Linking it alone leaves these undefined:
                // MTLCreateSystemDefaultDevice (wgpu's Metal backend),
                .linkedFramework("Metal"),
                // CGColorSpaceCreateWithName and the kCGColorSpace* names (surface colour space),
                .linkedFramework("CoreGraphics"),
                // CFRetain, CFRelease, CFData*, CFURL* (CoreFoundation, re-exported) and
                // NSKeyValueChangeNewKey.
                .linkedFramework("Foundation"),
                // No link-time symbol, but CAMetalLayer is looked up by name at run time.
                .linkedFramework("QuartzCore"),
            ]
        ),
        .testTarget(
            name: "WGPU3DEngineTests",
            dependencies: ["WGPU3DEngine", "WGPU3DEngineFFI"],
            path: "swift/Tests/WGPU3DEngineTests"
        ),
    ]
)
