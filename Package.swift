// swift-tools-version: 5.9
//
// Swift package of rust-wgpu-3d-engine.
//
// The binary target is built locally by `tools/build/build-xcframework.sh`; it is never
// committed. Run the script once before `swift build`, `swift test` or opening an app that
// depends on this package.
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
        .binaryTarget(
            name: "WGPU3DEngineFFI",
            path: "build/WGPU3DEngineFFI.xcframework"
        ),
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
