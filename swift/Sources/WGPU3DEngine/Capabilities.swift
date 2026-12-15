import Foundation
import WGPU3DEngineFFI

/// What the linked library has compiled in (`W3DCapability`, read with
/// `w3d_library_capabilities`): the experimental Metal features of this build. A fact of the build
/// (its features and target), fixed for the process and independent of the ABI revision; whether
/// the device can run a capability is still decided at run time.
///
/// Without a capability the matching API still exists: ``Engine/setNativeHooks(_:)`` and
/// ``Engine/makeShader(wgsl:mslFragment:name:)`` throw
/// ``EngineError/Code-swift.enum/unsupported``, and
/// ``RenderFeatures/orderIndependentTransparency`` is accepted and ignored
/// (``Engine/effectiveRenderFeatures`` reports it ``RenderFeatureStatus/unsupportedBuild``).
///
/// ``nativeMetal`` and ``mslFragment`` are the trusted tiers of the engine's extensions (see
/// "Trust tier" in ``NativeMetalHooks``).
public struct LibraryCapabilities: OptionSet, Hashable, Sendable {
    public let rawValue: UInt32

    public init(rawValue: UInt32) {
        self.rawValue = rawValue
    }

    /// Native Metal hooks (``NativeMetalHooks``): Apple platforms, the simulator included, in a
    /// build with the `experimental-metal` feature (the default).
    public static let nativeMetal = LibraryCapabilities(
        rawValue: W3D_CAPABILITY_NATIVE_METAL.rawValue)
    /// Shaders with a Metal Shading Language fragment stage: as ``nativeMetal``, but not in the
    /// iOS simulator.
    public static let mslFragment = LibraryCapabilities(
        rawValue: W3D_CAPABILITY_MSL_FRAGMENT.rawValue)
    /// ``RenderFeatures/orderIndependentTransparency``: as ``mslFragment``. It still needs an
    /// Apple GPU at run time.
    public static let orderIndependentTransparency = LibraryCapabilities(
        rawValue: W3D_CAPABILITY_ORDER_INDEPENDENT_TRANSPARENCY.rawValue)
}

extension EngineHost {
    /// What the linked library has compiled in (`w3d_library_capabilities`). Constant for the
    /// process; needs no host. Any thread.
    public nonisolated static var capabilities: LibraryCapabilities {
        LibraryCapabilities(rawValue: w3d_library_capabilities())
    }
}
