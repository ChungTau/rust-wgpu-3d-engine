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

/// Observations about a particular renderer device, separate from library build flags.
public struct RendererCapabilities: Equatable, Sendable {
    public let maxTextureDimension2D: UInt32
    public let maxStorageBufferBindingSize: UInt64
    public let timestampQueries: Bool
    public let passthroughShaders: Bool
    public let ordinaryGPURetirement: Bool

    init(_ value: W3DRendererCapabilities) {
        maxTextureDimension2D = value.max_texture_dimension_2d
        maxStorageBufferBindingSize = value.max_storage_buffer_binding_size
        timestampQueries = value.device_flags & W3D_PROFILE_DEVICE_TIMESTAMPS != 0
        passthroughShaders = value.device_flags & W3D_PROFILE_DEVICE_PASSTHROUGH_SHADERS != 0
        ordinaryGPURetirement = value.device_flags & W3D_PROFILE_DEVICE_GPU_RETIREMENT != 0
    }
}
