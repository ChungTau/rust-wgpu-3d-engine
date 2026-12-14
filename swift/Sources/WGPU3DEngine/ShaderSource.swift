import WGPU3DEngineFFI

/// WGSL sources shipped with the package.
public enum ShaderSource {
    /// The prelude for custom material shaders: the engine's frame globals
    /// (`@group(0) @binding(0)`), the per-instance vertex inputs (locations 11...15) and the
    /// helpers `instance_model`, `normal_matrix`, `safe_normalize`, `linear_to_srgb` and
    /// `encode_output` that the built-in shaders use.
    ///
    /// The engine does not prepend anything to a custom shader; start the source with this
    /// string: `try engine.makeShader(wgsl: ShaderSource.prelude + mySource)`.
    ///
    /// Read once from the linked library (`w3d_shader_prelude`), so it is always the prelude
    /// that library compiles its own shaders against. Any thread.
    public static let prelude: String = readCString { buffer, capacity in
        w3d_shader_prelude(buffer, capacity)
    } ?? ""
}
