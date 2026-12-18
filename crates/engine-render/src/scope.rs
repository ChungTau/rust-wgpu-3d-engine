//! Error-scope helpers run device work and return captured errors
//! instead of letting them reach the uncaptured
//! error handler (which panics by default).

/// Runs `f` inside validation, out-of-memory and internal error scopes. On native
/// backends the scopes resolve immediately, so this never blocks on GPU
/// work.
pub(crate) fn capture<T>(device: &wgpu::Device, f: impl FnOnce() -> T) -> (T, Option<String>) {
    let (value, [validation, oom, internal]) = capture_errors(device, f);
    let error = validation.or(oom).or(internal).map(|e| e.to_string());
    (value, error)
}

/// Captures all three kinds so callers can distinguish a validation rejection
/// from an allocation or backend failure, even when both kinds are reported.
pub(crate) fn capture_errors<T>(
    device: &wgpu::Device,
    f: impl FnOnce() -> T,
) -> (T, [Option<wgpu::Error>; 3]) {
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let value = f();
    // Scopes are popped in reverse order of creation.
    let validation = pollster::block_on(validation.pop());
    let oom = pollster::block_on(oom.pop());
    let internal = pollster::block_on(internal.pop());
    (value, [validation, oom, internal])
}
