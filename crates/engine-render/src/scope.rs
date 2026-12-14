//! Error-scope helper: runs device work and returns the validation or
//! internal error it raised instead of letting it reach the uncaptured
//! error handler (which panics by default).

/// Runs `f` inside validation and internal error scopes. On native
/// backends the scopes resolve immediately, so this never blocks on GPU
/// work.
pub(crate) fn capture<T>(device: &wgpu::Device, f: impl FnOnce() -> T) -> (T, Option<String>) {
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let value = f();
    // Scopes are popped in reverse order of creation.
    let validation = pollster::block_on(validation.pop());
    let oom = pollster::block_on(oom.pop());
    let internal = pollster::block_on(internal.pop());
    let error = validation.or(oom).or(internal).map(|e| e.to_string());
    (value, error)
}
