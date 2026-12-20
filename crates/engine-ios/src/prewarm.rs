//! Start Metal's compiler service while the UI thread is still bringing up the app.
use std::ffi::{OsStr, c_int, c_uint};
use std::thread;

use objc2::rc::autoreleasepool;
use objc2_foundation::NSString;
use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};

const QOS_CLASS_UTILITY: c_uint = 0x11;
const SOURCE: &str =
    "#include <metal_stdlib>\nvertex metal::float4 w3d_prewarm() { return metal::float4(0.0); }";

unsafe extern "C" {
    fn pthread_set_qos_class_self_np(class: c_uint, relative_priority: c_int) -> c_int;
}

/// Called only after the process's first successful configuration. Both spawn and compile are
/// best-effort. Compiling a library needs no command queue, command buffer or drawable.
pub(crate) fn start() {
    if std::env::var_os("W3D_PREWARM").as_deref() == Some(OsStr::new("0")) {
        return;
    }
    let _ = thread::Builder::new()
        .name("w3d-prewarm".to_owned())
        .spawn(|| {
            // SAFETY: no pointers; this changes only the calling thread's QoS.
            unsafe { pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0) };
            autoreleasepool(|_| {
                if let Some(device) = MTLCreateSystemDefaultDevice() {
                    let source = NSString::from_str(SOURCE);
                    let _ = device.newLibraryWithSource_options_error(&source, None);
                }
            });
        });
}
