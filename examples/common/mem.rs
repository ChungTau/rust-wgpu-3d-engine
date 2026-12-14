//! Process memory statistics (resident set size).

/// The current resident set size of this process in bytes, if the platform
/// exposes it (macOS: `proc_pidinfo`, Linux: `/proc/self/statm`).
pub fn resident_set_size() -> Option<u64> {
    imp::resident_set_size()
}

/// Formats a byte count as MiB with one decimal.
pub fn format_mib(bytes: u64) -> String {
    format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0))
}

#[cfg(target_os = "macos")]
mod imp {
    #[allow(unsafe_code)]
    pub fn resident_set_size() -> Option<u64> {
        let mut info = std::mem::MaybeUninit::<libc::proc_taskinfo>::zeroed();
        let size = std::mem::size_of::<libc::proc_taskinfo>() as libc::c_int;
        // SAFETY: `info` is a writable buffer of exactly `size` bytes and
        // PROC_PIDTASKINFO fills a `proc_taskinfo`; the call does not keep
        // the pointer.
        let written = unsafe {
            libc::proc_pidinfo(
                libc::getpid(),
                libc::PROC_PIDTASKINFO,
                0,
                info.as_mut_ptr().cast(),
                size,
            )
        };
        if written != size {
            return None;
        }
        // SAFETY: the kernel filled all `size` bytes (checked above), and
        // the struct was zero-initialised before.
        let info = unsafe { info.assume_init() };
        Some(info.pti_resident_size)
    }
}

#[cfg(target_os = "linux")]
mod imp {
    #[allow(unsafe_code)]
    pub fn resident_set_size() -> Option<u64> {
        let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
        let pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
        // SAFETY: sysconf has no preconditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        u64::try_from(page).ok().map(|page| pages * page)
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
mod imp {
    pub fn resident_set_size() -> Option<u64> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_a_plausible_size_where_supported() {
        if cfg!(any(target_os = "macos", target_os = "linux")) {
            let rss = resident_set_size().expect("rss");
            assert!(rss > 1024 * 1024, "{rss}");
        }
        assert_eq!(format_mib(3 * 1024 * 1024 / 2), "1.5 MiB");
    }
}
