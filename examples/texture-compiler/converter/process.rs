use std::{
    ffi::CStr,
    fs::{self, File, OpenOptions},
    io::{self, Read},
    os::unix::{
        ffi::OsStrExt,
        fs::{MetadataExt, OpenOptionsExt},
        io::AsRawFd,
        process::{CommandExt, ExitStatusExt},
    },
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    thread,
    time::{Duration, Instant},
};

use super::{fail, recipe::Spec, reserve};
use crate::contract::{Fault, Outcome};

const LOG_CAP: usize = 64 * 1024;

pub(super) struct PrivateDir(PathBuf);

impl PrivateDir {
    pub(super) fn new() -> Outcome<Self> {
        #[cfg(target_os = "macos")]
        let mut template = *b"/private/tmp/w3d-texture.XXXXXXXX\0";
        #[cfg(not(target_os = "macos"))]
        let mut template = *b"/tmp/w3d-texture.XXXXXXXX\0";
        // mkdtemp atomically creates a fresh 0700 directory. The buffer is
        // writable, NUL-terminated and remains alive for the returned name.
        let path = unsafe { libc::mkdtemp(template.as_mut_ptr().cast()) };
        if path.is_null() {
            return Err(file_error(
                "create private converter directory",
                io::Error::last_os_error(),
            ));
        }
        // On success mkdtemp returns the input buffer and keeps its terminator.
        let bytes = unsafe { CStr::from_ptr(path) }.to_bytes();
        Ok(Self(PathBuf::from(std::ffi::OsStr::from_bytes(bytes))))
    }

    pub(super) fn path(&self) -> &Path {
        &self.0
    }

    pub(super) fn create(&self, name: &str) -> Outcome<File> {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(self.0.join(name))
            .map_err(|error| file_error("open private staging file", error))
    }

    pub(super) fn output_len(&self, name: &str) -> Option<u64> {
        let metadata = fs::symlink_metadata(self.0.join(name)).ok()?;
        metadata.is_file().then_some(metadata.len())
    }

    pub(super) fn read_ktx(&self, name: &str, spec: &Spec) -> Outcome<Vec<u8>> {
        let malformed = |error| fail(Fault::InvalidOutput, format!("read {name}: {error}"));
        let mut file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(self.0.join(name))
            .map_err(malformed)?;
        let meta = file.metadata().map_err(malformed)?;
        let len = meta.len();
        if !meta.is_file()
            || meta.nlink() != 1
            || meta.mode() & 0o077 != 0
            || len < Spec::INDEX_END as u64
            || len > spec.max_file
        {
            return Err(fail(
                Fault::InvalidOutput,
                format!("unexpected size or type for {name}"),
            ));
        }
        let mut header = [0; Spec::INDEX_END];
        file.read_exact(&mut header).map_err(malformed)?;
        spec.check_header(&header, len)?;
        let mut bytes = reserve(len as usize)?;
        bytes.extend_from_slice(&header);
        bytes.resize(len as usize, 0);
        file.read_exact(&mut bytes[Spec::INDEX_END..])
            .map_err(malformed)?;
        let mut end = [0; 1];
        if file.read(&mut end).map_err(malformed)? != 0
            || file.metadata().map_err(malformed)?.len() != len
        {
            return Err(fail(
                Fault::InvalidOutput,
                format!("{name} changed length during read"),
            ));
        }
        Ok(bytes)
    }
}

impl Drop for PrivateDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(super) struct FootprintExcess {
    pub(super) sampled: u64,
    pub(super) allowance: u64,
}

pub(super) struct Run {
    pub(super) status: Option<ExitStatus>,
    pub(super) stdout: Vec<u8>,
    pub(super) stderr: Vec<u8>,
    pub(super) result: Outcome<()>,
    pub(super) footprint_excess: Option<FootprintExcess>,
}

pub(super) fn run(
    program: &Path,
    args: &[String],
    dir: &PrivateDir,
    file_limit: u64,
    footprint: u64,
    deadline: Instant,
) -> Run {
    let mut run = Run {
        status: None,
        stdout: Vec::new(),
        stderr: Vec::new(),
        result: Ok(()),
        footprint_excess: None,
    };
    run.result = run_child(
        program, args, dir, file_limit, footprint, deadline, &mut run,
    );
    run
}

fn run_child(
    program: &Path,
    args: &[String],
    dir: &PrivateDir,
    file_limit: u64,
    footprint: u64,
    deadline: Instant,
    run: &mut Run,
) -> Outcome<()> {
    if Instant::now() >= deadline {
        return Err(fail(
            Fault::Timeout,
            "TextureConverter deadline exhausted before launch",
        ));
    }
    let mut command = Command::new(program);
    command
        .args(args)
        .current_dir(dir.path())
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("HOME", dir.path())
        .env("TMPDIR", dir.path())
        .env("LANG", "C")
        .env("LC_ALL", "C")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0);
    // Only async-signal-safe Unix operations run here, between fork and exec.
    // Limits and umask affect only the child and any of its descendants.
    unsafe {
        command.pre_exec(move || {
            libc::umask(0o077);
            let mut limit = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            if libc::getrlimit(libc::RLIMIT_FSIZE, &mut limit) != 0 {
                return Err(io::Error::last_os_error());
            }
            // Keep an inherited, stricter limit in force.
            limit.rlim_cur = limit.rlim_cur.min(file_limit as libc::rlim_t);
            limit.rlim_max = limit.rlim_cur;
            let no_core = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            if libc::setrlimit(libc::RLIMIT_FSIZE, &limit) != 0
                || libc::setrlimit(libc::RLIMIT_CORE, &no_core) != 0
            {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let mut child = ChildGuard(Some(
        command
            .spawn()
            .map_err(|error| file_error("launch offline tool", error))?,
    ));
    let child_process = child.0.as_mut().expect("launched child");
    let mut stdout = child_process.stdout.take().expect("piped stdout");
    let mut stderr = child_process.stderr.take().expect("piped stderr");
    nonblocking(&stdout)?;
    nonblocking(&stderr)?;
    run.stdout = reserve(LOG_CAP)?;
    run.stderr = reserve(LOG_CAP)?;
    loop {
        drain(&mut stdout, &mut run.stdout)?;
        drain(&mut stderr, &mut run.stderr)?;
        let status = child_process
            .try_wait()
            .map_err(|error| file_error("wait for offline tool", error))?;
        if let Some(status) = status {
            // Read available final bytes after exit. No pipe read can wait on a
            // descendant holding a descriptor open.
            child.0 = None;
            run.status = Some(status);
            drain(&mut stdout, &mut run.stdout)?;
            drain(&mut stderr, &mut run.stderr)?;
            if status.success() {
                return Ok(());
            }
            if status.signal() == Some(libc::SIGXFSZ) {
                return Err(fail(
                    Fault::Limit,
                    "offline tool exceeded its output file limit",
                ));
            }
            return Err(fail(
                Fault::Process,
                format!("offline tool exited with {status}"),
            ));
        }
        if let Some(excess) = check_footprint(child_process.id(), footprint)? {
            run.footprint_excess = Some(excess);
            return Err(fail(
                Fault::Limit,
                "offline tool exceeded its physical memory allowance",
            ));
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(fail(Fault::Timeout, "offline tool exceeded its deadline"));
        }
        thread::sleep((deadline - now).min(Duration::from_millis(5)));
    }
}

struct ChildGuard(Option<Child>);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(child) = &mut self.0 {
            // The dedicated process group ID is the still-unreaped child's
            // PID. A negative PID signals that group, including helpers.
            unsafe { libc::kill(-(child.id() as libc::pid_t), libc::SIGKILL) };
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[cfg(target_os = "macos")]
fn check_footprint(pid: u32, limit: u64) -> Outcome<Option<FootprintExcess>> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage_info_v0>::uninit();
    // Flavor V0 writes a struct of that exact size on success. The PID is
    // the child we launched and have not yet reaped.
    let code = unsafe {
        libc::proc_pid_rusage(
            pid as libc::pid_t,
            libc::RUSAGE_INFO_V0,
            usage.as_mut_ptr().cast(),
        )
    };
    if code != 0 {
        let error = io::Error::last_os_error();
        if error.raw_os_error() == Some(libc::ESRCH) {
            return Ok(None);
        }
        return Err(file_error("query offline tool footprint", error));
    }
    let sampled = unsafe { usage.assume_init() }.ri_phys_footprint;
    Ok(footprint_excess(sampled, limit))
}

#[cfg(target_os = "macos")]
pub(super) fn footprint_excess(sampled: u64, allowance: u64) -> Option<FootprintExcess> {
    (sampled > allowance).then_some(FootprintExcess { sampled, allowance })
}

#[cfg(not(target_os = "macos"))]
fn check_footprint(_: u32, _: u64) -> Outcome<Option<FootprintExcess>> {
    Ok(None)
}

fn nonblocking(pipe: &impl AsRawFd) -> Outcome<()> {
    // fcntl only changes status flags on the live parent-side pipe descriptor.
    let fd = pipe.as_raw_fd();
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags == -1 || unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } == -1 {
        return Err(file_error(
            "configure bounded tool diagnostics",
            io::Error::last_os_error(),
        ));
    }
    Ok(())
}

fn drain(pipe: &mut impl Read, captured: &mut Vec<u8>) -> Outcome<()> {
    let mut buffer = [0; 4096];
    loop {
        match pipe.read(&mut buffer) {
            Ok(0) => return Ok(()),
            Ok(count) => {
                let kept = count.min(LOG_CAP - captured.len());
                captured.extend_from_slice(&buffer[..kept]);
                if kept != count {
                    return Err(fail(
                        Fault::Limit,
                        "offline tool exceeded its diagnostic byte limit",
                    ));
                }
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => return Ok(()),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(file_error("read offline tool diagnostics", error)),
        }
    }
}

fn file_error(context: &str, error: io::Error) -> crate::contract::Failure {
    fail(Fault::Io, format!("{context}: {error}"))
}
