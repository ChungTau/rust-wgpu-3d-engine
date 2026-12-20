//! Offline compiler and verifier for native streamed texture packs.

mod cli;
mod contract;
mod converter;
mod fixture;
mod local_source;
mod policy;
mod publish;
mod report;

#[path = "main/compile.rs"]
mod compile;

use std::{fmt::Display, process::ExitCode};

use engine_render::streaming::manifest::Limits;

use contract::{Failure, Fault, Outcome};

fn main() -> ExitCode {
    match run(std::env::args_os().skip(1)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            let mut detail: String = error
                .detail
                .chars()
                .take(1024)
                .map(|ch| {
                    if ch.is_control() && !matches!(ch, '\n' | '\t') {
                        '�'
                    } else {
                        ch
                    }
                })
                .collect();
            if detail.len() < error.detail.len() {
                detail.push('…');
            }
            eprintln!("texture-compiler {:?}: {detail}", error.kind);
            ExitCode::from(match error.kind {
                Fault::Usage => 2,
                Fault::Source | Fault::Profile => 3,
                Fault::Limit | Fault::Io | Fault::Verify | Fault::ChildFootprint(_) => 4,
                Fault::MissingTool
                | Fault::Unsupported
                | Fault::Timeout
                | Fault::Process
                | Fault::InvalidOutput
                | Fault::Quality
                | Fault::RequiredFormat => 5,
            })
        }
    }
}

fn run(args: impl IntoIterator<Item = std::ffi::OsString>) -> Outcome<()> {
    match cli::parse(args)? {
        cli::Command::Help => {
            println!("{}", cli::HELP);
            Ok(())
        }
        cli::Command::Compile(command) => compile::run(*command),
        cli::Command::Fixture { out, size, paged } => {
            if paged {
                fixture::generate_paged(&out, size)
            } else {
                fixture::generate(&out, size)
            }
        }
        cli::Command::Inspect { pack, verify } => {
            publish::CheckedPack::open(&pack, Limits::default())?
                .print(std::io::stdout().lock(), verify)
        }
    }
}

fn fail(kind: Fault, detail: impl Display) -> Failure {
    Failure {
        kind,
        detail: detail.to_string(),
    }
}

fn reserve<T>(size: usize) -> Outcome<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(size)
        .map_err(|err| fail(Fault::Limit, err))?;
    Ok(values)
}

#[cfg(test)]
struct TestDirectory(std::path::PathBuf);

#[cfg(test)]
impl TestDirectory {
    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

#[cfg(test)]
impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
fn test_dir() -> TestDirectory {
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir();
    loop {
        let index = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = root.join(format!(
            "w3d-r7-frontend-test-{}-{index}",
            std::process::id()
        ));
        match std::fs::create_dir(&path) {
            Ok(()) => return TestDirectory(path),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => panic!("could not create test directory: {err}"),
        }
    }
}
