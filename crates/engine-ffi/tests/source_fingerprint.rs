//! The source-fingerprint marker (`src/source_fingerprint.rs`) is the same file in every
//! workspace crate that goes into the XCFramework, and each of them compiles it.
//! tools/build/verify-slice-fingerprint.sh expects exactly these four crates' markers.

use std::path::{Path, PathBuf};

const CRATES: [&str; 4] = ["engine-core", "engine-render", "engine-ios", "engine-ffi"];

fn crates_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .to_path_buf()
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

#[test]
fn source_fingerprint_files_are_identical() {
    let dir = crates_dir();
    let first = read(&dir.join(CRATES[0]).join("src/source_fingerprint.rs"));
    assert!(
        first.contains("\"w3d-source-fingerprint:\""),
        "marker prefix"
    );
    assert!(first.contains("option_env!(\"W3D_SOURCE_FINGERPRINT\")"));
    assert!(first.contains("#[used]"));
    for name in &CRATES[1..] {
        let other = read(&dir.join(name).join("src/source_fingerprint.rs"));
        assert!(
            other == first,
            "crates/{name}/src/source_fingerprint.rs differs from crates/{}'s",
            CRATES[0]
        );
    }
}

#[test]
fn every_crate_compiles_its_marker() {
    let dir = crates_dir();
    for name in CRATES {
        let lib = read(&dir.join(name).join("src/lib.rs"));
        let count = lib
            .lines()
            .filter(|line| line.trim() == "mod source_fingerprint;")
            .count();
        assert_eq!(
            count, 1,
            "crates/{name}/src/lib.rs: `mod source_fingerprint;` lines"
        );
    }
}
