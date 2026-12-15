//! `include/w3d_engine.h` and this crate agree: every function, every constant, and the size,
//! alignment and field offsets of every structure. The layout is measured by a C compiler; the
//! header alone must also compile as strict C99 and as C++. Without a C compiler those parts are
//! skipped with a message, and the textual checks still run.
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use engine_ffi::{ALL_CONSTANTS, ALL_ENUMS, ALL_LAYOUTS};

fn header_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../include/w3d_engine.h")
}

fn header() -> String {
    std::fs::read_to_string(header_path()).expect("the header")
}

/// The header without its comments.
fn code(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(start) = rest.find("/*") {
        out.push_str(&rest[..start]);
        let end = rest[start..].find("*/").expect("a closed comment");
        rest = &rest[start + end + 2..];
    }
    out.push_str(rest);
    out.lines()
        .map(|line| line.split("//").next().unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n")
}

fn is_ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// The names of the functions the header declares.
fn header_functions(code: &str) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    let mut rest = code;
    while let Some(start) = rest.find("w3d_") {
        let before = rest[..start].chars().last();
        let name: String = rest[start..].chars().take_while(|c| is_ident(*c)).collect();
        let after = rest[start + name.len()..].trim_start();
        if !before.is_some_and(is_ident) && after.starts_with('(') {
            names.insert(name.clone());
        }
        rest = &rest[start + name.len()..];
    }
    names
}

fn parse_number(text: &str) -> u64 {
    let text = text.trim().trim_end_matches(['u', 'U', 'l', 'L']);
    match text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        Some(hex) => u64::from_str_radix(hex, 16).expect(text),
        None => text.parse().expect(text),
    }
}

/// `typedef <kind> NAME { body } NAME;` blocks: name and body.
fn blocks(code: &str, kind: &str) -> Vec<(String, String)> {
    let mut found = Vec::new();
    let opening = format!("typedef {kind} ");
    let mut rest = code;
    while let Some(start) = rest.find(&opening) {
        let after = &rest[start + opening.len()..];
        let name: String = after.chars().take_while(|c| is_ident(*c)).collect();
        let open = after.find('{').expect("a body");
        let close = after.find('}').expect("a body");
        found.push((name, after[open + 1..close].to_owned()));
        rest = &after[close..];
    }
    found
}

/// Every constant of the header: enumerators and `#define`d values.
fn header_constants(text: &str, code: &str) -> BTreeMap<String, u64> {
    let mut constants = BTreeMap::new();
    for (_, body) in blocks(code, "enum") {
        for entry in body.split(',') {
            let (name, value) = entry.split_once('=').expect("explicit values");
            constants.insert(name.trim().to_owned(), parse_number(value));
        }
    }
    for line in text.lines() {
        let Some(define) = line.strip_prefix("#define ") else {
            continue;
        };
        let (name, value) = define.split_once(' ').unwrap_or((define, ""));
        if name == "W3D_ENGINE_H" || value.is_empty() {
            continue;
        }
        // The last number of the line: `1u`, or the hex inside `UINT64_C(...)`.
        let number = value
            .split(|c: char| !c.is_ascii_hexdigit() && c != 'x' && c != 'u')
            .rfind(|token| token.starts_with(|c: char| c.is_ascii_digit()))
            .expect(line);
        constants.insert(name.to_owned(), parse_number(number));
    }
    constants
}

/// Every structure of the header with its field names, in order.
fn header_structs(code: &str) -> Vec<(String, Vec<String>)> {
    blocks(code, "struct")
        .into_iter()
        .map(|(name, body)| {
            let fields = body
                .split(';')
                .map(str::trim)
                .filter(|field| !field.is_empty())
                .map(|field| {
                    let declarator = field.split('[').next().unwrap_or_default();
                    declarator
                        .rsplit(|c: char| !is_ident(c))
                        .find(|token| !token.is_empty())
                        .expect(field)
                        .to_owned()
                })
                .collect();
            (name, fields)
        })
        .collect()
}

/// Every `.rs` file under `folder`, at any depth, sorted.
fn rust_files(folder: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut folders = vec![folder.to_owned()];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                files.push(path);
            }
        }
    }
    files.sort();
    files
}

/// The `#[no_mangle] extern "C"` functions of the crate's sources, in every folder. Panics on an
/// exported-looking function without `#[no_mangle]`.
fn rust_functions() -> BTreeSet<String> {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut names = BTreeSet::new();
    let files = rust_files(&folder);
    assert!(
        files.iter().any(|path| path.ends_with("scene/mesh.rs")),
        "the scene folder is read"
    );
    for path in files {
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        for (index, line) in lines.iter().enumerate() {
            let Some((_, rest)) = line.split_once("extern \"C\" fn w3d_") else {
                continue;
            };
            let name: String = format!("w3d_{rest}")
                .chars()
                .take_while(|c| is_ident(*c))
                .collect();
            assert!(
                index > 0 && lines[index - 1].trim() == "#[no_mangle]",
                "{}:{}: {name} without #[no_mangle]",
                path.display(),
                index + 1
            );
            assert!(
                line.trim_start().starts_with("pub "),
                "{name} is not public"
            );
            assert!(names.insert(name.clone()), "{name} twice");
        }
    }
    names
}

#[test]
fn every_function_is_defined_and_every_definition_declared() {
    let declared = header_functions(&code(&header()));
    let defined = rust_functions();
    let missing: Vec<_> = declared.difference(&defined).collect();
    let extra: Vec<_> = defined.difference(&declared).collect();
    assert!(missing.is_empty(), "declared, not defined: {missing:?}");
    assert!(extra.is_empty(), "defined, not declared: {extra:?}");
    println!("{} functions", declared.len());
    assert_eq!(declared.len(), 72, "the header's function count");
}

#[test]
fn the_feature_report_has_its_documented_layout() {
    let (_, size, align, fields) = ALL_LAYOUTS
        .iter()
        .find(|layout| layout.0 == "W3DRenderFeatureReport")
        .expect("W3DRenderFeatureReport");
    assert_eq!((*size, *align), (104, 8), "104 bytes, 8-byte aligned");
    let offsets: Vec<(&str, usize)> = fields.to_vec();
    assert_eq!(
        offsets,
        [
            ("frame", 0),
            ("requested", 8),
            ("resolved", 12),
            ("effective", 16),
            ("pending", 20),
            ("status", 24),
            ("requested_sample_count", 56),
            ("sample_count", 60),
            ("ambient_occlusion", 64),
            ("bloom", 68),
            ("tone_mapping", 72),
            ("reserved", 76),
        ]
    );
}

#[test]
fn the_feature_statuses_are_the_renderers() {
    use engine_render::{FeatureStatus, RenderFeatures};
    let constant = |name: &str| {
        ALL_CONSTANTS
            .iter()
            .find(|(n, _)| *n == name)
            .unwrap_or_else(|| panic!("{name}"))
            .1
    };
    let statuses = [
        ("W3D_FEATURE_STATUS_OFF", FeatureStatus::Off),
        ("W3D_FEATURE_STATUS_ON", FeatureStatus::On),
        ("W3D_FEATURE_STATUS_IMPLIED", FeatureStatus::Implied),
        (
            "W3D_FEATURE_STATUS_UNSUPPORTED_BUILD",
            FeatureStatus::UnsupportedBuild,
        ),
        (
            "W3D_FEATURE_STATUS_UNSUPPORTED_DEVICE",
            FeatureStatus::UnsupportedDevice,
        ),
        (
            "W3D_FEATURE_STATUS_NO_DEPTH_BUFFER",
            FeatureStatus::NoDepthBuffer,
        ),
        ("W3D_FEATURE_STATUS_OVERRIDDEN", FeatureStatus::Overridden),
        (
            "W3D_FEATURE_STATUS_MISSING_PREREQUISITE",
            FeatureStatus::MissingPrerequisite,
        ),
    ];
    for (name, status) in statuses {
        let value = constant(name);
        assert_eq!(value, status as u64, "{name}");
        assert_eq!(
            FeatureStatus::from_u32(value as u32),
            Some(status),
            "{name}"
        );
    }
    // Every status of this version has its constant.
    let listed = ALL_CONSTANTS
        .iter()
        .filter(|(name, _)| name.starts_with("W3D_FEATURE_STATUS_"))
        .count();
    assert_eq!(listed, statuses.len());
    assert_eq!(FeatureStatus::from_u32(statuses.len() as u32), None);
    // The report's status index is the bit index of W3DRenderFeature, whose bits are the
    // renderer's.
    for (name, feature) in [
        (
            "W3D_RENDER_FEATURE_DEPTH_PREPASS",
            RenderFeatures::DEPTH_PREPASS,
        ),
        (
            "W3D_RENDER_FEATURE_OCCLUSION_CULLING",
            RenderFeatures::OCCLUSION_CULLING,
        ),
        (
            "W3D_RENDER_FEATURE_TILED_LIGHTING",
            RenderFeatures::TILED_LIGHTING,
        ),
        (
            "W3D_RENDER_FEATURE_ORDER_INDEPENDENT_TRANSPARENCY",
            RenderFeatures::ORDER_INDEPENDENT_TRANSPARENCY,
        ),
    ] {
        assert_eq!(constant(name), u64::from(feature.bits()), "{name}");
    }
}

#[test]
fn every_constant_matches() {
    let text = header();
    let header = header_constants(&text, &code(&text));
    let rust: BTreeMap<String, u64> = ALL_CONSTANTS
        .iter()
        .map(|(name, value)| ((*name).to_owned(), *value))
        .collect();
    assert_eq!(header, rust);
    let enums: BTreeSet<String> = blocks(&code(&text), "enum")
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    let listed: BTreeSet<String> = ALL_ENUMS.iter().map(|name| (*name).to_owned()).collect();
    assert_eq!(enums, listed);
}

#[test]
fn every_structure_has_the_rust_fields_in_order() {
    let structs = header_structs(&code(&header()));
    let rust: Vec<(String, Vec<String>)> = ALL_LAYOUTS
        .iter()
        .map(|(name, _, _, fields)| {
            let fields = fields
                .iter()
                .map(|(field, _)| (*field).to_owned())
                .collect();
            ((*name).to_owned(), fields)
        })
        .collect();
    assert_eq!(structs, rust);
}

/// The C compiler, or `None` (with a message) if there is none.
fn compiler(name: &str, fallback: &str) -> Option<String> {
    let compiler = std::env::var(name).unwrap_or_else(|_| fallback.to_owned());
    let works = Command::new(&compiler)
        .arg("--version")
        .output()
        .is_ok_and(|output| output.status.success());
    if works {
        Some(compiler)
    } else {
        println!("SKIPPED: no C compiler `{compiler}` ({name} unset or not working)");
        None
    }
}

fn scratch(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("header_conformance");
    std::fs::create_dir_all(&folder).unwrap();
    folder.join(name)
}

fn run(command: &mut Command) -> String {
    let output = command.output().expect("the compiler runs");
    assert!(
        output.status.success(),
        "{command:?}\n{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn the_header_compiles_alone_as_strict_c99_and_as_cpp() {
    let include = header_path().parent().unwrap().to_owned();
    let source = scratch("alone.c");
    std::fs::write(
        &source,
        "#include \"w3d_engine.h\"\nint main(void) { return 0; }\n",
    )
    .unwrap();
    if let Some(cc) = compiler("CC", "cc") {
        run(Command::new(cc)
            .args([
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-Wpedantic",
                "-Werror",
                "-fsyntax-only",
            ])
            .arg("-I")
            .arg(&include)
            .arg(&source));
    }
    let source = scratch("alone.cpp");
    std::fs::write(
        &source,
        "#include \"w3d_engine.h\"\nint main() { return 0; }\n",
    )
    .unwrap();
    if let Some(cxx) = compiler("CXX", "c++") {
        run(Command::new(cxx)
            .args([
                "-std=c++11",
                "-Wall",
                "-Wextra",
                "-Wpedantic",
                "-Werror",
                "-fsyntax-only",
            ])
            .arg("-I")
            .arg(&include)
            .arg(&source));
    }
}

#[test]
fn the_c_compiler_sees_the_rust_layouts_and_values() {
    let Some(cc) = compiler("CC", "cc") else {
        return;
    };
    let mut program = String::from(
        "#include <stdio.h>\n#include <stddef.h>\n#include \"w3d_engine.h\"\nint main(void) {\n",
    );
    for (name, _, _, fields) in ALL_LAYOUTS {
        program.push_str(&format!(
            "    printf(\"struct {name} %zu %zu\\n\", sizeof({name}), _Alignof({name}));\n"
        ));
        for (field, _) in *fields {
            program.push_str(&format!(
                "    printf(\"field {name}.{field} %zu\\n\", offsetof({name}, {field}));\n"
            ));
        }
    }
    for name in ALL_ENUMS {
        program.push_str(&format!(
            "    printf(\"enum {name} %zu\\n\", sizeof({name}));\n"
        ));
    }
    for (name, _) in ALL_CONSTANTS {
        program.push_str(&format!(
            "    printf(\"const {name} %llu\\n\", (unsigned long long)({name}));\n"
        ));
    }
    program.push_str("    return 0;\n}\n");
    let source = scratch("layout.c");
    let binary = scratch("layout");
    std::fs::write(&source, program).unwrap();
    run(Command::new(cc)
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror"])
        .arg("-I")
        .arg(header_path().parent().unwrap())
        .arg(&source)
        .arg("-o")
        .arg(&binary));
    let printed = run(&mut Command::new(&binary));
    let mut seen = 0;
    for line in printed.lines() {
        let parts: Vec<&str> = line.split(' ').collect();
        match parts.as_slice() {
            ["struct", name, size, align] => {
                let (_, rust_size, rust_align, _) =
                    ALL_LAYOUTS.iter().find(|layout| layout.0 == *name).unwrap();
                assert_eq!(size.parse::<usize>().unwrap(), *rust_size, "sizeof {name}");
                assert_eq!(
                    align.parse::<usize>().unwrap(),
                    *rust_align,
                    "alignof {name}"
                );
            }
            ["field", path, offset] => {
                let (name, field) = path.split_once('.').unwrap();
                let (_, _, _, fields) = ALL_LAYOUTS.iter().find(|layout| layout.0 == name).unwrap();
                let rust = fields.iter().find(|(f, _)| *f == field).unwrap().1;
                assert_eq!(offset.parse::<usize>().unwrap(), rust, "offsetof {path}");
            }
            ["enum", name, size] => assert_eq!(*size, "4", "sizeof {name}"),
            ["const", name, value] => {
                let rust = ALL_CONSTANTS.iter().find(|(n, _)| n == name).unwrap().1;
                assert_eq!(value.parse::<u64>().unwrap(), rust, "{name}");
            }
            _ => panic!("{line}"),
        }
        seen += 1;
    }
    let fields: usize = ALL_LAYOUTS.iter().map(|layout| layout.3.len()).sum();
    assert_eq!(
        seen,
        ALL_LAYOUTS.len() + fields + ALL_ENUMS.len() + ALL_CONSTANTS.len()
    );
    println!(
        "{} structures, {fields} fields, {} enumerations, {} constants agree with the C compiler",
        ALL_LAYOUTS.len(),
        ALL_ENUMS.len(),
        ALL_CONSTANTS.len()
    );
}
