//! `include/w3d_engine.h` and this crate agree: every function and callback with its parameter
//! and return types, every constant, and the size, alignment and field offsets of every
//! structure. The layout is measured by a C compiler; the header alone must also compile as
//! strict C99 and as C++. Without a C compiler those parts are skipped with a message, and the
//! textual checks (names, signatures, fields, values) still run.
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

/// The `#[unsafe(no_mangle)] extern "C"` functions of the crate's sources, in every folder. Panics on an
/// exported-looking function without `#[unsafe(no_mangle)]`.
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
                index > 0 && lines[index - 1].trim() == "#[unsafe(no_mangle)]",
                "{}:{}: {name} without #[unsafe(no_mangle)]",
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
    assert_eq!(declared.len(), 83, "the header's function count");
}

#[test]
fn engine_config_preserves_its_abi_1_layout() {
    let (_, size, align, fields) = ALL_LAYOUTS
        .iter()
        .find(|layout| layout.0 == "W3DEngineConfig")
        .expect("W3DEngineConfig");
    assert_eq!(engine_ffi::W3D_ABI_VERSION, 1);
    assert_eq!((*size, *align), (8, 4));
    assert_eq!(
        *fields,
        [
            ("sample_count", 0),
            ("no_depth", 4),
            ("release_cpu_copies", 5),
            ("upload_budget_16mib", 6),
            ("reserved", 7),
        ]
    );
}

#[test]
fn host_status_preserves_its_abi_1_layout() {
    let (_, size, align, fields) = ALL_LAYOUTS
        .iter()
        .find(|layout| layout.0 == "W3DHostStatus")
        .expect("W3DHostStatus");
    assert_eq!(engine_ffi::W3D_ABI_VERSION, 1);
    assert_eq!((*size, *align), (40, 8));
    assert_eq!(
        *fields,
        [
            ("surface", 0),
            ("presented", 8),
            ("last_present_ns", 16),
            ("state", 24),
            ("halt", 28),
            ("live", 32),
            ("drawable_unavailable", 33),
            ("startup_opened_ms", 34),
            ("startup_device_ms", 36),
            ("startup_presented_ms", 38),
        ]
    );
}

#[test]
fn render_stats_preserves_its_abi_1_layout() {
    let (_, size, align, fields) = ALL_LAYOUTS
        .iter()
        .find(|layout| layout.0 == "W3DRenderStats")
        .expect("W3DRenderStats");
    assert_eq!(engine_ffi::W3D_ABI_VERSION, 1);
    assert_eq!((*size, *align), (64, 4));
    assert_eq!(
        *fields,
        [
            ("prepass_draw_calls", 0),
            ("ambient_occlusion_passes", 4),
            ("nodes_lod_reduced", 8),
            ("nodes_lod_culled", 12),
            ("occlusion_culled_draws", 16),
            ("occlusion_tested_instances", 20),
            ("local_lights", 24),
            ("light_tiles", 28),
            ("transparency_draw_calls", 32),
            ("frame_cpu_p50_us", 36),
            ("frame_cpu_p95_us", 40),
            ("frame_gpu_p50_us", 44),
            ("frame_gpu_p95_us", 48),
            ("upload_peak_kib", 52),
            ("deferred_kib", 56),
            ("deferred_peak_kib", 60),
        ]
    );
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

// ---------------------------------------------------------------------------------------------
// Signatures: both sides parsed as text (no C compiler, bindgen or regex needed) and reduced to
// one small vocabulary: `void`, `u8`, `u32`, `u64`, `usize`, `f32`, `char`, a structure or
// callback name, and `*const X` / `*mut X` around them. C `bool` is `u8` (as the Rust inputs
// hold it), every C enumeration is `u32` (the compiled check below asserts both sizes), and the
// handle typedefs are `u64`. A type outside the vocabulary is reported, never let through.
// ---------------------------------------------------------------------------------------------

/// A function or callback signature: canonical return type and parameter types, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Signature {
    ret: String,
    params: Vec<String>,
}

/// Signatures by name; an `Err` names a type the canonicaliser does not know.
type Signatures = BTreeMap<String, Result<Signature, String>>;

impl std::fmt::Display for Signature {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "fn({}) -> {}", self.params.join(", "), self.ret)
    }
}

/// Splits `text` at commas outside any brackets; empty pieces (a trailing comma) are dropped.
fn split_top_level(text: &str) -> Vec<String> {
    let mut pieces = Vec::new();
    let mut depth = 0i32;
    let mut current = String::new();
    for c in text.chars() {
        match c {
            '(' | '[' | '<' | '{' => depth += 1,
            ')' | ']' | '>' | '}' => depth -= 1,
            ',' if depth == 0 => {
                pieces.push(std::mem::take(&mut current));
                continue;
            }
            _ => {}
        }
        current.push(c);
    }
    pieces.push(current);
    pieces
        .into_iter()
        .map(|piece| piece.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|piece| !piece.is_empty())
        .collect()
}

/// The text between the `(` at `open` and its matching `)`, and the byte index after that `)`.
fn parenthesised(text: &str, open: usize) -> (&str, usize) {
    assert_eq!(&text[open..open + 1], "(");
    let mut depth = 0;
    for (index, c) in text[open..].char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return (&text[open + 1..open + index], open + index + 1);
                }
            }
            _ => {}
        }
    }
    panic!("unbalanced parentheses after {}", &text[open..]);
}

/// The names the header gives to C types: handle typedefs (`u64`), enumerations (`u32`),
/// structures and callbacks (themselves).
struct CTypes {
    aliases: BTreeMap<String, String>,
    named: BTreeSet<String>,
}

impl CTypes {
    fn of(code: &str) -> Self {
        let mut aliases = BTreeMap::new();
        for statement in code.split(';') {
            let words: Vec<&str> = statement.split_whitespace().collect();
            if let [.., "typedef", "uint64_t", name] = words.as_slice() {
                aliases.insert((*name).to_owned(), "u64".to_owned());
            }
        }
        for (name, _) in blocks(code, "enum") {
            aliases.insert(name, "u32".to_owned());
        }
        let mut named: BTreeSet<String> = blocks(code, "struct")
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        named.extend(header_callbacks(code, &Self::empty()).into_keys());
        Self { aliases, named }
    }

    fn empty() -> Self {
        Self {
            aliases: BTreeMap::new(),
            named: BTreeSet::new(),
        }
    }

    /// The canonical form of one C declaration (`const float rgba[4]`, `W3DTick *out_tick`,
    /// `void *`), its name dropped if `named`.
    fn canonical(&self, declaration: &str, named: bool) -> Result<String, String> {
        let unknown = || Err(format!("unrecognised C type `{declaration}`"));
        let mut text = declaration.trim().to_owned();
        // An array parameter is a pointer to its element.
        let mut array = false;
        if let Some(open) = text.find('[') {
            if !text.ends_with(']') || text[open..].matches('[').count() != 1 {
                return unknown();
            }
            text.truncate(open);
            array = true;
        }
        let spaced = text.replace('*', " * ");
        let mut tokens: Vec<&str> = spaced.split_whitespace().collect();
        if named {
            // The parameter name: the last word, after at least a type word.
            if tokens.len() < 2 || tokens.last() == Some(&"*") {
                return unknown();
            }
            tokens.pop();
        }
        // `const T *...`, `T const *...` or `T *...`: at most one level of indirection, plus the
        // array's.
        let mut constant = false;
        let mut base = None;
        let mut pointers = 0;
        for token in tokens {
            match token {
                "const" if pointers == 0 => constant = true,
                "*" => pointers += 1,
                word if base.is_none() && pointers == 0 && word.chars().all(is_ident) => {
                    base = Some(word)
                }
                _ => return unknown(),
            }
        }
        let Some(base) = base else {
            return unknown();
        };
        let base = match base {
            "void" | "char" => base.to_owned(),
            "bool" | "uint8_t" => "u8".to_owned(),
            "uint32_t" => "u32".to_owned(),
            "uint64_t" => "u64".to_owned(),
            "size_t" => "usize".to_owned(),
            "float" => "f32".to_owned(),
            other => match self.aliases.get(other) {
                Some(alias) => alias.clone(),
                None if self.named.contains(other) => other.to_owned(),
                None => return unknown(),
            },
        };
        let pointers = pointers + usize::from(array);
        Ok(match pointers {
            0 => base,
            1 if constant => format!("*const {base}"),
            1 => format!("*mut {base}"),
            _ => return unknown(),
        })
    }

    /// A signature from its return type and parameter list as written.
    fn signature(&self, ret: &str, params: &str) -> Result<Signature, String> {
        let params = split_top_level(params);
        let params = if params == ["void"] {
            Vec::new()
        } else {
            params
                .iter()
                .map(|param| self.canonical(param, true))
                .collect::<Result<_, _>>()?
        };
        Ok(Signature {
            ret: self.canonical(ret, false)?,
            params,
        })
    }
}

/// The `w3d_` prototypes of comment-free header code, by name: return type and parameters as
/// written.
fn header_prototypes(code: &str) -> BTreeMap<String, (String, String)> {
    let mut found = BTreeMap::new();
    let mut rest = code;
    let mut offset = 0;
    while let Some(start) = rest.find("w3d_") {
        let at = offset + start;
        let before = code[..at].chars().last();
        let name: String = code[at..].chars().take_while(|c| is_ident(*c)).collect();
        let after = &code[at + name.len()..];
        let advance = start + name.len();
        rest = &rest[advance..];
        offset += advance;
        if before.is_some_and(is_ident) || !after.trim_start().starts_with('(') {
            continue;
        }
        let begin = code[..at]
            .rfind([';', '}', '{'])
            .map_or(0, |index| index + 1);
        let ret: Vec<&str> = code[begin..at]
            .lines()
            .filter(|line| !line.trim_start().starts_with('#'))
            .collect();
        let open = at + name.len() + (after.len() - after.trim_start().len());
        let (params, _) = parenthesised(code, open);
        let ret = ret.join(" ").trim().to_owned();
        assert!(
            found
                .insert(name.clone(), (ret, params.to_owned()))
                .is_none(),
            "{name} declared twice"
        );
    }
    found
}

/// The function-pointer typedefs (`typedef RET (*NAME)(PARAMS);`) of comment-free header code,
/// canonical.
fn header_callbacks(code: &str, types: &CTypes) -> Signatures {
    let mut found = BTreeMap::new();
    for statement in code.split(';') {
        let statement = statement.trim();
        let Some(rest) = statement.strip_prefix("typedef ") else {
            continue;
        };
        let Some(star) = rest.find("(*") else {
            continue;
        };
        if rest.starts_with("struct ") || rest.starts_with("enum ") {
            continue;
        }
        let ret = &rest[..star];
        let name: String = rest[star + 2..]
            .trim_start()
            .chars()
            .take_while(|c| is_ident(*c))
            .collect();
        let open = rest[star + 2..].find('(').expect("a parameter list") + star + 2;
        let (params, _) = parenthesised(rest, open);
        found.insert(name, types.signature(ret, params));
    }
    found
}

/// The signatures of the header's functions and callbacks, canonical.
fn header_signatures(code: &str) -> (Signatures, Signatures) {
    let types = CTypes::of(code);
    let functions = header_prototypes(code)
        .into_iter()
        .map(|(name, (ret, params))| {
            let signature = types.signature(&ret, &params);
            (name, signature)
        })
        .collect();
    (functions, header_callbacks(code, &types))
}

/// The names Rust sources give to types: `pub type X = u32 | u64;` aliases, structures and
/// callback aliases.
struct RustTypes {
    aliases: BTreeMap<String, String>,
    named: BTreeSet<String>,
}

impl RustTypes {
    /// From the text of `types.rs` (or a snippet in its style).
    fn of(text: &str) -> Self {
        let mut aliases = BTreeMap::new();
        let mut named = BTreeSet::new();
        for item in rust_type_items(text) {
            let (name, value) = item;
            match value.as_str() {
                "u32" | "u64" => {
                    aliases.insert(name, value);
                }
                _ if value.contains("extern \"C\" fn") => {
                    named.insert(name);
                }
                _ => {}
            }
        }
        for line in text.lines() {
            if let Some(rest) = line.trim_start().strip_prefix("pub struct ") {
                named.insert(rest.chars().take_while(|c| is_ident(*c)).collect());
            }
        }
        Self { aliases, named }
    }

    /// The canonical form of one Rust type as written (`*const W3DMeshDesc`,
    /// `*mut std::ffi::c_void`, `W3DEngine`).
    fn canonical(&self, ty: &str) -> Result<String, String> {
        let ty = ty.split_whitespace().collect::<Vec<_>>().join(" ");
        for (prefix, form) in [("*const ", "*const "), ("*mut ", "*mut ")] {
            if let Some(inner) = ty.strip_prefix(prefix) {
                let inner = self.canonical(inner)?;
                return if inner.starts_with('*') {
                    Err(format!("unrecognised Rust type `{ty}`"))
                } else {
                    Ok(format!("{form}{inner}"))
                };
            }
        }
        let base = ty.rsplit("::").next().unwrap_or_default();
        if ty.contains("::")
            && !["std::ffi::", "core::ffi::", "std::os::raw::"]
                .iter()
                .any(|path| ty.strip_prefix(path) == Some(base))
        {
            return Err(format!("unrecognised Rust type `{ty}`"));
        }
        Ok(match base {
            "c_void" => "void".to_owned(),
            "c_char" => "char".to_owned(),
            "bool" | "u8" => "u8".to_owned(),
            "u32" | "u64" | "usize" | "f32" => base.to_owned(),
            other => match self.aliases.get(other) {
                Some(alias) => alias.clone(),
                None if self.named.contains(other) => other.to_owned(),
                None => return Err(format!("unrecognised Rust type `{ty}`")),
            },
        })
    }

    /// A signature from a parameter list (`name: Type, ...`) and a return type (`None` for no
    /// `->`).
    fn signature(&self, params: &str, ret: Option<&str>) -> Result<Signature, String> {
        let params = split_top_level(params)
            .iter()
            .map(|param| {
                let (_, ty) = param
                    .split_once(':')
                    .ok_or_else(|| format!("unnamed parameter `{param}`"))?;
                self.canonical(ty)
            })
            .collect::<Result<_, _>>()?;
        let ret = match ret {
            None => "void".to_owned(),
            Some(ret) => self.canonical(ret)?,
        };
        Ok(Signature { ret, params })
    }
}

/// `pub type NAME = VALUE;` items, joined across lines.
fn rust_type_items(text: &str) -> Vec<(String, String)> {
    let mut items = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("pub type ") {
        let after = &rest[start + "pub type ".len()..];
        let end = after.find(';').expect("a `;`");
        let (name, value) = after[..end].split_once('=').expect("an `=`");
        let value = value.split_whitespace().collect::<Vec<_>>().join(" ");
        items.push((name.trim().to_owned(), value));
        rest = &after[end..];
    }
    items
}

/// The `extern "C" fn w3d_*` definitions of Rust source text: name, parameter list and return
/// type as written, joined across lines up to the body's `{`.
fn rust_definitions(text: &str) -> Vec<(String, String, Option<String>)> {
    let mut found = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("extern \"C\" fn w3d_") {
        let after = &rest[start + "extern \"C\" fn ".len()..];
        let name: String = after.chars().take_while(|c| is_ident(*c)).collect();
        let (params, end) = parenthesised(after, name.len());
        let body = after[end..].find('{').expect("a body") + end;
        let ret = after[end..body]
            .trim()
            .strip_prefix("->")
            .map(|ret| ret.trim().to_owned());
        found.push((name, params.to_owned(), ret));
        rest = &after[body..];
    }
    found
}

/// The callback aliases of Rust source text (`pub type NAME = Option<unsafe extern "C" fn(..)
/// -> RET>;`), canonical.
fn rust_callbacks(text: &str, types: &RustTypes) -> Signatures {
    let mut found = BTreeMap::new();
    for (name, value) in rust_type_items(text) {
        let Some(at) = value.find("extern \"C\" fn") else {
            continue;
        };
        let open = at + value[at..].find('(').expect("a parameter list");
        let (params, end) = parenthesised(&value, open);
        let tail = value[end..].trim_start();
        // The return type ends at the `>` that closes `Option` (or a trailing comma before it).
        let ret = tail
            .strip_prefix("->")
            .map(|ret| ret.split([',', '>']).next().unwrap_or_default().trim());
        found.insert(name, types.signature(params, ret));
    }
    found
}

/// The crate's exported functions and callbacks, canonical.
fn rust_signatures() -> (Signatures, Signatures) {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let types_text = std::fs::read_to_string(folder.join("types.rs")).unwrap();
    let types = RustTypes::of(&types_text);
    let mut functions = BTreeMap::new();
    for path in rust_files(&folder) {
        let text = std::fs::read_to_string(&path).unwrap();
        for (name, params, ret) in rust_definitions(&text) {
            let signature = types.signature(&params, ret.as_deref());
            assert!(
                functions.insert(name.clone(), signature).is_none(),
                "{name} twice"
            );
        }
    }
    (functions, rust_callbacks(&types_text, &types))
}

/// Every difference between the header's and Rust's signatures, one line each.
fn signature_differences(kind: &str, header: &Signatures, rust: &Signatures) -> Vec<String> {
    let mut differences = Vec::new();
    for name in header.keys().filter(|name| !rust.contains_key(*name)) {
        differences.push(format!(
            "{kind} {name}: declared in the header, not in Rust"
        ));
    }
    for name in rust.keys().filter(|name| !header.contains_key(*name)) {
        differences.push(format!("{kind} {name}: defined in Rust, not in the header"));
    }
    for (name, c) in header {
        let Some(rust) = rust.get(name) else {
            continue;
        };
        let (c, rust) = match (c, rust) {
            (Ok(c), Ok(rust)) => (c, rust),
            (c, rust) => {
                for error in [c.as_ref().err(), rust.as_ref().err()]
                    .into_iter()
                    .flatten()
                {
                    differences.push(format!("{kind} {name}: {error}"));
                }
                continue;
            }
        };
        if c == rust {
            continue;
        }
        let mut what = Vec::new();
        if c.params.len() != rust.params.len() {
            what.push(format!(
                "{} parameters in C, {} in Rust",
                c.params.len(),
                rust.params.len()
            ));
        } else {
            for (index, (c, rust)) in c.params.iter().zip(&rust.params).enumerate() {
                if c != rust {
                    what.push(format!(
                        "parameter {} is `{c}` in C, `{rust}` in Rust",
                        index + 1
                    ));
                }
            }
        }
        if c.ret != rust.ret {
            what.push(format!("returns `{}` in C, `{}` in Rust", c.ret, rust.ret));
        }
        differences.push(format!(
            "{kind} {name}: {}\n    C:    {c}\n    Rust: {rust}",
            what.join("; ")
        ));
    }
    differences
}

#[test]
fn every_function_has_the_declared_signature() {
    let (header, _) = header_signatures(&code(&header()));
    let (rust, _) = rust_signatures();
    assert_eq!(header.len(), 83, "the header's function count");
    let differences = signature_differences("function", &header, &rust);
    assert!(differences.is_empty(), "\n{}", differences.join("\n"));
    let parameters: usize = header
        .values()
        .map(|signature| signature.as_ref().unwrap().params.len())
        .sum();
    println!("{} functions, {parameters} parameters agree", header.len());
}

#[test]
fn every_callback_has_the_declared_signature() {
    let (_, header) = header_signatures(&code(&header()));
    let (_, rust) = rust_signatures();
    let names: Vec<&String> = header.keys().collect();
    assert_eq!(
        names,
        [
            "W3DNativeContextFn",
            "W3DNativeDeviceReadyFn",
            "W3DNativeEncodeFn",
            "W3DNativeStagesFn"
        ],
        "the header's callbacks"
    );
    let differences = signature_differences("callback", &header, &rust);
    assert!(differences.is_empty(), "\n{}", differences.join("\n"));
}

/// The comparison itself: each kind of drift in a small header and Rust snippet is reported, and
/// what agrees is not.
#[test]
fn the_signature_check_reports_each_kind_of_drift() {
    let c = code(
        "typedef uint64_t W3DEngine;
         typedef enum W3DStatus { W3D_STATUS_OK = 0 } W3DStatus;
         typedef struct W3DThing { uint32_t a; } W3DThing;
         /* w3d_commented(void); is not a declaration */
         typedef void (*W3DSameFn)(void *context, const W3DThing *thing);
         typedef bool (*W3DMutFn)(void *context, const W3DThing *thing);
         W3DStatus w3d_same(W3DEngine engine, const float rgba[4], bool flag, char *buf,
                            size_t cap);
         W3DStatus w3d_swapped(W3DEngine engine, float x, uint32_t count);
         W3DStatus w3d_width(W3DEngine engine, uint32_t value);
         W3DStatus w3d_constness(W3DEngine engine, W3DThing *thing);
         uint64_t w3d_returns(void);
         W3DStatus w3d_count(W3DEngine engine);
         W3DStatus w3d_unknown(W3DEngine engine, double value);
         W3DStatus w3d_c_only(void);",
    );
    let rust = r#"
pub type W3DStatus = u32;
pub type W3DEngine = u64;
pub struct W3DThing { pub a: u32 }
pub type W3DSameFn = Option<unsafe extern "C" fn(context: *mut c_void, thing: *const W3DThing)>;
pub type W3DMutFn =
    Option<unsafe extern "C" fn(context: *mut c_void, thing: *mut W3DThing) -> bool>;
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_same(
    engine: W3DEngine,
    rgba: *const f32,
    flag: u8,
    buf: *mut std::ffi::c_char,
    cap: usize,
) -> W3DStatus {
}
#[unsafe(no_mangle)]
pub extern "C" fn w3d_swapped(engine: W3DEngine, count: u32, x: f32) -> W3DStatus {}
#[unsafe(no_mangle)]
pub extern "C" fn w3d_width(engine: W3DEngine, value: u64) -> W3DStatus {}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn w3d_constness(engine: W3DEngine, thing: *const W3DThing) -> W3DStatus {}
#[unsafe(no_mangle)]
pub extern "C" fn w3d_returns() -> u32 {}
#[unsafe(no_mangle)]
pub extern "C" fn w3d_count(engine: W3DEngine, extra: u32) -> W3DStatus {}
#[unsafe(no_mangle)]
pub extern "C" fn w3d_unknown(engine: W3DEngine, value: f32) -> W3DStatus {}
#[unsafe(no_mangle)]
pub extern "C" fn w3d_rust_only() {}
"#;
    let (header_functions, header_callbacks) = header_signatures(&c);
    let types = RustTypes::of(rust);
    let rust_functions: BTreeMap<_, _> = rust_definitions(rust)
        .into_iter()
        .map(|(name, params, ret)| (name, types.signature(&params, ret.as_deref())))
        .collect();
    let mut differences = signature_differences("function", &header_functions, &rust_functions);
    differences.extend(signature_differences(
        "callback",
        &header_callbacks,
        &rust_callbacks(rust, &types),
    ));
    let reported = |needle: &str| differences.iter().any(|line| line.contains(needle));
    for needle in [
        "function w3d_swapped: parameter 2 is `f32` in C, `u32` in Rust; parameter 3 is `u32` in C, `f32` in Rust",
        "function w3d_width: parameter 2 is `u32` in C, `u64` in Rust",
        "function w3d_constness: parameter 2 is `*mut W3DThing` in C, `*const W3DThing` in Rust",
        "function w3d_returns: returns `u64` in C, `u32` in Rust",
        "function w3d_count: 1 parameters in C, 2 in Rust",
        "function w3d_unknown: unrecognised C type `double value`",
        "function w3d_c_only: declared in the header, not in Rust",
        "function w3d_rust_only: defined in Rust, not in the header",
        "callback W3DMutFn: parameter 2 is `*const W3DThing` in C, `*mut W3DThing` in Rust",
    ] {
        assert!(
            reported(needle),
            "not reported: {needle}\n{}",
            differences.join("\n")
        );
    }
    assert_eq!(differences.len(), 9, "{}", differences.join("\n"));
    assert!(!reported("w3d_same") && !reported("W3DSameFn"));
    assert!(!reported("w3d_commented"));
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
    let mut program =
        String::from("#include <stdio.h>\n#include <stddef.h>\n#include \"w3d_engine.h\"\n");
    // The two equivalences the signature check assumes: C `bool` is one byte (`u8` in Rust) and
    // every enumeration four (`u32`).
    program.push_str("_Static_assert(sizeof(bool) == 1, \"bool\");\n");
    for name in ALL_ENUMS {
        program.push_str(&format!(
            "_Static_assert(sizeof({name}) == 4, \"{name}\");\n"
        ));
    }
    program.push_str("int main(void) {\n");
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
