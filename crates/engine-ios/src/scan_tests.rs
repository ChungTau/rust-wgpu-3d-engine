//! Rules that the sources themselves must follow, checked by reading them, and the wgpu pin.
//!
//! Every call that can commit GPU work, stage it or wait for it lives in the queue module
//! (`queue.rs`, between its two marker lines), where each takes the section that admits it.
//! Some calls are banned everywhere. Tests are left out of the scan and must come last in a file.
//!
//! The `engine-render` modules that run on the render thread inside a painter are scanned too,
//! with the same lists of banned calls, by `render_scan_tests.rs`: their only queue calls are the
//! writes of `UploadQueue::flush`, which a painter calls with the upload sink's queue.
//!
//! Every file is named by its path relative to its crate's `src/`, with `/` between the parts
//! (`gate/admission.rs`). A rule that names a file names exactly that path: a file of a directory
//! module never takes the exemption of a top-level file that has the same base name.
use std::path::Path;

/// Banned in every source, the queue module included.
pub(super) const NOWHERE: [&str; 10] = [
    "on_submitted_work_done",
    "map_async",
    "map_buffer_on_submit",
    "submit([])",
    "DownloadBuffer",
    "StagingBelt",
    "ManuallyDrop::drop",
    "ManuallyDrop::into_inner",
    "ManuallyDrop::take",
    "drop(queue",
];

/// Allowed only in the queue module.
pub(super) const IN_THE_QUEUE_MODULE: [&str; 21] = [
    ".submit(",
    ".present(",
    ".poll(",
    "::submit(",
    "::present(",
    "::poll(",
    "poll_all",
    "open_observed(",
    "device.destroy(",
    "write_buffer",
    "write_texture",
    "create_buffer_init",
    "wgpu::util",
    "copy_external_image_to_texture",
    "compact_blas",
    "create_external_texture",
    "mapped_at_creation",
    "get_mapped_range",
    ".unmap(",
    "queue.on_",
    // The upload sink's raw queue, removed: its writes go through the sink's own methods.
    "sink.queue(",
];

/// The raw Metal access of native stages: allowed in `native.rs` only, each exactly once. Every
/// other `as_hal` outside the observer is a fault.
pub(super) const NATIVE_HAL: [&str; 3] = [
    "texture.as_hal::<Metal>()",
    "device.as_hal::<Metal>()",
    "trusted.encoder.as_hal_mut::<Metal, _, _>(",
];

/// Metal's own ways to make, commit, wait for or watch a command buffer: only the observer, which
/// records every buffer, may name them.
pub(super) const ONLY_THE_OBSERVER: [&str; 9] = [
    "commandBuffer",
    "commandQueue",
    "CommandQueue(",
    "addCompletedHandler",
    "addScheduledHandler",
    "waitUntil",
    "presentDrawable",
    ".commit()",
    ".enqueue()",
];

const BEGIN: &str = "// queue module: begin";
const END: &str = "// queue module: end";

/// What a painter may call: the upload sink's writes, which are the queue module's.
const THROUGH_THE_SINK: [&str; 3] = [
    "sink.write_buffer(",
    "sink.write_texture(",
    "mapped_at_creation: false",
];

/// Every `.rs` file under `folder`, at any depth, named by its path relative to `root` with `/`
/// between the parts, and sorted by that name. Anything else that is not a folder is skipped.
pub(super) fn rust_files(root: &Path, folder: &Path) -> std::io::Result<Vec<(String, String)>> {
    let mut files = Vec::new();
    let mut folders = vec![folder.to_owned()];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder)? {
            let path = entry?.path();
            if path.is_dir() {
                folders.push(path);
                continue;
            }
            if !path.extension().is_some_and(|extension| extension == "rs") {
                continue;
            }
            let relative = path.strip_prefix(root).expect("under the root");
            let parts: Vec<_> = relative
                .components()
                .map(|part| part.as_os_str().to_string_lossy().into_owned())
                .collect();
            files.push((parts.join("/"), std::fs::read_to_string(&path)?));
        }
    }
    files.sort();
    Ok(files)
}

/// The sources of the crate, in every folder, as they are now and as any later file adds to them.
fn sources() -> Vec<(String, String)> {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    rust_files(&folder, &folder).unwrap()
}

fn test_path_attr(line: &str) -> Option<&str> {
    line.strip_prefix("#[path = \"")?.strip_suffix("\"]")
}

/// The file that `#[path = "target"]` in the file `name` names. Outside an inline module (the
/// only place this crate puts one) the path is relative to the folder of the file that holds it.
fn linked_file(name: &str, target: &str) -> String {
    match name.rsplit_once('/') {
        Some((folder, _)) => format!("{folder}/{target}"),
        None => target.to_owned(),
    }
}

/// A file name without its folder.
fn base_name(name: &str) -> &str {
    name.rsplit('/').next().unwrap_or(name)
}

fn is_mod_decl(line: &str) -> bool {
    let trimmed = line.trim_end_matches(" {").trim_end_matches(';');
    ["mod ", "pub(crate) mod "]
        .iter()
        .any(|start| trimmed.starts_with(start))
}

fn is_test_mod_header(lines: &[&str], index: usize) -> bool {
    let next = |offset: usize| lines.get(index + offset).copied();
    lines[index] == "#[cfg(test)]"
        && (next(1).is_some_and(is_mod_decl)
            || (next(1).is_some_and(|line| test_path_attr(line).is_some())
                && next(2).is_some_and(is_mod_decl)))
}

/// Where a file's tests begin; the rules apply before.
pub(super) fn tests_begin(lines: &[&str]) -> usize {
    (0..lines.len())
        .find(|i| is_test_mod_header(lines, *i))
        .unwrap_or(lines.len())
}

/// What is wrong with one source. Its tests are left out, and must be all that follows them.
fn faults(name: &str, text: &str) -> Vec<String> {
    let mut faults = Vec::new();
    let lines: Vec<&str> = text.lines().collect();
    let end = tests_begin(&lines);
    for (index, line) in lines.iter().enumerate().skip(end) {
        let starts = |starts: &[&str]| starts.iter().any(|start| line.starts_with(start));
        let is_mod = is_mod_decl(line);
        let is_test = (index > 0 && lines[index - 1] == "#[cfg(test)]")
            || (index > 1
                && test_path_attr(lines[index - 1]).is_some()
                && lines[index - 2] == "#[cfg(test)]");
        let is_test_path =
            test_path_attr(line).is_some() && index > 0 && lines[index - 1] == "#[cfg(test)]";
        let allowed = line.is_empty() || starts(&["#[cfg(test)]", "}", "//", " "]) || is_test_path;
        if !allowed && !(is_mod && is_test) {
            faults.push(format!("{name}:{}: after the tests", index + 1));
        }
    }
    let mut inside = false;
    let mut marks = 0;
    let mut native_hal = [0; NATIVE_HAL.len()];
    for (index, line) in lines[..end].iter().enumerate() {
        if *line == BEGIN || *line == END {
            inside = *line == BEGIN;
            marks += 1;
            continue;
        }
        let mut code = line.split("//").next().unwrap_or_default().to_owned();
        for allowed in THROUGH_THE_SINK {
            code = code.replace(allowed, "");
        }
        if name == "native.rs" {
            for (seen, allowed) in native_hal.iter_mut().zip(NATIVE_HAL) {
                *seen += code.matches(allowed).count();
                code = code.replace(allowed, "");
            }
        }
        let mut forbid = |words: &[&str]| {
            for word in words.iter().filter(|word| code.contains(**word)) {
                faults.push(format!("{name}:{}: {word}", index + 1));
            }
        };
        forbid(&NOWHERE);
        if inside {
            // A pattern could let go of a queue without a word.
            forbid(&["let ("]);
        } else if name == "observer.rs" {
            // It defines the opening that the queue module calls.
            let others = IN_THE_QUEUE_MODULE
                .iter()
                .filter(|w| **w != "open_observed(");
            forbid(&others.copied().collect::<Vec<_>>());
        } else {
            forbid(&IN_THE_QUEUE_MODULE);
        }
        let word = |c: char| !c.is_alphanumeric() && c != '_';
        let names_queue = code.split(word).any(|word| word == "Queue");
        if names_queue && !inside && name != "observer.rs" {
            forbid(&["Queue"]);
        }
        if name != "observer.rs" {
            forbid(&["as_hal"]);
            forbid(&ONLY_THE_OBSERVER);
        }
    }
    if name == "native.rs" && native_hal != [1; NATIVE_HAL.len()] {
        faults.push(format!("{name}: raw Metal access {native_hal:?}"));
    }
    let expected = if name == "queue.rs" { 2 } else { 0 };
    if marks != expected || inside {
        faults.push(format!("{name}: {marks} marks"));
    }
    faults
}

/// What is wrong with a tree of sources: each source's faults, code that refers to a test file,
/// and a test file (`*_tests.rs`, in any folder) that no source links by `#[path]` from the tests
/// at its end. Test files are not scanned themselves.
fn tree_faults(files: &[(String, String)]) -> Vec<String> {
    let (test_files, sources): (Vec<_>, Vec<_>) = files
        .iter()
        .partition(|(name, _)| name.ends_with("_tests.rs"));
    let mut found = Vec::new();
    let mut linked = std::collections::BTreeSet::new();
    for (name, text) in &sources {
        found.extend(faults(name, text));
        let lines: Vec<&str> = text.lines().collect();
        let end = tests_begin(&lines);
        for line in &lines[end..] {
            if let Some(target) = test_path_attr(line) {
                linked.insert(linked_file(name, target));
            }
        }
        for (test_name, _) in &test_files {
            let stem = base_name(test_name).trim_end_matches(".rs");
            for (index, line) in lines[..end].iter().enumerate() {
                let code = line.split("//").next().unwrap_or_default();
                if code.contains(stem) {
                    found.push(format!(
                        "{name}:{}: code refers to the test file {test_name}",
                        index + 1
                    ));
                }
            }
        }
    }
    for (test_name, _) in &test_files {
        if !linked.contains(test_name) {
            found.push(format!("{test_name}: not linked by #[path]"));
        }
    }
    found
}

#[test]
fn the_sources_follow_the_rules() {
    let sources = sources();
    let scanned = sources
        .iter()
        .filter(|(name, _)| !name.ends_with("_tests.rs"))
        .count();
    assert!(scanned >= 16, "{scanned}");
    // The directory modules are scanned, every file of them.
    for folder in ["gate/", "scene_client/"] {
        let inside = sources.iter().filter(|(name, _)| name.starts_with(folder));
        assert!(inside.count() >= 2, "{folder} is not scanned");
    }
    assert_eq!(tree_faults(&sources), [""; 0]);
}

#[test]
fn the_scan_finds_each_of_them() {
    let render = include_str!("render.rs");
    let queue = include_str!("queue.rs");
    let with = |line: &str| render.replacen("fn pass(", &format!("{line}\nfn pass("), 1);
    for word in NOWHERE.iter().chain(&IN_THE_QUEUE_MODULE) {
        let text = with(&format!("// word\nfn f() {{ x{word} }}"));
        let found = faults("render.rs", &text);
        assert!(found.iter().any(|f| f.ends_with(word)), "{word}: {found:?}");
        assert_eq!(faults("render.rs", &with(&format!("// {word}"))), [""; 0]);
    }
    // No host source takes the upload sink's raw queue, the standard painter included.
    let painter = include_str!("scene_painter.rs");
    assert_eq!(faults("scene_painter.rs", painter), [""; 0]);
    let raw = painter.replacen("fn upload(", "fn f() { sink.queue(); }\n    fn upload(", 1);
    assert_eq!(
        faults("scene_painter.rs", &raw).len(),
        1,
        "the raw queue of the sink"
    );
    for word in NOWHERE {
        let text = queue.replacen(END, &format!("    x{word};\n{END}"), 1);
        assert_eq!(
            faults("queue.rs", &text).len(),
            1,
            "in the module too: {word}"
        );
    }
    // The raw Metal access of native stages: each exactly once, in `native.rs` only.
    let native = include_str!("native.rs");
    assert_eq!(faults("native.rs", native), [""; 0]);
    for allowed in NATIVE_HAL {
        assert_eq!(
            faults("backend.rs", &format!("x.{allowed}")).len(),
            1,
            "{allowed}"
        );
        let twice = format!("{native}\nfn f() {{ {allowed} }}");
        assert!(!faults("native.rs", &twice).is_empty(), "twice: {allowed}");
        let missing = native.replace(allowed, "x");
        assert!(
            !faults("native.rs", &missing).is_empty(),
            "missing: {allowed}"
        );
    }
    for word in ONLY_THE_OBSERVER {
        assert!(!faults("native.rs", &format!("{native}\nfn f() {{ x{word} }}")).is_empty());
        assert_eq!(
            faults("observer.rs", &format!("x{word}")),
            [""; 0],
            "{word}"
        );
    }
    for word in THROUGH_THE_SINK {
        assert_eq!(faults("painters.rs", &format!("x{word}")), [""; 0]);
    }
    assert_eq!(faults("painters.rs", "queue.write_buffer(").len(), 1);
    for (name, word, found) in [
        ("render.rs", "x.as_hal()", true),
        ("observer.rs", "x.as_hal()", false),
        ("observer.rs", "open_observed(", false),
        ("backend.rs", "open_observed(", true),
        ("render.rs", "x: wgpu::Queue", true),
        ("host.rs", "use wgpu::{Device, Queue};", true),
        ("host.rs", "    Queue,", true),
        ("host.rs", "x: ObservedQueue", false),
        ("observer.rs", "x: wgpu::Queue", false),
        ("native.rs", "x.as_hal()", true),
        ("native.rs", "buffer.commit()", true),
        ("native.rs", "buffer.waitUntilCompleted()", true),
        ("native.rs", "device.newCommandQueue()", true),
        ("scene_painter.rs", "queue.commandBuffer()", true),
        ("observer.rs", "buffer.addCompletedHandler(x)", false),
        ("backend.rs", "CATransaction::commit();", false),
    ] {
        let faults = faults(name, word);
        assert_eq!(
            !faults.iter().all(|f| f.ends_with("marks")),
            found,
            "{name}: {word}"
        );
    }
    assert!(!faults("host.rs", &format!("{BEGIN}\nx.submit(y)\n{END}")).is_empty());
    assert!(!faults("queue.rs", &queue.replacen(END, "", 1)).is_empty());
    let pattern = format!("    let (device, queue) = opened;\n{END}");
    assert_eq!(
        faults("queue.rs", &queue.replacen(END, &pattern, 1)).len(),
        1
    );
    for after in ["fn f() {}", "mod x {", "pub(crate) mod x {", "pub mod x;"] {
        let text = format!("#[cfg(test)]\nmod tests {{\n}}\n{after}\n");
        assert_eq!(faults("host.rs", &text), ["host.rs:4: after the tests"]);
    }
    let two = "#[cfg(test)]\nmod tests {\n}\n\n#[cfg(test)]\nmod x {\n}\n";
    assert_eq!(faults("host.rs", two), [""; 0]);
    let external = "#[cfg(test)]\n#[path = \"host_tests.rs\"]\nmod tests;\n";
    assert_eq!(faults("host.rs", external), [""; 0]);
    assert_eq!(
        faults("host.rs", &format!("{external}fn f() {{}}\n")),
        ["host.rs:4: after the tests"]
    );
    let unguarded = "#[cfg(test)]\nmod tests {\n}\n#[path = \"x.rs\"]\nmod x;\n";
    assert_eq!(
        faults("host.rs", unguarded),
        ["host.rs:4: after the tests", "host.rs:5: after the tests"]
    );
}

/// The files of a directory module follow the rules of every other file: none of them takes the
/// exemption of `observer.rs` or `queue.rs` by its base name, and a banned call in any of them is
/// found and reported with its path.
#[test]
fn the_scan_finds_each_of_them_in_a_directory_module() {
    let names = [
        "gate/admission.rs",
        "gate/mod.rs",
        "scene_client/client.rs",
        "scene_client/mod.rs",
        "gate/observer.rs",
        "scene_client/queue.rs",
        "a/b/c.rs",
    ];
    for name in names {
        for word in NOWHERE.iter().chain(&IN_THE_QUEUE_MODULE) {
            let found = faults(name, &format!("fn f() {{ x{word} }}"));
            assert!(
                found.iter().any(|f| *f == format!("{name}:1: {word}")),
                "{name}: {word}: {found:?}"
            );
        }
        for line in [
            "queue.submit(x)",
            "device.poll(",
            "x.as_hal()",
            "x: wgpu::Queue",
            "open_observed(",
        ] {
            assert!(!faults(name, line).is_empty(), "{name}: {line}");
        }
        let marked = format!("{BEGIN}\nfn f() {{}}\n{END}");
        assert_eq!(faults(name, &marked), [format!("{name}: 2 marks")]);
        let after = "#[cfg(test)]\nmod tests {\n}\nfn f() {}\n";
        assert_eq!(faults(name, after), [format!("{name}:4: after the tests")]);
    }
    // Every real file of both directory modules, with a banned call put first, and in a tree.
    let all = sources();
    let mut checked = 0;
    for (index, (name, text)) in all.iter().enumerate() {
        let nested = name.starts_with("gate/") || name.starts_with("scene_client/");
        if !nested || name.ends_with("_tests.rs") {
            continue;
        }
        for line in [
            "fn f(queue: &Q) { queue.submit(x); }",
            "fn g() { device.poll(x); }",
        ] {
            let bad = format!("{line}\n{text}");
            let found = faults(name, &bad);
            assert!(
                found.iter().any(|f| f.starts_with(&format!("{name}:1: "))),
                "{name}: {found:?}"
            );
            let mut tree = all.clone();
            tree[index].1 = bad;
            assert!(!tree_faults(&tree).is_empty(), "{name}");
        }
        checked += 1;
    }
    assert!(checked >= 10, "{checked}");
}

/// A test file in a folder is linked only by `#[path]` from a file of the same folder, and must
/// be linked; code may not refer to it, wherever it is.
#[test]
fn test_files_in_folders_are_linked_from_their_own_folder() {
    assert_eq!(linked_file("lib.rs", "scan_tests.rs"), "scan_tests.rs");
    assert_eq!(
        linked_file("gate/admission.rs", "admission_tests.rs"),
        "gate/admission_tests.rs"
    );
    assert_eq!(linked_file("a/b/mod.rs", "x_tests.rs"), "a/b/x_tests.rs");
    let file = |name: &str, text: &str| (name.to_owned(), text.to_owned());
    let link = "fn f() {}\n#[cfg(test)]\n#[path = \"x_tests.rs\"]\nmod tests;\n";
    let linked = [
        file("gate/x.rs", link),
        file("gate/x_tests.rs", "fn t() {}"),
    ];
    assert_eq!(tree_faults(&linked), [""; 0]);
    let elsewhere = [file("other/x.rs", link), file("gate/x_tests.rs", "")];
    assert_eq!(
        tree_faults(&elsewhere),
        ["gate/x_tests.rs: not linked by #[path]"]
    );
    let alone = [
        file("gate/x.rs", "fn f() {}\n"),
        file("gate/x_tests.rs", ""),
    ];
    assert_eq!(
        tree_faults(&alone),
        ["gate/x_tests.rs: not linked by #[path]"]
    );
    let named = [
        file(
            "gate/x.rs",
            &format!("const T: &str = \"x_tests\";\n{link}"),
        ),
        file("gate/x_tests.rs", ""),
    ];
    assert_eq!(
        tree_faults(&named),
        ["gate/x.rs:1: code refers to the test file gate/x_tests.rs"]
    );
    // A test file's own text is not scanned; a banned call in a source of the tree is.
    let banned = [
        file("gate/x.rs", &format!("fn g() {{ q.submit(x); }}\n{link}")),
        file("gate/x_tests.rs", "fn t() { q.submit(x); }"),
    ];
    assert_eq!(tree_faults(&banned), ["gate/x.rs:1: .submit("]);
}

/// The files of the painter's restricted surface: what a painter is given (`PaintFrame`,
/// `PaintTarget`, the `Painter` trait), the sink it writes through, and the built-in painters.
const RESTRICTED_SURFACE: [&str; 3] = ["painter.rs", "queue.rs", "painters.rs"];

/// wgpu types that are objects: each leads to its device and queue (or is one), so the
/// restricted surface must not hand one out (the list of `engine-render`'s scan).
const WGPU_OBJECTS: [&str; 27] = [
    "Device",
    "Queue",
    "Buffer",
    "BufferSlice",
    "Texture",
    "TextureView",
    "Sampler",
    "BindGroup",
    "BindGroupLayout",
    "PipelineLayout",
    "RenderPipeline",
    "ComputePipeline",
    "ShaderModule",
    "CommandEncoder",
    "CommandBuffer",
    "RenderPass",
    "ComputePass",
    "RenderBundle",
    "RenderBundleEncoder",
    "QuerySet",
    "Surface",
    "SurfaceTexture",
    "Adapter",
    "Instance",
    "Blas",
    "Tlas",
    "ExternalTexture",
];

/// The first wgpu object type `text` names (`wgpu::Buffer`, not `wgpu::BufferUsages`).
fn wgpu_object(text: &str) -> Option<&'static str> {
    text.match_indices("wgpu::").find_map(|(at, prefix)| {
        let name: String = text[at + prefix.len()..]
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        WGPU_OBJECTS.iter().copied().find(|object| *object == name)
    })
}

/// What `text`'s public functions and fields name that is a wgpu object, outside its tests,
/// comments and `// trusted: begin` … `// trusted: end` regions (whose items are `unsafe`).
fn surface_violations(name: &str, text: &str) -> Vec<String> {
    let lines: Vec<&str> = text.lines().collect();
    let mut code = String::new();
    let mut trusted = false;
    for line in &lines[..tests_begin(&lines)] {
        match line.trim() {
            "// trusted: begin" => trusted = true,
            "// trusted: end" => trusted = false,
            _ if trusted => {}
            _ => {
                code.push_str(line.split("//").next().unwrap_or_default());
                code.push('\n');
            }
        }
    }
    let mut violations = Vec::new();
    for (at, _) in code
        .match_indices("pub fn ")
        .chain(code.match_indices("pub unsafe fn "))
    {
        let signature = &code[at..];
        let signature = &signature[..signature.find(['{', ';']).unwrap_or(signature.len())];
        if let Some(object) = wgpu_object(signature) {
            violations.push(format!(
                "{name}: `{}` names wgpu::{object}",
                signature.trim()
            ));
        }
    }
    for field in code.lines().map(str::trim) {
        let Some(rest) = field.strip_prefix("pub ") else {
            continue;
        };
        let ident = rest
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .next()
            .unwrap_or_default();
        let is_field = !ident.is_empty()
            && rest[ident.len()..].starts_with(':')
            && !rest[ident.len()..].starts_with("::");
        if let Some(object) = wgpu_object(field).filter(|_| is_field) {
            violations.push(format!("{name}: `{field}` names wgpu::{object}"));
        }
    }
    violations
}

#[test]
fn the_surface_rule_sees_what_it_must() {
    let bad = "pub fn f(device: &wgpu::Device) {}\npub struct S {\n    pub view: &'a wgpu::TextureView,\n}\n\
               pub fn g(&self) -> Option<&wgpu::Buffer>;\nfn encode(&mut self, c: &mut Vec<wgpu::CommandBuffer>);\n\
               pub fn h(x: wgpu::Sampler) -> u32 {}";
    assert_eq!(surface_violations("painter.rs", bad).len(), 4, "{bad}");
    let good = "pub fn f(format: wgpu::TextureFormat, d: &wgpu::BufferDescriptor<'_>) {}\n\
                pub(crate) fn g(device: &wgpu::Device) {}\n    device: &'a wgpu::Device,\n\
                // trusted: begin\npub unsafe fn raw(&mut self) -> &wgpu::Device {}\n\
                pub struct T {\n    pub device: &'a wgpu::Device,\n}\n// trusted: end\n\
                /// pub fn doc(d: &wgpu::Device)\n\
                #[cfg(test)]\nmod tests {\n    pub fn t(d: &wgpu::Device) {}\n}\n";
    assert_eq!(surface_violations("painter.rs", good), [""; 0]);
}

/// What a restricted painter is given, and what the built-in painters use, hands out no wgpu
/// object outside the `// trusted:` regions (`PaintFrame::trusted` and `TrustedPaint`). This
/// guards the crate's own API; what a painter can do follows from the types (the compile-fail
/// examples of `PaintFrame` and `UploadSink`).
#[test]
fn the_painter_surface_names_no_wgpu_object() {
    let sources = sources();
    let mut public = 0;
    for file in RESTRICTED_SURFACE {
        let (_, text) = sources
            .iter()
            .find(|(name, _)| name == file)
            .expect("a restricted surface file");
        public += text.matches("pub fn ").count() + text.matches("    pub ").count();
        assert_eq!(surface_violations(file, text), [""; 0]);
    }
    assert!(public > 30, "the scan saw the surface ({public} items)");
    // The trusted region is where the raw frame is, and is marked.
    let painter = include_str!("painter.rs");
    let unmarked = painter
        .replace("// trusted: begin", "")
        .replace("// trusted: end", "");
    assert!(surface_violations("painter.rs", &unmarked).len() >= 3);
}

/// Only the standard painter and the native Metal hooks take the trusted path, once each; the
/// built-in painters are restricted, with no `unsafe` at all.
#[test]
fn only_the_scene_painter_and_native_hooks_are_trusted() {
    let mut callers = Vec::new();
    for (name, text) in sources() {
        if name.ends_with("_tests.rs") {
            continue;
        }
        let lines: Vec<&str> = text.lines().collect();
        for line in &lines[..tests_begin(&lines)] {
            let code = line.split("//").next().unwrap_or_default();
            let code = code.trim_start();
            if code.starts_with("///") || code.is_empty() {
                continue;
            }
            if code.contains(".trusted()") {
                callers.push(name.clone());
            }
        }
    }
    assert_eq!(callers, ["native.rs", "scene_painter.rs"]);
    let painters = include_str!("painters.rs");
    let code = painters
        .lines()
        .map(|line| line.split("//").next().unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !code.contains("unsafe"),
        "the built-in painters are restricted"
    );
}

/// A simulated loss marks the device first: from the mark on, nothing is admitted on it, so no
/// call reaches a destroyed device unrefused.
#[test]
fn a_loss_sets_the_mark_before_it_destroys() {
    let queue = include_str!("queue.rs");
    let (_, lose) = queue.split_once("fn lose(&self) {").unwrap();
    let (body, _) = lose.split_once('}').unwrap();
    let statements: Vec<&str> = body.trim().lines().map(str::trim).collect();
    assert_eq!(
        statements,
        [
            "self.errors.lost.store(true, Ordering::Relaxed);",
            "self.device.destroy();"
        ]
    );
}

/// The resolved version of a package in the lock file nearest above this crate.
fn locked(name: &str) -> Vec<String> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let lock = manifest
        .ancestors()
        .map(|folder| folder.join("Cargo.lock"))
        .find(|lock| lock.is_file())
        .expect("a Cargo.lock above the crate");
    let text = std::fs::read_to_string(lock).unwrap();
    let wanted = format!("name = \"{name}\"");
    let packages = text.split("[[package]]");
    let ours = packages.filter(|package| package.lines().any(|line| line.trim() == wanted));
    ours.filter_map(|package| {
        let line = package
            .lines()
            .find(|line| line.starts_with("version = "))?;
        Some(
            line.trim_start_matches("version = ")
                .trim_matches('"')
                .to_owned(),
        )
    })
    .collect()
}

/// The command-queue observer is sound for exactly one wgpu: see the upgrade checklist at the top
/// of `observer.rs` before changing the pin.
#[test]
fn the_resolved_wgpu_is_the_pinned_one() {
    for name in ["wgpu", "wgpu-hal", "wgpu-core"] {
        assert_eq!(
            locked(name),
            ["31.0.1"],
            "{name}: the observer is checked against wgpu 31.0.1 only; follow the upgrade \
             checklist at the top of src/observer.rs before changing the pin"
        );
    }
}
