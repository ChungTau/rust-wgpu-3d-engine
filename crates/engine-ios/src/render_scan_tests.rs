//! The `engine-render` modules that run on the render thread inside a painter, checked by reading
//! them: the bans of `scan_tests.rs` apply, and their only queue calls are the writes of
//! `UploadQueue::flush`, which a painter calls with the upload sink's queue.
//!
//! Both a module file and its child files are scanned, including explicit sibling paths. Files are named by their path relative to `engine-render/src/` (`renderer/frame.rs`);
//! a rule that names a file names exactly that path.
use std::path::Path;

use crate::scan_tests::{IN_THE_QUEUE_MODULE, NOWHERE, rust_files, tests_begin};

/// The `engine-render` modules that a [`ScenePainter`](crate::ScenePainter) runs on the render
/// thread: the renderer and everything it uses. (`engine.rs`, `offscreen.rs`, `context.rs` and
/// `surface.rs` own a device and a queue of their own, and the host never calls them.) Each is
/// a module file, a module directory, or a module file with a directory of child modules.
/// `ext` is the restricted extension API that frame hooks and painters call on this thread.
const RENDER_THREAD_MODULES: [&str; 20] = [
    "renderer",
    "ext",
    "pipeline",
    "target",
    "upload",
    "texture",
    "postfx",
    "hooks",
    "scene",
    "material",
    "draw_list",
    "uniforms",
    "shader",
    "convert",
    "handle",
    "scope",
    "error",
    "streaming",
    "visibility",
    "baked",
];

const TARGET_POOL_FILE: &str = "target_pool.rs";

/// Where the renderer's queue writes live: the body of `UploadQueue::flush`, which a painter
/// calls with the upload sink's queue inside the admitted section.
const FLUSH: &str = "    pub fn flush(&mut self, queue: &wgpu::Queue) -> UploadStats {";

/// Allowed in `scope.rs`: popping an error scope. In wgpu 31.0.1 (`backend/wgpu_core.rs`,
/// `CoreDevice::pop_error_scope`) the pop takes the scope from the device's per-thread scope
/// stack and returns a future that is already ready; no queue, command buffer or GPU wait is
/// involved, so blocking on it returns at once.
const POP_ERROR_SCOPE: [&str; 3] = [
    "pollster::block_on(validation.pop())",
    "pollster::block_on(oom.pop())",
    "pollster::block_on(internal.pop())",
];

// Standalone renderer fixtures carry an inner attribute that gates the
// whole source file. Only its exact spelling on the first line is accepted.
fn test_only_renderer_file(text: &str) -> bool {
    text.lines().next() == Some("#![cfg(test)]")
}

/// What is wrong with one render-thread module of `engine-render`: everything the host's own
/// modules may not do (the queue module's calls included), any naming of the queue and any
/// blocking, except the queue writes of `UploadQueue::flush` and the error-scope pops.
fn render_thread_faults(name: &str, text: &str) -> Vec<String> {
    let mut faults = Vec::new();
    let lines: Vec<&str> = text.lines().collect();
    let end = if test_only_renderer_file(text) {
        0
    } else {
        tests_begin(&lines)
    };
    let mut in_flush = false;
    let mut flushes = 0;
    for (index, line) in lines[..end].iter().enumerate() {
        if name == "upload.rs" && *line == FLUSH {
            in_flush = true;
            flushes += 1;
            continue;
        }
        if in_flush && *line == "    }" {
            in_flush = false;
            continue;
        }
        let mut code = line.split("//").next().unwrap_or_default().to_owned();
        code = code.replace("mapped_at_creation: false", "");
        if name == "scope.rs" {
            for pop in POP_ERROR_SCOPE {
                code = code.replace(pop, "");
            }
        }
        let mut forbid = |words: &[&str]| {
            for word in words.iter().filter(|word| code.contains(**word)) {
                faults.push(format!("{name}:{}: {word}", index + 1));
            }
        };
        forbid(&NOWHERE);
        forbid(&["block_on", "as_hal", "on_uncaptured_error"]);
        if in_flush {
            let rest = IN_THE_QUEUE_MODULE
                .iter()
                .filter(|w| !["write_buffer", "write_texture"].contains(*w));
            forbid(&rest.copied().collect::<Vec<_>>());
        } else {
            forbid(&IN_THE_QUEUE_MODULE);
            let word = |c: char| !c.is_alphanumeric() && c != '_';
            if code
                .split(word)
                .any(|word| word == "Queue" || word == "queue")
            {
                forbid(&["Queue", "queue"]);
            }
        }
    }
    let expected = usize::from(name == "upload.rs");
    if flushes != expected || in_flush {
        faults.push(format!("{name}: {flushes} flushes"));
    }
    faults
}

/// The module source and all child modules, named by path relative to `root`.
/// A file module may have a directory of children, but two module roots are invalid.
fn module_sources(root: &Path, module: &str) -> Result<Vec<(String, String)>, String> {
    let file = root.join(format!("{module}.rs"));
    let folder = root.join(module);
    let mut sources = Vec::new();
    if file.exists() {
        if folder.join("mod.rs").exists() {
            return Err(format!(
                "{module}: both {module}.rs and {module}/mod.rs exist"
            ));
        }
        let text = std::fs::read_to_string(&file)
            .map_err(|error| format!("{}: {error}", file.display()))?;
        sources.push((format!("{module}.rs"), text));
    }
    if folder.exists() {
        let files =
            rust_files(root, &folder).map_err(|error| format!("{}: {error}", folder.display()))?;
        if files.is_empty() {
            return Err(format!("{module}/ holds no .rs file"));
        }
        sources.extend(files);
    }
    if sources.is_empty() {
        return Err(format!(
            "{module}: neither {module}.rs nor {module}/ exists"
        ));
    }
    Ok(sources)
}

fn render_thread_sources() -> Vec<(String, String)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../engine-render/src");
    let mut sources: Vec<_> = RENDER_THREAD_MODULES
        .iter()
        .flat_map(|module| module_sources(&root, module).unwrap_or_else(|error| panic!("{error}")))
        .collect();
    // target.rs declares this sibling as target::pool using #[path].
    let pool = std::fs::read_to_string(root.join(TARGET_POOL_FILE)).expect("target::pool source");
    sources.push((TARGET_POOL_FILE.into(), pool));
    sources
}

fn is_ident(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// The module path of the file `name` (`renderer/frame.rs` is `renderer::frame`, and
/// `renderer/mod.rs` and `renderer.rs` are `renderer`).
fn module_path(name: &str) -> Vec<String> {
    if name == TARGET_POOL_FILE {
        return vec!["target".to_owned(), "pool".to_owned()];
    }
    let mut path: Vec<String> = name
        .trim_end_matches(".rs")
        .split('/')
        .map(str::to_owned)
        .collect();
    if path.last().is_some_and(|last| last == "mod") {
        path.pop();
    }
    path
}

/// The name of an inline module that `line` opens (`mod tests {`), if it opens one.
fn inline_module(line: &str) -> Option<&str> {
    let line = line.trim_start().strip_suffix(" {")?;
    let rest = match line.find("mod ") {
        Some(0) => &line[4..],
        Some(at) if line.starts_with("pub") && line[..at].ends_with(' ') => &line[at + 4..],
        _ => return None,
    };
    rest.chars().all(is_ident).then_some(rest)
}

/// The first segments named by the path that starts at `rest` (just after a `crate::`,
/// `super::` or `self::`): one segment, or one per entry of a `{ ... }` group.
fn first_segments(rest: &str) -> Vec<String> {
    let ident = |text: &str| -> String {
        text.trim_start()
            .chars()
            .take_while(|c| is_ident(*c))
            .collect()
    };
    let Some(group) = rest.strip_prefix('{') else {
        return vec![ident(rest)];
    };
    let mut segments = Vec::new();
    let (mut depth, mut start) = (0, 0);
    for (at, c) in group.char_indices() {
        match c {
            '{' => depth += 1,
            '}' if depth == 0 => {
                segments.push(ident(&group[start..at]));
                return segments;
            }
            '}' => depth -= 1,
            ',' if depth == 0 => {
                segments.push(ident(&group[start..at]));
                start = at + 1;
            }
            _ => {}
        }
    }
    segments.push(ident(&group[start..]));
    segments
}

/// Whether a module at the crate root named `segment` is scanned. An empty segment (a glob) or an
/// item (a capitalised name) is not a module.
fn scanned_module(segment: &str) -> bool {
    segment.is_empty()
        || segment.chars().next().is_some_and(char::is_uppercase)
        || RENDER_THREAD_MODULES.contains(&segment)
}

/// The uses in the file `name` of a module that is not scanned. A `crate::` path names a
/// top-level module, which must be one of [`RENDER_THREAD_MODULES`]. A `super::` or `self::`
/// path is resolved from the module it is written in (the file's, and the inline modules around
/// it): within the file's own top-level module it is scanned, as every file of that module is;
/// at the crate root, the module it names must be one of them too; above the root it is wrong.
fn unscanned_uses(name: &str, text: &str) -> Vec<String> {
    if test_only_renderer_file(text) {
        return Vec::new();
    }
    let file_path = module_path(name);
    let mut found = Vec::new();
    let mut inline: Vec<(usize, String)> = Vec::new();
    for (index, line) in text.lines().enumerate() {
        // Where the line starts in `text`: a path may go on past its end.
        let start = line.as_ptr() as usize - text.as_ptr() as usize;
        let indent = line.len() - line.trim_start().len();
        if inline
            .last()
            .is_some_and(|(open, _)| *open == indent && line.trim_start() == "}")
        {
            inline.pop();
            continue;
        }
        let here = file_path
            .iter()
            .cloned()
            .chain(inline.iter().map(|(_, module)| module.clone()));
        let here: Vec<String> = here.collect();
        for (at, _) in line.match_indices("crate::") {
            for segment in first_segments(&text[start + at + "crate::".len()..]) {
                if !scanned_module(&segment) {
                    found.push(format!(
                        "{name}:{}: uses crate::{segment}, which is not scanned",
                        index + 1
                    ));
                }
            }
        }
        for keyword in ["super::", "self::"] {
            for (at, _) in line.match_indices(keyword) {
                // Only the start of a path: not `itself::`, nor the second `super::` of one.
                let before = &line[..at];
                if before.chars().next_back().is_some_and(is_ident) || before.ends_with("::") {
                    continue;
                }
                let mut path = here.clone();
                let mut rest = &text[start + at..];
                let mut above = false;
                if let Some(after) = rest.strip_prefix("self::") {
                    rest = after;
                } else {
                    while let Some(after) = rest.strip_prefix("super::") {
                        above |= path.pop().is_none();
                        rest = after;
                    }
                }
                if above {
                    found.push(format!(
                        "{name}:{}: {keyword} goes above the crate",
                        index + 1
                    ));
                    continue;
                }
                if !path.is_empty() {
                    // Within the file's own top-level module, which is scanned whole.
                    continue;
                }
                for segment in first_segments(rest) {
                    if !scanned_module(&segment) {
                        found.push(format!(
                            "{name}:{}: uses {keyword}{segment} (crate::{segment}), which is not \
                             scanned",
                            index + 1
                        ));
                    }
                }
            }
        }
        if let Some(module) = inline_module(line) {
            inline.push((indent, module.to_owned()));
        }
    }
    found
}

#[test]
fn the_renderer_follows_the_rules_on_the_render_thread() {
    for (name, text) in render_thread_sources() {
        assert_eq!(render_thread_faults(&name, &text), [""; 0]);
    }
    // Every module that these modules use is one of them (or is above the queue: engine_core).
    for (name, text) in render_thread_sources() {
        assert_eq!(unscanned_uses(&name, &text), [""; 0]);
    }
}

#[test]
fn scene_painter_services_streaming_without_blocking_or_raw_gpu_calls() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = rust_files(&root, &root.join("scene_painter")).unwrap();
    files.push((
        "scene_painter.rs".into(),
        include_str!("scene_painter.rs").into(),
    ));
    for (name, text) in files {
        assert_eq!(render_thread_faults(&name, &text), [""; 0]);
        let lines: Vec<_> = text.lines().collect();
        for (index, line) in lines[..tests_begin(&lines)].iter().enumerate() {
            let code = line.split("//").next().unwrap_or_default();
            for call in [
                "std::fs",
                "read_exact_at(",
                ".recv(",
                ".recv_timeout(",
                ".lock(",
                "set_desktop_feedback(",
                "set_feedback_permit(",
            ] {
                assert!(!code.contains(call), "{name}:{}: {call}", index + 1);
            }
        }
    }
}

#[test]
fn the_renderer_scan_finds_each_of_them() {
    let upload = render_thread_sources()
        .into_iter()
        .find(|(name, _)| name == "upload.rs")
        .unwrap()
        .1;
    let banned = NOWHERE.iter().chain(&IN_THE_QUEUE_MODULE).chain(&[
        "block_on",
        "as_hal",
        " queue.",
        "wgpu::Queue",
    ]);
    for word in banned {
        let text = format!("fn f() {{ x{word} }}");
        let found = render_thread_faults("renderer.rs", &text);
        assert!(!found.is_empty(), "{word}: {found:?}");
    }
    assert_eq!(
        render_thread_faults("renderer.rs", "// queue.write_buffer("),
        [""; 0]
    );
    assert_eq!(
        render_thread_faults("renderer.rs", "mapped_at_creation: false,"),
        [""; 0]
    );
    assert_eq!(
        render_thread_faults("renderer.rs", "mapped_at_creation: true,").len(),
        1
    );

    // A standalone test module may make calls or use paths forbidden in the
    // renderer. The same source must be scanned without its exact file gate.
    let file = "renderer/pass/tests.rs";
    let fixture = "use crate::offscreen::render;\nfn case() { queue.submit([]); }\n";
    let gated = format!("#![cfg(test)]\n{fixture}");
    assert!(render_thread_faults(file, &gated).is_empty());
    assert!(unscanned_uses(file, &gated).is_empty());
    for prefix in [
        "",
        "// #![cfg(test)]\n",
        "/*\n#![cfg(test)]\n*/\n",
        "const MARKER: &str = r#\"\n#![cfg(test)]\n\"#;\n",
        "#![cfg(not(test))]\n",
        "fn first() {}\n#![cfg(test)]\n",
    ] {
        let text = format!("{prefix}{fixture}");
        assert!(
            render_thread_faults(file, &text)
                .iter()
                .any(|fault| fault.ends_with(".submit(")),
            "{text}"
        );
        assert_eq!(unscanned_uses(file, &text).len(), 1, "{text}");
    }
    let gated_upload = format!("#![cfg(test)]\n{upload}");
    assert_eq!(
        render_thread_faults("upload.rs", &gated_upload),
        ["upload.rs: 0 flushes"]
    );
    // Writes are allowed in the flush only; a submit is not allowed even there.
    let inside = upload.replacen(
        FLUSH,
        &format!(
            "{FLUSH}
        queue.submit([x]);"
        ),
        1,
    );
    assert_eq!(render_thread_faults("upload.rs", &inside).len(), 1);
    let outside = upload.replacen(
        FLUSH,
        &format!(
            "    fn g(q: &wgpu::Queue) {{}}
{FLUSH}"
        ),
        1,
    );
    assert!(!render_thread_faults("upload.rs", &outside).is_empty());
    // Popping an error scope is allowed in the scope module only.
    let pop = POP_ERROR_SCOPE[0];
    assert_eq!(render_thread_faults("scope.rs", pop), [""; 0]);
    assert_eq!(render_thread_faults("renderer.rs", pop).len(), 1);
    assert_eq!(
        render_thread_faults("scope.rs", "pollster::block_on(device.poll())").len(),
        2
    );
}

/// A folder of its own under the system's temporary folder, removed when dropped.
struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let next = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let since = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let name = format!("engine-ios-scan-{}-{next}-{since}", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, text: &str) {
        let path = self.0.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn names(files: &[(String, String)]) -> Vec<&str> {
    files.iter().map(|(name, _)| name.as_str()).collect()
}

#[test]
fn all_files_of_directory_modules_and_file_modules_with_children_are_scanned() {
    let scratch = Scratch::new();
    let root = scratch.0.clone();
    scratch.write("renderer.rs", "fn f() {}\n");
    let single = module_sources(&root, "renderer").unwrap();
    assert_eq!(
        single,
        [("renderer.rs".to_owned(), "fn f() {}\n".to_owned())]
    );

    scratch.write("scene/mod.rs", "mod frame;\nmod pass;\n");
    scratch.write("scene/frame.rs", "");
    scratch.write("scene/pass/mod.rs", "mod shadow;\n");
    scratch.write("scene/pass/shadow.rs", "");
    scratch.write("scene/notes.txt", "not a source");
    let folder = module_sources(&root, "scene").unwrap();
    assert_eq!(
        names(&folder),
        [
            "scene/frame.rs",
            "scene/mod.rs",
            "scene/pass/mod.rs",
            "scene/pass/shadow.rs"
        ]
    );
    assert_eq!(folder[1].1, "mod frame;\nmod pass;\n");

    scratch.write(
        "baked.rs",
        "mod asset;
",
    );
    scratch.write("baked/asset.rs", "fn f() { device.poll(wait); }");
    let baked = module_sources(&root, "baked").unwrap();
    assert_eq!(names(&baked), ["baked.rs", "baked/asset.rs"]);
    assert_eq!(
        render_thread_faults(&baked[1].0, &baked[1].1),
        ["baked/asset.rs:1: .poll("]
    );

    scratch.write("upload.rs", "");
    scratch.write("upload/mod.rs", "");
    let both = module_sources(&root, "upload").unwrap_err();
    assert!(both.contains("both"), "{both}");
    let neither = module_sources(&root, "postfx").unwrap_err();
    assert!(neither.contains("neither"), "{neither}");
    std::fs::create_dir(root.join("hooks")).unwrap();
    scratch.write("hooks/readme.md", "");
    assert!(module_sources(&root, "hooks").is_err(), "no .rs file");

    drop(scratch);
    assert!(!root.exists(), "cleaned up");
}

#[test]
fn target_pool_sibling_is_scanned_as_a_child_of_target() {
    let sources = render_thread_sources();
    let (_, target) = sources
        .iter()
        .find(|(name, _)| name == "target.rs")
        .unwrap();
    assert!(target.contains(r#"#[path = "target_pool.rs"]"#));
    assert!(target.contains("mod pool;"));
    assert!(sources.iter().any(|(name, _)| name == TARGET_POOL_FILE));
    assert!(unscanned_uses(TARGET_POOL_FILE, "use super::Target;").is_empty());
    assert_eq!(
        unscanned_uses(TARGET_POOL_FILE, "use super::super::offscreen::Thing;").len(),
        1
    );
    let forbidden = "fn f() { device.poll(wait); }";
    assert_eq!(
        render_thread_faults(TARGET_POOL_FILE, forbidden),
        ["target_pool.rs:1: .poll("]
    );
}

#[test]
fn a_banned_call_in_a_nested_file_is_found_with_its_path() {
    let scratch = Scratch::new();
    let root = scratch.0.clone();
    scratch.write("renderer/mod.rs", "mod pass;\n");
    scratch.write(
        "renderer/pass/shadow.rs",
        "fn f(x: &X) {\n    x.queue.submit([buffer]);\n    device.poll(wait);\n}\n",
    );
    let found: Vec<String> = module_sources(&root, "renderer")
        .unwrap()
        .iter()
        .flat_map(|(name, text)| render_thread_faults(name, text))
        .collect();
    for expected in [
        "renderer/pass/shadow.rs:2: .submit(",
        "renderer/pass/shadow.rs:2: queue",
        "renderer/pass/shadow.rs:3: .poll(",
    ] {
        assert!(found.iter().any(|f| f == expected), "{expected}: {found:?}");
    }
    assert!(
        found
            .iter()
            .all(|f| f.starts_with("renderer/pass/shadow.rs:"))
    );

    // The exemptions stay with the top-level files `upload.rs` and `scope.rs`.
    let flush = format!("{FLUSH}\n        queue.write_buffer(x);\n    }}\n");
    scratch.write("upload/mod.rs", &flush);
    let upload = module_sources(&root, "upload").unwrap();
    let found = render_thread_faults(&upload[0].0, &upload[0].1);
    assert!(
        found.contains(&"upload/mod.rs:2: write_buffer".to_owned()),
        "{found:?}"
    );
    assert_eq!(render_thread_faults("upload.rs", &flush), [""; 0]);
    let pop = POP_ERROR_SCOPE[0];
    assert_eq!(render_thread_faults("scope/mod.rs", pop).len(), 1);
    assert_eq!(render_thread_faults("scope.rs", pop), [""; 0]);
}

#[test]
fn the_use_check_follows_paths_within_a_directory_module() {
    // Within the same top-level module: covered, as every file of it is scanned.
    let inside = "use super::Renderer;\nuse super::frame::Frame;\nuse self::inner::x;\n\
                  use crate::renderer::frame::y;\npub(in crate::renderer) fn f() {}\n\
                  use super::super::shader::Shader;\nuse super::{frame, pass::Pass};\n";
    assert_eq!(unscanned_uses("renderer/pass/shadow.rs", inside), [""; 0]);
    assert_eq!(
        unscanned_uses("renderer/frame.rs", "use super::pass::x;\n"),
        [""; 0]
    );
    // A top-level module that is not scanned, by any path.
    for (name, text) in [
        ("renderer/frame.rs", "use crate::offscreen::x;"),
        ("renderer/frame.rs", "use super::super::offscreen::x;"),
        (
            "renderer/pass/shadow.rs",
            "use super::super::super::engine::x;",
        ),
        ("renderer/mod.rs", "use super::offscreen::x;"),
        ("renderer.rs", "use super::offscreen::x;"),
        (
            "pipeline.rs",
            "use crate::{shader::Shader, offscreen::Offscreen};",
        ),
        (
            "pipeline.rs",
            "use crate::{\n    shader::Shader,\n    surface::Surface,\n};",
        ),
        ("pipeline.rs", "use super::{shader, context};"),
    ] {
        let found = unscanned_uses(name, text);
        assert_eq!(found.len(), 1, "{name}: {text}: {found:?}");
        assert!(found[0].starts_with(&format!("{name}:")), "{found:?}");
    }
    // Above the crate.
    let above = unscanned_uses("renderer/frame.rs", "use super::super::super::x;");
    assert_eq!(above.len(), 1, "{above:?}");
    // Scanned top-level modules, items and globs, by any path.
    let fine = "use crate::shader::x;\nuse super::shader::y;\nuse crate::Renderer;\n\
                use super::*;\nuse crate::{shader, scene::Scene};\n";
    assert_eq!(unscanned_uses("pipeline.rs", fine), [""; 0]);
    // An inline module moves `super` one level down, and its end moves it back.
    let inline = "#[cfg(test)]\nmod tests {\n    use super::helper;\n    mod deeper {\n        \
                  use super::super::helper;\n    }\n}\nuse super::helper;\n";
    let found = unscanned_uses("pipeline.rs", inline);
    assert_eq!(
        found,
        ["pipeline.rs:8: uses super::helper (crate::helper), which is not scanned"]
    );
    // `Self::` and a name that ends in `self` are not paths of this kind.
    assert_eq!(
        unscanned_uses("pipeline.rs", "Self::new(); itself::x();"),
        [""; 0]
    );
}
