//! Rules that the sources themselves must follow, checked by reading them, and the wgpu pin.
//!
//! Every call that can commit GPU work, stage it or wait for it lives in the queue module
//! (`queue.rs`, between its two marker lines), where each takes the section that admits it.
//! Some calls are banned everywhere. Tests are left out of the scan and must come last in a file.
//!
//! The `engine-render` modules that run on the render thread inside a painter are scanned too:
//! their only queue calls are the writes of `UploadQueue::flush`, which a painter calls with the
//! upload sink's queue.
use std::path::Path;

/// Banned in every source, the queue module included.
const NOWHERE: [&str; 10] = [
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
const IN_THE_QUEUE_MODULE: [&str; 20] = [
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
];

const BEGIN: &str = "// queue module: begin";
const END: &str = "// queue module: end";

/// What a painter may call: the upload sink's writes, which are the queue module's.
const THROUGH_THE_SINK: [&str; 3] = [
    "sink.write_buffer(",
    "sink.write_texture(",
    "mapped_at_creation: false",
];

/// The sources of the crate, as they are now and as any later file adds to them.
fn sources() -> Vec<(String, String)> {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
    let mut sources: Vec<_> = std::fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .inspect(|path| assert!(path.is_file(), "a subfolder is not scanned"))
        .filter(|path| path.extension().is_some_and(|extension| extension == "rs"))
        .map(|path| {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            (name, std::fs::read_to_string(path).unwrap())
        })
        .collect();
    sources.sort();
    sources
}

fn test_path_attr(line: &str) -> Option<&str> {
    line.strip_prefix("#[path = \"")?.strip_suffix("\"]")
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
fn tests_begin(lines: &[&str]) -> usize {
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
        }
    }
    let expected = if name == "queue.rs" { 2 } else { 0 };
    if marks != expected || inside {
        faults.push(format!("{name}: {marks} marks"));
    }
    faults
}

#[test]
fn the_sources_follow_the_rules() {
    let (test_files, sources): (Vec<_>, Vec<_>) = sources()
        .into_iter()
        .partition(|(name, _)| name.ends_with("_tests.rs"));
    assert!(sources.len() >= 16, "{}", sources.len());
    let mut linked = std::collections::BTreeSet::new();
    for (name, text) in &sources {
        assert_eq!(faults(name, text), [""; 0]);
        let lines: Vec<&str> = text.lines().collect();
        let end = tests_begin(&lines);
        for line in &lines[end..] {
            if let Some(target) = test_path_attr(line) {
                linked.insert(target.to_owned());
            }
        }
        for (test_name, _) in &test_files {
            let stem = test_name.trim_end_matches(".rs");
            for (index, line) in lines[..end].iter().enumerate() {
                let code = line.split("//").next().unwrap_or_default();
                assert!(
                    !code.contains(stem),
                    "{name}:{}: code refers to the test file {test_name}",
                    index + 1
                );
            }
        }
    }
    for (test_name, _) in &test_files {
        assert!(
            linked.contains(test_name),
            "{test_name}: not linked by #[path]"
        );
    }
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
    for word in NOWHERE {
        let text = queue.replacen(END, &format!("    x{word};\n{END}"), 1);
        assert_eq!(
            faults("queue.rs", &text).len(),
            1,
            "in the module too: {word}"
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

/// The `engine-render` modules that a [`ScenePainter`](crate::ScenePainter) runs on the render
/// thread: the renderer and everything it uses. (`engine.rs`, `offscreen.rs`, `context.rs` and
/// `surface.rs` own a device and a queue of their own, and the host never calls them.)
const RENDER_THREAD_MODULES: [&str; 16] = [
    "renderer.rs",
    "pipeline.rs",
    "target.rs",
    "upload.rs",
    "texture.rs",
    "postfx.rs",
    "hooks.rs",
    "scene.rs",
    "material.rs",
    "draw_list.rs",
    "uniforms.rs",
    "shader.rs",
    "convert.rs",
    "handle.rs",
    "scope.rs",
    "error.rs",
];

/// Where the renderer's queue writes live: the body of `UploadQueue::flush`, which a painter
/// calls with the upload sink's queue inside the admitted section.
const FLUSH: &str = "    pub fn flush(&mut self, queue: &wgpu::Queue) -> UploadStats {";

/// Allowed in `scope.rs`: popping an error scope. In wgpu 30.0.2 (`backend/wgpu_core.rs`,
/// `CoreDevice::pop_error_scope`) the pop takes the scope from the device's per-thread scope
/// stack and returns a future that is already ready; no queue, command buffer or GPU wait is
/// involved, so blocking on it returns at once.
const POP_ERROR_SCOPE: [&str; 3] = [
    "pollster::block_on(validation.pop())",
    "pollster::block_on(oom.pop())",
    "pollster::block_on(internal.pop())",
];

/// What is wrong with one render-thread module of `engine-render`: everything the host's own
/// modules may not do (the queue module's calls included), any naming of the queue and any
/// blocking, except the queue writes of `UploadQueue::flush` and the error-scope pops.
fn render_thread_faults(name: &str, text: &str) -> Vec<String> {
    let mut faults = Vec::new();
    let lines: Vec<&str> = text.lines().collect();
    let end = tests_begin(&lines);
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

fn render_thread_sources() -> Vec<(String, String)> {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/../engine-render/src");
    RENDER_THREAD_MODULES
        .iter()
        .map(|name| {
            let path = Path::new(folder).join(name);
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
            ((*name).to_owned(), text)
        })
        .collect()
}

#[test]
fn the_renderer_follows_the_rules_on_the_render_thread() {
    for (name, text) in render_thread_sources() {
        assert_eq!(render_thread_faults(&name, &text), [""; 0]);
    }
    // Every module that these modules use is one of them (or is above the queue: engine_core).
    for (name, text) in render_thread_sources() {
        for used in text.split("crate::").skip(1) {
            let module: String = used
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            let file = format!("{module}.rs");
            assert!(
                module.is_empty()
                    || module.chars().next().is_some_and(char::is_uppercase)
                    || RENDER_THREAD_MODULES.contains(&file.as_str()),
                "{name} uses crate::{module}, which is not scanned"
            );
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
            ["30.0.2"],
            "{name}: the observer is checked against wgpu 30.0.2 only; follow the upgrade \
             checklist at the top of src/observer.rs before changing the pin"
        );
    }
}
