# Contributing

Thank you for your interest. This is a small rendering engine with a deliberately narrow scope; please read the scope section before proposing a feature.

## Scope: rendering only

The engine draws. It does not provide an entity-component system, scripting, physics, animation, audio or input handling, and contributions that add them will not be accepted. Features that make rendering better (new primitives, loaders, material or pipeline capabilities, platform integration, performance, documentation, tests) are welcome. When in doubt, open an issue and describe the use case before writing code.

## Development setup

The repository pins its toolchain in `rust-toolchain.toml` (rustup installs it on first use, including the Apple targets). The minimum supported Rust version is 1.87, checked in CI with `cargo +1.87.0 check --workspace --all-targets --locked`; it holds with the committed `Cargo.lock`, which pins `ordered-float` and `image` because their newer releases need a newer compiler. A change that needs a newer compiler fails that job; either avoid the newer feature or raise `rust-version` deliberately. `vendor/` holds third-party crates patched in through `[patch.crates-io]` until an upstream release contains the fix; do not edit them beyond the documented change, and do not format or lint them as part of the workspace (they are excluded from it). See [vendor/README.md](vendor/README.md). Clone, then run the checks below. Metal on macOS is the platform the tests are routinely run on; see [docs/getting-started.md](docs/getting-started.md).

## Checks

All four must pass before a pull request is merged, and CI runs them:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --workspace --release
```

Notes:

- Edit the built-in shader interface in `shaders/shared/interface.wgsl`, then run `python3 tools/build/sync-shaders.py`. Include the generated WGSL changes with the shared interface edit. Run `python3 tools/build/sync-shaders.py --check` to check for drift.
- GPU tests skip with a `SKIPPED (no GPU adapter)` message when no adapter is available. Set `W3D_REQUIRE_GPU=1` to make a missing adapter a failure; use it on a machine with a GPU.
- Source-scan tests enforce architectural rules: the renderer must not touch the queue except in a few files, and library code must not use `unwrap`, `expect` or `panic!`. Handle errors by returning them.
- Public items need documentation (`missing_docs` is a warning, and CI builds the docs with warnings denied).
- If you change a snippet in the documentation, make sure it still compiles against the current API.
- The `GPU tests (Metal)` CI job is required: it sets `W3D_REQUIRE_GPU=1`, so a missing Metal device fails it. Only if the hosted runner image has no Metal device, set the repository variable `W3D_GPU_OPTIONAL` to `true`; GPU failures (there and in the Swift tests of the XCFramework job) are then reported without blocking.
- Changes to the C ABI, the build scripts or the Swift package: build the XCFramework with `tools/build/build-xcframework.sh`, which ends with `tools/build/link-matrix.sh` (every slice must link into a minimal C, C++ and Swift client with default flags, carry the repository's header and export exactly its functions), then run `swift test`. The archives are not stripped by default; `--strip` opts in and must still pass the matrix. `--skip-link-check` is for quick local iterations only (not with `--strip` or `--zip`); CI and `tools/release/prepare-release.sh` always run the matrix. The engine-ffi crate must also pass without its default features (`cargo test -p engine-ffi --no-default-features --lib --test header_conformance --test painter_cleanup`), as CI checks.
- Use one Cargo target directory per checkout; the build script cleans the engine's crates when it finds another checkout's output.

## Code and documentation style

- English only, in code, comments, documentation, commit messages and issues.
- Keep documentation concise and technical. State what has been verified and what has not; do not claim results you have not measured.
- Do not add performance numbers that were not produced by `examples/benchmark` on a stated machine.
- Do not commit binaries, generated outputs or assets (models, textures, fonts) unless you have the right to redistribute them under the project's licence terms. State the source and licence of any asset in the pull request.

## Commits and pull requests

- Use [Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `docs:`, `refactor:`, `perf:`, `test:`, `build:`, `ci:`, `chore:`, optionally with a scope (`feat(render): ...`).
- Keep pull requests focused. Describe what changed and how you checked it, and update [CHANGELOG.md](CHANGELOG.md) under `Unreleased` for user-visible changes.
- Changes that touch the Apple host (`crates/engine-ios`) or the wgpu version need extra care: read [docs/resource-lifecycle.md](docs/resource-lifecycle.md) and the notes at the top of `crates/engine-ios/src/observer.rs`.

## Licence of contributions

The project is licensed under either of MIT or Apache-2.0, at your option. Unless you state otherwise, any contribution you intentionally submit for inclusion is licensed under the same terms, without additional conditions.

## Security

Do not report vulnerabilities in public issues; see [SECURITY.md](SECURITY.md).
