# Vendored crates

Third-party crates that the workspace builds from this directory instead of crates.io, through
`[patch.crates-io]` in the root `Cargo.toml`. Each one is a temporary fix: remove it as soon as a
crates.io release contains the change.

## `wgpu-hal` 31.0.1

- **Source:** the crates.io package `wgpu-hal` 31.0.1 (sha256
  `97ba5a341557bbb85a670e1f710ea500d069013d4add5b23eea7548a3755e2db`), unpacked as published.
  The packaging files `.cargo-ok`, `.cargo_vcs_info.json`, `Cargo.lock` and `Cargo.toml.orig`
  are left out; nothing else is removed. The two small compiled shader objects
  `src/vulkan/swapchain/dxgi_sync_{vs,ps}.cso` are part of the published crate (embedded with
  `include_bytes!`, built from `dxgi_sync.hlsl` next to them) and are needed for it to compile.
- **Licence:** `MIT OR Apache-2.0`, unchanged. See `wgpu-hal/LICENSE.MIT` and
  `wgpu-hal/LICENSE.APACHE`. Copyright remains with the wgpu authors.
- **Change:** one file, `wgpu-hal/src/metal/adapter.rs`. The two lines of the upstream fix
  [gfx-rs/wgpu#11209](https://github.com/gfx-rs/wgpu/pull/11209) ("don't create ICBs in
  Simulator") are added, with a comment marking them as a vendored change. Without it, creating a
  Metal device in the iOS simulator aborts the process inside wgpu's render indirect command
  buffer probe:
  `-[MTLSimDevice newIndirectCommandBufferWithDescriptor:maxCommandCount:options:]: failed
  assertion 'not supported in the simulator'`. The change is compiled only for simulator targets
  (`target_abi = "sim"`); macOS and iOS device builds are unaffected.
- **Remove when:** a `wgpu-hal` 31.x release on crates.io includes the backport
  [gfx-rs/wgpu#11365](https://github.com/gfx-rs/wgpu/pull/11365) (or the workspace moves to a
  `wgpu` release that contains #11209). Then delete `vendor/wgpu-hal`, the `[patch.crates-io]`
  entry and the `exclude` entry in the root `Cargo.toml`, run `cargo update -p wgpu-hal`, and
  re-run the iOS simulator checks in [docs/verification.md](../docs/verification.md).

To check the copy against the published crate:

```sh
diff -r ~/.cargo/registry/src/index.crates.io-*/wgpu-hal-31.0.1 vendor/wgpu-hal
```

The only differences should be the four packaging files above and the change in
`src/metal/adapter.rs`.
