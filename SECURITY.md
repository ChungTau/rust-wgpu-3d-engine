# Security policy

## Supported versions

Only the latest commit on `main` is supported. Fixes are not backported to older versions.

## Reporting a vulnerability

Please report vulnerabilities privately, using GitHub's private vulnerability reporting: open the **Security** tab of this repository and choose **Report a vulnerability**. Do not open a public issue or pull request for a suspected vulnerability.

Include what you found, the affected component, steps or a minimal example to reproduce it, and the impact you expect. Reports are handled on a best-effort basis; this is a small project and there is no guaranteed response time.

## Scope

In scope are memory-safety problems and unsound `unsafe` code in the crates, crashes or hangs caused by malformed inputs to the loaders and shader validation, and violations of the guarantees described in [docs/resource-lifecycle.md](docs/resource-lifecycle.md). Vulnerabilities in dependencies (wgpu, the GPU driver, the operating system) should be reported to those projects; tell us if the engine needs to change in response.
