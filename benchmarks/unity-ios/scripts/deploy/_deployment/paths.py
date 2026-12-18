"""Paths for benchmark builds, manifests and runs."""

from __future__ import annotations

from pathlib import Path


BENCH_ROOT = Path(__file__).resolve().parents[3]
REPO_ROOT = BENCH_ROOT.parents[1]
OUT_ROOT = REPO_ROOT / "out" / "unity-ios-phase0"
BUILDS_DIR = OUT_ROOT / "builds"
MANIFESTS_DIR = OUT_ROOT / "manifests"
RUNS_DIR = OUT_ROOT / "runs"
