"""The Rust baseline registry: which ids label which engine commits.

One registry, two sources:

- Official baselines: `rust_baselines` in the tracked `shared/manifests/suite-spec.json`
  (`{"B1": {"sha": "<full sha>", "description": "..."}}`; a bare SHA string is read too).
- Local baselines: the optional, gitignored `shared/manifests/rust-baselines.local.json`, written
  by `benchmark register-baseline` (without `--official`), so a commit can be measured under its
  own id without editing a tracked file. An official id always wins over a local one.

Every baseline is a committed SHA. An uncommitted engine change is never a baseline: it is
measured as a candidate (`benchmark build rust-ios --candidate <label>`), recorded under the
id `candidate-<label>` with its base commit and a hash of its engine diff, and every comparison
of it is at most PROVISIONAL.

Nothing else in the suite names a baseline: the CLI choices, the schema patterns, `compare`'s
record checks and the report all go through this module.
"""

from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = BENCH_ROOT.parents[1]
SUITE_SPEC = BENCH_ROOT / "shared" / "manifests" / "suite-spec.json"
# Gitignored (`*.local.json` in benchmarks/unity-ios/.gitignore).
LOCAL_REGISTRY = BENCH_ROOT / "shared" / "manifests" / "rust-baselines.local.json"
LOCAL_REGISTRY_SCHEMA = "w3d-unity-ios/rust-baselines-local"

UNITY_BASELINE = "U0"
SYNTHETIC_BASELINE = "SYNTHETIC"
RESERVED_IDS = frozenset({UNITY_BASELINE, SYNTHETIC_BASELINE})
CANDIDATE_PREFIX = "candidate-"

# A registered Rust baseline id (B0, B1, B2, B2-lightloop ...): starts with a capital letter.
BASELINE_ID_RE = re.compile(r"^[A-Z][A-Za-z0-9._-]{0,31}$")
# A candidate label (lower case, so a candidate id can never look like a registered one).
CANDIDATE_LABEL_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,47}$")
# Any `baseline_id` a run record may carry: a registered-style id (U0 and SYNTHETIC included)
# or a candidate. The same pattern is in shared/schemas/*.schema.json.
RECORD_BASELINE_PATTERN = r"^(?:[A-Z][A-Za-z0-9._-]{0,31}|candidate-[a-z0-9][a-z0-9._-]{0,47})$"
_RECORD_BASELINE_RE = re.compile(RECORD_BASELINE_PATTERN)
_FULL_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def is_valid_record_baseline(baseline_id: Any) -> bool:
    """Whether a run record's `baseline_id` is well formed (registered or not)."""
    return isinstance(baseline_id, str) and bool(_RECORD_BASELINE_RE.match(baseline_id))


def is_candidate(baseline_id: Any) -> bool:
    return isinstance(baseline_id, str) and baseline_id.startswith(CANDIDATE_PREFIX)


def candidate_id(label: str) -> str:
    """`candidate-<label>`, or ValueError for a label that is not lower-case `[a-z0-9._-]`."""
    if not CANDIDATE_LABEL_RE.match(label or ""):
        raise ValueError(f"candidate label {label!r} must match {CANDIDATE_LABEL_RE.pattern} (lower case letters, digits, . _ -)")
    return CANDIDATE_PREFIX + label


def check_baseline_id(baseline_id: str) -> None:
    """ValueError unless `baseline_id` can be registered as a Rust baseline."""
    if baseline_id in RESERVED_IDS:
        raise ValueError(f"{baseline_id} is reserved ({', '.join(sorted(RESERVED_IDS))} are not Rust baselines)")
    if not BASELINE_ID_RE.match(baseline_id or ""):
        raise ValueError(f"baseline id {baseline_id!r} must match {BASELINE_ID_RE.pattern} (for example B2)")


def _entry(value: Any, source: str) -> dict[str, Any] | None:
    if isinstance(value, str):
        return {"sha": value, "description": "", "source": source}
    if isinstance(value, dict) and isinstance(value.get("sha"), str):
        return {"sha": value["sha"], "description": str(value.get("description") or ""), "source": source}
    return None


def local_registry_path(spec_path: Path | None = None) -> Path:
    """The local registry that goes with a suite spec: next to it (so a test's spec has its own)."""
    return (spec_path or SUITE_SPEC).with_name(LOCAL_REGISTRY.name)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_registry(spec_path: Path | None = None, local_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Every registered Rust baseline: `{id: {"sha", "description", "source"}}` with source
    `suite-spec` (tracked) or `local`. A local id that is also official is ignored."""
    spec = _read_json(spec_path or SUITE_SPEC) or {}
    out: dict[str, dict[str, Any]] = {}
    for key, value in (spec.get("rust_baselines") or {}).items():
        if key.startswith("_"):
            continue
        entry = _entry(value, "suite-spec")
        if entry is not None:
            out[key] = entry
    local = _read_json(local_path or local_registry_path(spec_path))
    if isinstance(local, dict) and local.get("schema") == LOCAL_REGISTRY_SCHEMA:
        for key, value in (local.get("baselines") or {}).items():
            entry = _entry(value, "local")
            if entry is not None and key not in out:
                out[key] = entry
    return out


def registered_baselines(spec_path: Path | None = None, local_path: Path | None = None) -> dict[str, str]:
    """`{id: full sha}` of every registered baseline (official and local)."""
    return {k: v["sha"] for k, v in load_registry(spec_path, local_path).items()}


def resolve_commit(rev: str, repo: Path = REPO_ROOT) -> str | None:
    """The full SHA of a commit (a full or abbreviated SHA, or any revision git understands), or
    None if it is not a commit of this clone."""
    proc = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}"], cwd=repo, capture_output=True, text=True, check=False
    )
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and _FULL_SHA_RE.match(sha) else None


def register_baseline(
    baseline_id: str,
    rev: str,
    description: str,
    official: bool = False,
    repo: Path = REPO_ROOT,
    spec_path: Path | None = None,
    local_path: Path | None = None,
    resolver: Any = None,
) -> dict[str, Any]:
    """Register `baseline_id` as the commit `rev`: in the local registry, or with `official` in
    the tracked suite spec. The commit must exist in this clone (an uncommitted tree cannot be a
    baseline: measure it with `--candidate`). Re-registering an id with the same commit updates
    its description; with another commit it is refused. Returns the entry written."""
    check_baseline_id(baseline_id)
    if not description.strip():
        raise ValueError("a baseline needs a description (what this commit is)")
    sha = (resolver or (lambda r: resolve_commit(r, repo)))(rev)
    if not sha:
        raise ValueError(f"{rev!r} is not a commit of this clone: a baseline must be a committed SHA (measure an uncommitted change with `benchmark build rust-ios --candidate <label>`)")
    spec_path = spec_path or SUITE_SPEC
    local_path = local_path or local_registry_path(spec_path)
    existing = load_registry(spec_path, local_path)
    have = existing.get(baseline_id)
    if have and have["sha"] != sha:
        raise ValueError(f"{baseline_id} is already registered ({have['source']}) as {have['sha'][:12]}, not {sha[:12]}: pick a new id")
    if have and have["source"] == "suite-spec" and not official:
        raise ValueError(f"{baseline_id} is an official baseline; change it with --official")
    for other, entry in existing.items():
        if other != baseline_id and entry["sha"] == sha:
            raise ValueError(f"{sha[:12]} is already registered as {other} ({entry['source']})")
    entry = {"sha": sha, "description": description.strip()}
    if official:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        spec.setdefault("rust_baselines", {})[baseline_id] = entry
        spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        # An official entry replaces a local one of the same id.
        _drop_local(baseline_id, local_path)
        return {**entry, "id": baseline_id, "source": "suite-spec"}
    local = _read_json(local_path)
    if not isinstance(local, dict) or local.get("schema") != LOCAL_REGISTRY_SCHEMA:
        local = {"schema": LOCAL_REGISTRY_SCHEMA, "baselines": {}}
    local["baselines"][baseline_id] = {**entry, "registered_utc": datetime.now(timezone.utc).isoformat()}
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_text(json.dumps(local, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {**entry, "id": baseline_id, "source": "local"}


def _drop_local(baseline_id: str, local_path: Path) -> None:
    local = _read_json(local_path)
    if isinstance(local, dict) and baseline_id in (local.get("baselines") or {}):
        del local["baselines"][baseline_id]
        local_path.write_text(json.dumps(local, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def baseline_source(baseline_id: str, spec_path: Path | None = None, local_path: Path | None = None) -> str:
    """`suite-spec`, `local`, `candidate` or `unregistered` for a Rust baseline id."""
    if is_candidate(baseline_id):
        return "candidate"
    entry = load_registry(spec_path, local_path).get(baseline_id)
    return entry["source"] if entry else "unregistered"
