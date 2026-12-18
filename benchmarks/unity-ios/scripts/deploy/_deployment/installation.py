"""Install benchmark apps and reconcile stale suite-owned installs."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from ._compat import facade


# Stale installs. An app or UI-test runner left on the device by another build (e.g. the runner of
# a Debug `xcodebuild test`) makes `xcodebuild test-without-building` time out "while enabling
# automation mode". devicectl cannot report what build an installed app is, so the suite keeps a
# ledger of what it installed (bundle id -> app fingerprint, per device; the device is stored as a
# hash, not its id). Before `capture-checkpoints` and `deploy`, every one of the suite's own
# bundle ids that is installed but not recorded as the current build's app is uninstalled, and
# what was removed is logged. Other bundle ids are never touched.


def install_target(destination: str | None) -> tuple[str, str] | None:
    """("device" | "simulator", udid) of an xcodebuild destination with an id, else None."""
    if not destination:
        return None
    fields = dict(part.split("=", 1) for part in destination.split(",") if "=" in part)
    udid = fields.get("id")
    if not udid:
        return None
    return ("simulator" if "Simulator" in fields.get("platform", "") else "device", udid)


def installed_bundle_ids(kind: str, udid: str, candidates: set[str], run: Any = None) -> set[str] | None:
    """Which of `candidates` are installed on the target; None if that cannot be read."""
    api = facade()
    run = run or subprocess.run
    if kind == "simulator":
        found = set()
        for bundle_id in sorted(candidates):
            proc = run(["xcrun", "simctl", "get_app_container", udid, bundle_id], capture_output=True, text=True, check=False)
            if proc.returncode == 0:
                found.add(bundle_id)
        return found
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "apps.json"
        proc = run(
            ["xcrun", "devicectl", "device", "info", "apps", "--device", udid, "--json-output", str(out)],
            capture_output=True,
            text=True,
            check=False,
        )
        try:
            listing = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
    if getattr(proc, "returncode", 1) != 0:
        return None
    return api._bundle_identifiers(listing) & candidates


def _bundle_identifiers(node: Any) -> set[str]:
    """Every `bundleIdentifier` in a devicectl JSON tree (`result.apps[]`)."""
    api = facade()
    found: set[str] = set()
    if isinstance(node, dict):
        if isinstance(node.get("bundleIdentifier"), str):
            found.add(node["bundleIdentifier"])
        for v in node.values():
            found |= api._bundle_identifiers(v)
    elif isinstance(node, list):
        for v in node:
            found |= api._bundle_identifiers(v)
    return found


def _uninstall(kind: str, udid: str, bundle_id: str, run: Any) -> tuple[bool, str]:
    api = facade()
    if bundle_id not in api.OWN_BUNDLE_IDS:
        raise ValueError(f"refusing to uninstall {bundle_id}: not one of the suite's bundle ids")
    cmd = (
        ["xcrun", "simctl", "uninstall", udid, bundle_id]
        if kind == "simulator"
        else ["xcrun", "devicectl", "device", "uninstall", "app", "--device", udid, bundle_id]
    )
    proc = run(cmd, capture_output=True, text=True, check=False)
    return proc.returncode == 0, ((proc.stderr or proc.stdout or "") if proc.returncode else "").strip()[:300]


def remove_stale_installs(
    kind: str,
    udid: str,
    expected: dict[str, str | None],
    run: Any = None,
    ledger_path: Path | None = None,
    log: Any = None,
    reinstall: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Uninstall each of `expected`'s bundle ids that is installed but not recorded in the ledger
    as the app with the expected fingerprint (None: no current build of it, so any install is
    stale). Only the suite's own bundle ids may be named. Bundle ids in `reinstall` are about to be
    installed over by the caller and are not uninstalled (listed under "replaced"). Returns
    `{"checked", "removed": [{bundle_id, reason}], "replaced": [...], "kept": [...], "failed": [...]}`
    (no device id), and logs each removal to stderr."""
    api = facade()
    unknown = sorted(set(expected) - api.OWN_BUNDLE_IDS)
    if unknown:
        raise ValueError(f"not the suite's bundle ids: {unknown}")
    run = run or subprocess.run
    say = log or (lambda msg: print(msg, file=sys.stderr))
    report: dict[str, Any] = {"target": kind, "checked": False, "removed": [], "replaced": [], "kept": [], "failed": []}
    installed = api.installed_bundle_ids(kind, udid, set(expected), run=run)
    if installed is None:
        say(f"WARNING: cannot list the apps installed on the {kind}; stale installs not checked")
        return report
    report["checked"] = True
    entries = api.load_install_ledger(ledger_path)["targets"].get(api._ledger_key(kind, udid), {})
    forget: dict[str, str | None] = {}
    for bundle_id in sorted(installed):
        want = expected[bundle_id]
        have = (entries.get(bundle_id) or {}).get("app_fingerprint")
        if want and have == want:
            report["kept"].append(bundle_id)
            continue
        if not have:
            reason = "installed by something other than this suite's tooling (build unknown)"
        elif not want:
            reason = f"installed build {have[:12]}; the current build has no such app"
        else:
            reason = f"installed build {have[:12]} is not the current build {want[:12]}"
        if bundle_id in reinstall:
            report["replaced"].append({"bundle_id": bundle_id, "reason": reason})
            say(f"Installing over {bundle_id} on the {kind} (not uninstalled): {reason}")
            continue
        ok, err = api._uninstall(kind, udid, bundle_id, run)
        if ok:
            report["removed"].append({"bundle_id": bundle_id, "reason": reason})
            say(f"Removed stale install {bundle_id} from the {kind}: {reason}")
            forget[bundle_id] = None
        else:
            report["failed"].append({"bundle_id": bundle_id, "reason": reason, "error": err})
            say(f"WARNING: could not uninstall stale {bundle_id} from the {kind} ({reason}): {err}")
    if forget:
        api.record_installs(kind, udid, forget, ledger_path=ledger_path)
    return report


def deploy_app(
    app_path: Path,
    udid: str | None = None,
    bundle_id: str | None = None,
    also_expected: dict[str, str | None] | None = None,
    run: Any = None,
    ledger_path: Path | None = None,
) -> dict[str, Any] | None:
    """Install an app on the device. With `bundle_id` (one of the suite's own), stale installs of
    `also_expected` (e.g. the UI-test runner) are removed first (`remove_stale_installs`); the app
    itself is never uninstalled, even if the ledger does not know it (e.g. installed from another
    checkout): `devicectl install` replaces it in place (listed under "replaced"). Uninstalling
    and reinstalling can leave the device refusing every launch of the team's apps ("profile not
    explicitly trusted"). The install is recorded in the install ledger. Returns the stale-install
    report, None without `bundle_id`."""
    api = facade()
    run = run or subprocess.run
    target = udid or api.discover_available_device_udid()
    if not target:
        raise RuntimeError("No available paired physical iOS device found via devicectl.")
    if not app_path.exists():
        raise FileNotFoundError(f"App bundle not found: {app_path}")
    report = None
    if bundle_id:
        # Installing another bundle id than the ledger records would label the runs with the wrong
        # app (the Forward app ran as Forward+ this way).
        mismatch = api.bundle_id_mismatch(app_path, bundle_id)
        if mismatch:
            raise RuntimeError(mismatch)
    fingerprint = api.app_fingerprint(app_path) if bundle_id else None
    if bundle_id:
        report = api.remove_stale_installs(
            "device", target, {bundle_id: fingerprint, **(also_expected or {})}, run=run, ledger_path=ledger_path, reinstall={bundle_id}
        )
    run(["xcrun", "devicectl", "device", "install", "app", "--device", target, str(app_path)], check=True)
    if bundle_id:
        api.record_installs("device", target, {bundle_id: fingerprint}, ledger_path=ledger_path)
    return report


def _install_app(kind: str, udid: str, app_path: Path, run: Any) -> None:
    cmd = (
        ["xcrun", "simctl", "install", udid, str(app_path)]
        if kind == "simulator"
        else ["xcrun", "devicectl", "device", "install", "app", "--device", udid, str(app_path)]
    )
    proc = run(cmd, capture_output=True, text=True, check=False)
    if getattr(proc, "returncode", 1) != 0:
        raise RuntimeError(f"cannot install {app_path.name} on the {kind}: {((proc.stderr or proc.stdout or '') if proc else '').strip()[:300]}")
