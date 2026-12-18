"""Persist fingerprints of installed builds by hashed target identity."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ._compat import facade
from .paths import BUILDS_DIR


INSTALL_LEDGER_PATH = BUILDS_DIR / "device-installs.json"
INSTALL_LEDGER_SCHEMA = "w3d-unity-ios/device-installs"


def _ledger_key(kind: str, udid: str) -> str:
    return f"{kind}-{hashlib.sha256(udid.encode('utf-8')).hexdigest()[:16]}"


def load_install_ledger(ledger_path: Path | None = None) -> dict[str, Any]:
    api = facade()
    path = ledger_path or api.INSTALL_LEDGER_PATH
    try:
        ledger = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        ledger = {}
    if not isinstance(ledger, dict) or ledger.get("schema") != api.INSTALL_LEDGER_SCHEMA:
        ledger = {"schema": api.INSTALL_LEDGER_SCHEMA, "targets": {}}
    return ledger


def _write_install_ledger(ledger: dict[str, Any], ledger_path: Path | None) -> None:
    api = facade()
    path = ledger_path or api.INSTALL_LEDGER_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def record_installs(kind: str, udid: str, installed: dict[str, str | None], ledger_path: Path | None = None) -> None:
    """Note in the ledger which build of each bundle id is now installed; None forgets the entry
    (its state is unknown, so the next check removes it)."""
    api = facade()
    ledger = api.load_install_ledger(ledger_path)
    entries = ledger["targets"].setdefault(api._ledger_key(kind, udid), {})
    now = datetime.now(timezone.utc).isoformat()
    for bundle_id, fingerprint in installed.items():
        if fingerprint:
            entries[bundle_id] = {"app_fingerprint": fingerprint, "installed_utc": now}
        else:
            entries.pop(bundle_id, None)
    api._write_install_ledger(ledger, ledger_path)
