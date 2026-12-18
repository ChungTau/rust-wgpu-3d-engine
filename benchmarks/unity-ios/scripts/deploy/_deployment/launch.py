"""Console launch and bounded retry of the known transient error."""

from __future__ import annotations

import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ._compat import facade


# `devicectl device process launch` retry. The launch intermittently fails before the app runs with
# CoreDeviceError 10002 ("The application failed to launch") whose underlying error is POSIX 22
# (EINVAL). It cleared on a plain retry; it was seen only when the suite ran from a detached
# (`nohup`) shell (REPRODUCIBILITY.md, "Launch failures"). Only that signature is retried: any other
# error, or any output of the app itself, is a real result and is recorded as it is.

# (top-level domain, code, underlying domain, code) of launch failures that are retried.
TRANSIENT_LAUNCH_ERRORS: frozenset[tuple[str, int, str, int]] = frozenset(
    {("com.apple.dt.CoreDeviceError", 10002, "NSPOSIXErrorDomain", 22)}
)
LAUNCH_MAX_ATTEMPTS = 4
# Waits before attempts 2, 3, 4 (seconds).
LAUNCH_BACKOFF_S: tuple[float, ...] = (3.0, 6.0, 12.0)
DONE_MARKER = "W3D-PHASE0-DONE "
_ERROR_CODE_RE = re.compile(r"\(([A-Za-z][\w.]*) error (-?\d+)(?: \(0x[0-9a-fA-F]+\))?\)")


def device_launch_command(udid: str, bundle_id: str, args: list[str]) -> list[str]:
    return [
        "xcrun", "devicectl", "device", "process", "launch", "--terminate-existing",
        "--console", "--device", udid, bundle_id, *args,
    ]


def parse_launch_errors(output: str) -> list[tuple[str, int]]:
    """(domain, code) of every `(<domain> error <code> ...)` devicectl printed, outermost first."""
    api = facade()
    return [(m.group(1), int(m.group(2))) for m in api._ERROR_CODE_RE.finditer(output)]


def classify_launch_failure(output: str) -> tuple[bool, str | None]:
    """(transient, description) of one launch's console output.

    Transient only if the app never reported (no DONE payload, no app output after the launch
    line) and devicectl's error chain matches `TRANSIENT_LAUNCH_ERRORS` exactly: the top-level error
    and the underlying one. Anything else (no error, another code, 10002 with another cause) is not
    retried. The description is the error chain, or None if devicectl reported no error."""
    api = facade()
    errors = api.parse_launch_errors(output)
    if not errors:
        return False, None
    desc = " / ".join(f"{d} {c}" for d, c in errors)
    if api.DONE_MARKER in output:
        return False, desc
    top = errors[0]
    for domain, code in errors[1:]:
        if (top[0], top[1], domain, code) in api.TRANSIENT_LAUNCH_ERRORS:
            return True, desc
    return False, desc


def _launch_with_console(cmd: list[str], timeout_s: float) -> tuple[str, int | None]:
    """Run `devicectl device process launch --console` until the app prints its DONE line, an
    unhandled exception, or the timeout; returns the console text and devicectl's exit code (None
    if it was terminated)."""
    api = facade()
    import os
    import select

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    buf = bytearray()
    deadline = time.monotonic() + timeout_s
    if proc.stdout is not None:
        fd = proc.stdout.fileno()
        while time.monotonic() < deadline:
            rem = max(0.1, min(0.5, deadline - time.monotonic()))
            ready, _, _ = select.select([fd], [], [], rem)
            if ready:
                chunk = os.read(fd, 4096)
                if not chunk:
                    break
                buf.extend(chunk)
                text_so_far = buf.decode("utf-8", errors="replace")
                if api.DONE_MARKER in text_so_far:
                    time.sleep(0.5)
                    proc.terminate()
                    break
                if "UnityException:" in text_so_far or "Unhandled Exception:" in text_so_far:
                    time.sleep(0.5)
                    proc.terminate()
                    break
            elif proc.poll() is not None:
                break
    returncode = proc.poll()
    if returncode is None:
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    return buf.decode("utf-8", errors="replace"), returncode


def launch_with_retry(
    cmd: list[str],
    timeout_s: float,
    log_dir: Path | None = None,
    launcher: Any = None,
    sleep: Any = None,
    max_attempts: int = LAUNCH_MAX_ATTEMPTS,
    backoff_s: tuple[float, ...] = LAUNCH_BACKOFF_S,
) -> tuple[str, list[dict[str, Any]]]:
    """Launch, retrying a transient launch failure (`classify_launch_failure`) at most
    `max_attempts` times in all, waiting `backoff_s[i]` before attempt i + 2. Returns the last
    attempt's output and one entry per attempt (the run record's `launch_attempts`); the output of
    every failed attempt is kept in `log_dir/launch-attempt-<n>.log`."""
    api = facade()
    launcher = launcher or api._launch_with_console
    sleep = sleep or time.sleep
    attempts: list[dict[str, Any]] = []
    output = ""
    for attempt in range(1, max_attempts + 1):
        started = datetime.now(timezone.utc).isoformat()
        output, returncode = launcher(cmd, timeout_s)
        transient, error = api.classify_launch_failure(output)
        entry: dict[str, Any] = {"attempt": attempt, "started_utc": started, "returncode": returncode, "error": error}
        if not transient:
            entry["outcome"] = "launched" if (error is None or api.DONE_MARKER in output) else "failed"
            attempts.append(entry)
            break
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / f"launch-attempt-{attempt}.log").write_text(output, encoding="utf-8")
        if attempt == max_attempts:
            entry["outcome"] = "transient_failure_gave_up"
            attempts.append(entry)
            print(f"warning: launch failed {attempt} times with a transient error ({error}); giving up", file=sys.stderr)
            break
        wait = backoff_s[min(attempt - 1, len(backoff_s) - 1)] if backoff_s else 0.0
        entry["outcome"] = "transient_failure_retried"
        entry["backoff_s"] = wait
        attempts.append(entry)
        print(f"warning: transient launch failure ({error}), attempt {attempt}/{max_attempts}; retrying in {wait:.0f} s", file=sys.stderr)
        sleep(wait)
    return output, attempts
