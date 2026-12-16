"""Statistical analysis, frame-interval pacing metrics, and paired bootstrap CIs."""

from __future__ import annotations

import math
import random
from typing import Sequence


def percentile(sorted_values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile q in [0, 100] over sorted finite values."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = min(len(sorted_values) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def summarize_samples(values: Sequence[float]) -> dict[str, float | int | None]:
    """Compute summary statistics over finite values. Returns None metrics for empty inputs."""
    clean = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    n = len(clean)
    if n == 0:
        return {
            "count": 0,
            "min": None,
            "p50": None,
            "median": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
            "mean": None,
            "std": None,
            "iqr": None,
        }
    mean = sum(clean) / n
    var = sum((x - mean) ** 2 for x in clean) / max(1, n - 1) if n > 1 else 0.0
    p25 = percentile(clean, 25.0)
    p50 = percentile(clean, 50.0)
    p75 = percentile(clean, 75.0)
    return {
        "count": n,
        "min": clean[0],
        "p50": p50,
        "median": p50,
        "p90": percentile(clean, 90.0),
        "p95": percentile(clean, 95.0),
        "p99": percentile(clean, 99.0),
        "max": clean[-1],
        "mean": mean,
        "std": math.sqrt(var),
        "iqr": (p75 - p25) if (p75 is not None and p25 is not None) else None,
    }


def analyze_frame_intervals(
    intervals_ms: Sequence[float],
    target_fps: int = 60,
    jitter_tolerance_ms: float = 1.0,
) -> dict[str, float | int | bool | None]:
    """Analyze display-link tick intervals (not compositor presentation times) against the target refresh deadline."""
    budget_ms = 1000.0 / float(target_fps)
    threshold_ms = budget_ms + jitter_tolerance_ms
    clean = [float(x) for x in intervals_ms if x is not None and math.isfinite(float(x)) and float(x) > 0.0]
    summary = summarize_samples(clean)
    if not clean:
        return {
            **summary,
            "target_fps": target_fps,
            "budget_ms": budget_ms,
            "missed_deadlines": None,
            "expected_intervals": 0,
            "missed_rate": None,
            "delivered_fps": None,
            "passes_1pct_gate": False,
        }
    total_ms = sum(clean)
    expected_intervals = max(len(clean), round(total_ms / budget_ms))
    missed = sum(1 for dt in clean if dt > threshold_ms)
    # Also account for any multi-frame stalls where dt > 1.5 * budget_ms
    extra_dropped_slots = sum(max(0, round(dt / budget_ms) - 1) for dt in clean if dt > 1.5 * budget_ms)
    total_missed = max(missed, extra_dropped_slots)
    missed_rate = total_missed / max(1, expected_intervals)
    delivered_fps = (len(clean) * 1000.0) / total_ms if total_ms > 0.0 else None
    return {
        **summary,
        "target_fps": target_fps,
        "budget_ms": budget_ms,
        "missed_deadlines": total_missed,
        "expected_intervals": expected_intervals,
        "missed_rate": missed_rate,
        "delivered_fps": delivered_fps,
        "passes_1pct_gate": missed_rate < 0.01,
    }


def relative_improvement(rust_value: float | None, unity_value: float | None, higher_is_better: bool = False) -> float | None:
    """Compute paired relative improvement.

    Lower-is-better: 1 - rust / unity
    Higher-is-better: rust / unity - 1
    Returns None if either value is missing or non-finite, or unity_value <= 0: the ratio is then
    undefined, never "0% improvement". Callers report None as undefined and fall back to the
    absolute difference.
    """
    if rust_value is None or unity_value is None:
        return None
    if not (math.isfinite(rust_value) and math.isfinite(unity_value)):
        return None
    if unity_value <= 0.0:
        return None
    if higher_is_better:
        return (rust_value / unity_value) - 1.0
    return 1.0 - (rust_value / unity_value)


def paired_bootstrap_ci(
    rust_trials: Sequence[float],
    unity_trials: Sequence[float],
    higher_is_better: bool = False,
    resamples: int = 10000,
    seed: int = 42,
) -> dict[str, float | int | bool | str | None]:
    """Compute the paired median-ratio relative improvement and its 95% bootstrap CI.

    `rust_trials[i]` and `unity_trials[i]` must be one explicit pair (see compare.pair_runs). Pairs
    with a missing or non-finite value are dropped; a zero Unity value is kept. When the Unity
    median is 0 the improvement is undefined (`improvement_median_ratio` None,
    `improvement_defined` False) and `median_difference` (rust - unity) is the comparable number.
    A bootstrap resample whose Unity median is 0 has no ratio; if any resample has none, the CI is
    undefined too rather than computed from the remainder.
    """
    empty: dict[str, float | int | bool | str | None] = {
        "n": 0,
        "rust_median": None,
        "unity_median": None,
        "median_difference": None,
        "improvement_median_ratio": None,
        "improvement_defined": False,
        "note": "no complete pairs",
        "ci95_low": None,
        "ci95_high": None,
        "reliable_ci": False,
    }
    if len(rust_trials) != len(unity_trials) or len(rust_trials) == 0:
        return empty
    pairs = [
        (float(r), float(u))
        for r, u in zip(rust_trials, unity_trials)
        if r is not None and u is not None and math.isfinite(float(r)) and math.isfinite(float(u))
    ]
    n = len(pairs)
    if n == 0:
        return empty

    def medians(sample: Sequence[tuple[float, float]]) -> tuple[float, float]:
        r_med = percentile(sorted(x[0] for x in sample), 50.0)
        u_med = percentile(sorted(x[1] for x in sample), 50.0)
        assert r_med is not None and u_med is not None
        return r_med, u_med

    r_med, u_med = medians(pairs)
    point_est = relative_improvement(r_med, u_med, higher_is_better=higher_is_better)
    out: dict[str, float | int | bool | str | None] = {
        "n": n,
        "rust_median": r_med,
        "unity_median": u_med,
        "median_difference": r_med - u_med,
        "improvement_median_ratio": point_est,
        "improvement_defined": point_est is not None,
        "note": "" if point_est is not None else "undefined: Unity median <= 0; use median_difference",
        "ci95_low": None,
        "ci95_high": None,
        "reliable_ci": False,
    }
    if point_est is None or n < 3:
        return out

    rng = random.Random(seed)
    boot: list[float] = []
    for _ in range(resamples):
        drawn = [pairs[rng.randrange(n)] for _ in range(n)]
        val = relative_improvement(*medians(drawn), higher_is_better=higher_is_better)
        if val is None:
            out["note"] = "CI undefined: some bootstrap resamples have a Unity median <= 0"
            return out
        boot.append(val)
    boot.sort()
    out["ci95_low"] = percentile(boot, 2.5)
    out["ci95_high"] = percentile(boot, 97.5)
    out["reliable_ci"] = n >= 10
    return out
