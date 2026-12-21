"""Conservative A1 coverage bounds from encoded black and white endpoints."""

from functools import lru_cache
import hashlib

ROLES = ("viewport", "black", "white", "restored")
ERROR_CODES = 4
STRESS_CODES = 8
SKY, BLOCKED, UNKNOWN = range(3)
CHANNEL_SCALE = 10**9
SCALE = 1000 * CHANNEL_SCALE
SKY_BLOCK = 8
LUMA = (299, 587, 114)


def _inverse_srgb(code):
    """Enclose one inverse-sRGB value in integer multiples of 10^-9."""
    if code <= 10:  # Integer codes at or below the sRGB linear cutoff.
        low, remainder = divmod(CHANNEL_SCALE * 25 * code, 323 * 255)
        return low, low + bool(remainder)
    numerator, denominator = 1000 * code + 55 * 255, 1055 * 255
    target = numerator**12 * CHANNEL_SCALE**5
    factor = denominator**12
    low, high = 0, CHANNEL_SCALE + 1
    while high - low > 1:
        mid = (low + high) // 2
        if mid**5 * factor <= target:
            low = mid
        else:
            high = mid
    return low, low + (low**5 * factor < target)


_INVERSE = tuple(_inverse_srgb(code) for code in range(256))


def _code_ranges(error):
    return tuple((_INVERSE[max(0, code - error)][0],
                  _INVERSE[code + error][1] if code < 255 - error else None)
                 for code in range(256))


_RANGES = {error: _code_ranges(error) for error in (ERROR_CODES, STRESS_CODES)}


def _luma(rgb, error, *, upper):
    values = [_RANGES[error][code][upper] for code in rgb]
    return None if None in values else sum(weight * value for weight, value in zip(LUMA, values))


def _compressed(x, *, upper):
    """Enclose f(x) = x/(1+x), from and into units of 1/SCALE."""
    if x is None:
        return SCALE
    base, remainder = divmod(SCALE * x, SCALE + x)
    return base + (upper and bool(remainder))


@lru_cache(maxsize=131_072)
def classify(black, white, error=ERROR_CODES):
    """Classify a pixel using only B/W RGB tuples. Return label and unknown reason."""
    if max(black) <= 1 and min(white) >= 254:
        lo = _luma(white, error, upper=False)
        hi = _luma(black, error, upper=True)
        if (12 * (lo - hi) > 11 * SCALE
                and 40 * (_compressed(lo, upper=False) - _compressed(hi, upper=True)) > 19 * SCALE):
            return SKY, None
        return UNKNOWN, "sky_window_inside_mixture_bounds"
    if black == white:
        if min(black) <= error or max(black) >= 255 - error:
            return UNKNOWN, "same_code_near_clipping"
        lo = _luma(black, error, upper=False)
        hi = _luma(black, error, upper=True)
        p = _compressed(hi, upper=True)
        u = max(0, SCALE - 4 * p)
        if (8 * (hi - lo) < max(0, SCALE - 4 * hi)
                and (p - _compressed(lo, upper=False)) * (8 * SCALE + 4 * u) < u * u):
            return BLOCKED, None
        return UNKNOWN, "same_code_can_include_transmission"
    if max(abs(b - w) for b, w in zip(black, white)) <= 1:
        return UNKNOWN, "controls_differ_by_one_code"
    return UNKNOWN, "outside_endpoint_windows"


def _aligned_sky_tile(labels, width, height):
    block = SKY_BLOCK
    for y in range(0, height - block + 1, block):
        for x in range(0, width - block + 1, block):
            if all(labels[(y + dy) * width + x:(y + dy) * width + x + block].count(SKY) == block
                   for dy in range(block)):
                return [x, y]
    return None


def _increment(issues, name, index, width):
    entry = issues.get(name)
    if entry is None:
        issues[name] = {"count": 1, "first_xy": [index % width, index // width]}
    else:
        entry["count"] += 1


def _statistics(labels, unknown_reasons):
    sky, blocked, unknown = (labels.count(label) for label in (SKY, BLOCKED, UNKNOWN))
    assert sky + blocked + unknown == len(labels)
    return {
        "sky": sky, "blocked": blocked, "unknown": unknown, "unknown_reasons": unknown_reasons,
        "classification_sha256": hashlib.sha256(labels).hexdigest(),
        "coverage_min_numerator": blocked,
        "coverage_max_numerator": len(labels) - sky,
        "coverage_denominator": len(labels),
    }


def measure(buffers, size, *, calibrate=False, calibrated=False):
    width, height = size
    n = width * height
    viewport, black, white, restored = (buffers[role] for role in ROLES)
    if width <= 0 or height <= 0 or any(len(buffers[role]) != 3 * n for role in ROLES):
        raise ValueError("Geometry RGB buffer size differs")
    issues = {}
    reasons, stress_reasons = {}, {}
    primary, stress = bytearray(n), bytearray(n)
    identical_controls = black == white
    same_restoration = viewport == restored
    for index, offset in enumerate(range(0, n * 3, 3)):
        b, w = tuple(black[offset:offset + 3]), tuple(white[offset:offset + 3])
        if not same_restoration and viewport[offset:offset + 3] != restored[offset:offset + 3]:
            _increment(issues, "restored_rgb_changed", index, width)
        if b == w:
            if tuple(viewport[offset:offset + 3]) != b:
                _increment(issues, "static_control_differs_from_viewport", index, width)
        elif any(wc < bc for bc, wc in zip(b, w)):
            _increment(issues, "white_below_black", index, width)
        primary[index], reason = classify(b, w)
        stress[index], stress_reason = classify(b, w, STRESS_CODES)
        if reason is not None:
            _increment(reasons, reason, index, width)
        if stress_reason is not None:
            _increment(stress_reasons, stress_reason, index, width)

    observed = _statistics(primary, reasons)
    sensitivity = _statistics(stress, stress_reasons)
    tile = _aligned_sky_tile(primary, width, height) if calibrate else None
    cp01 = tile is not None and observed["blocked"] > 0
    valid = not issues and (cp01 if calibrate else calibrated)
    return {
        "status": "AVAILABLE" if valid else "UNAVAILABLE",
        "checks": {
            "restored_rgb_identical": "restored_rgb_changed" not in issues,
            "white_not_below_black": "white_below_black" not in issues,
            "same_code_matches_viewport": "static_control_differs_from_viewport" not in issues,
            "cp01_calibrated": cp01 if calibrate else calibrated,
        },
        "control_issues": issues,
        "identical_controls": identical_controls,
        "calibration": {"aligned_sky_tile_xy": tile, "proved_blocked_pixel": observed["blocked"] > 0}
        if calibrate else None,
        "endpoint_observations": observed,
        "stress_observations": {**sensitivity, "additional_unknown": sensitivity["unknown"] - observed["unknown"]},
    }


def decide(structure, rust, unreal, denominator):
    """Score independent whole-viewport intervals with integer threshold tests."""
    def interval(report):
        if report.get("status") != "AVAILABLE":
            return None
        info = report["endpoint_observations"]
        low, high = info["coverage_min_numerator"], info["coverage_max_numerator"]
        if not (0 <= low <= high <= denominator == info["coverage_denominator"]):
            raise ValueError("Invalid endpoint coverage interval")
        return low, high

    r, u = interval(rust), interval(unreal)

    def threshold(worst_pass, best_pass):
        if worst_pass:
            return "PASS"
        return "UNAVAILABLE" if best_pass else "FAIL"

    checks = {"structure": structure["status"]}
    for engine, bounds in (("rust", r), ("unreal", u)):
        checks[f"{engine}_minimum_coverage"] = ("UNAVAILABLE" if bounds is None
                                                else threshold(50 * bounds[0] >= denominator,
                                                               50 * bounds[1] >= denominator))
    delta = None
    if r is not None and u is not None:
        best, worst = max(0, r[0] - u[1], u[0] - r[1]), max(r[1] - u[0], u[1] - r[0])
        delta = {"best_numerator": best, "worst_numerator": worst, "denominator": denominator}
    checks["maximum_coverage_delta"] = ("UNAVAILABLE" if delta is None
                                         else threshold(20 * worst <= denominator, 20 * best <= denominator))
    failed = [name for name, value in checks.items() if value == "FAIL"]
    unavailable = [name for name, value in checks.items() if value == "UNAVAILABLE"]
    return {
        "status": "FAIL" if failed else "UNAVAILABLE" if unavailable else "PASS",
        "structure": structure, "checks": checks, "failed_checks": failed,
        "unavailable_checks": unavailable, "coverage_delta_bounds": delta,
    }
