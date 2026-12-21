"""Pre-registered U03 four-sample bounds for the offline geometry-v2 gate."""

from collections import Counter
from functools import lru_cache
from itertools import product
import math

import geometry_mask as mask
from evidence import require

LUMA = (0.299, 0.587, 0.114)
TRANSMISSION = 0.58
SCALE = 200
EPSILON = 1e-12  # Floating-point comparisons only, not an image tolerance.
COUNTS = tuple((n, s, SCALE - 50*n - 29*s) for n in range(5) for s in range(5-n))
ZERO = (0, 0, 0)
WHITE = (1, 1, 1)
RUST_MODEL = "rust_linear_msaa_geometry_v2"
UE_MODEL = "ue_metal_hdr_pretonemap_geometry_v2"


def require_ue_path(report):
    """Check the captured branch predicates. The actual attachment is unobserved."""
    metadata = report["geometry_mask"]
    require(type(metadata.get("output_frame_index")) is int and metadata["output_frame_index"] == 0
            and type(report.get("scene_view_aa")) is int and report["scene_view_aa"] == 3
            and all(metadata.get(key) is True for key in
                    ("rhi_supports_float_rgba_render_target", "rhi_supports_shader_framebuffer_fetch",
                     "metal_mobile_shader_platform"))
            and all(frame.get("view_family_post_processing") is True for frame in metadata["frames"]),
            "UE controls lack the fixed-dither Metal mobile HDR resolve predicates")


def luma(rgb):
    return sum(a*b for a, b in zip(LUMA, rgb, strict=True))


def transform(rgb):
    factor = 1 / (1 + luma(rgb))
    return tuple(value * factor for value in rgb)


def inverse(rgb):
    factor = 1 / (1 - luma(rgb))
    return tuple(value * factor for value in rgb)


def rgb_interval(codes):
    return tuple(mask.LOW[code] for code in codes), tuple(mask.HIGH[code] for code in codes)


def within(rgb, bounds):
    lo, hi = bounds
    return all(math.isfinite(x) and low - EPSILON <= x <= high + EPSILON
               for x, low, high in zip(rgb, lo, hi, strict=True))


def _p_domain(bounds, codes, *, clipped):
    lo, hi = bounds
    low = luma(lo)
    if clipped and max(codes) >= 254:
        return low / (1 + low), 1.0
    high = luma(hi)
    return low / (1 + low), high / (1 + high)


def _linear_witness(bounds, clear, transmission, *, clipped=False, colors=None):
    """Require one shared foreground per channel across all three observations."""
    for j, channel in enumerate(clear):
        shifts = (0, transmission, channel * transmission)
        lower = max(0, *(bounds[i][0][j] - shifts[i] for i in range(3)))
        upper = min(math.inf if clipped and colors[i][j] >= 254 else bounds[i][1][j] - shifts[i]
                    for i in range(3))
        if transmission == 1:
            upper = min(upper, 0)
        if lower > upper + EPSILON:
            return False
    return True


def _phi(h, q):
    remaining = 1 - q
    return TRANSMISSION*h*remaining*remaining / (1 + TRANSMISSION*h*remaining)


def _ue_candidates(domains, clear_luma):
    """Conservative luma projection allowing each glass sample its own radiance."""
    (lb, hb), (lw, hw), (lv, hv) = domains
    for n, s, units in COUNTS:
        bare, glass = n/4, s/4
        opaque = 1 - bare - glass
        if glass:
            qlo = max(0, (lb - opaque)/glass)
            qhi = min(1, hb/glass)
            if qlo > qhi + EPSILON:
                continue
        else:
            qlo = qhi = 0
        low, high = lb, min(hb, 1 - bare)
        for h, observed_lo, observed_hi in ((1, lw, hw), (clear_luma, lv, hv)):
            sky = bare*h/(1+h)
            # Jensen's inequality below and the endpoint chord above.
            low = max(low, observed_lo - (sky + glass*(1-qlo)*_phi(h, 0)))
            high = min(high, observed_hi - (sky + glass*_phi(h, qhi)))
        if low <= high + EPSILON:
            yield n, s, units


def _closest_weighted(lo, hi, weighted):
    low = luma(lo)
    high = luma(hi)
    if weighted < low - EPSILON or weighted > high + EPSILON:
        return None
    fraction = min(1, max(0, (weighted-low)/(high-low))) if high > low else 0
    return tuple(a + fraction*(b-a) for a, b in zip(lo, hi, strict=True))


def _pixel_witness(bounds, clears, bare, glass, opaque, q, p):
    """Construct a common RGB witness with equal glass radiance across its samples."""
    # Fixed p and q make every channel constraint affine in normalized glass U.
    deltas = []
    for clear in clears:
        h = luma(clear)
        k = TRANSMISSION*(1-q)/(1 + TRANSMISSION*(1-q)*h)
        sky = transform(clear)
        deltas.append((tuple(bare*x + glass*k*c for x, c in zip(sky, clear, strict=True)),
                       glass*k*h, bare*h/(1+h) + glass*_phi(h, q)))
    p_ranges, u_lo, u_hi = [], [], []
    for j, weight in enumerate(LUMA):
        lower = [(0, glass)]
        upper = [(0, glass)] if opaque == 0 else []
        for (lo, hi), (base, slope, delta) in zip(bounds, deltas, strict=True):
            scale = 1 - p - delta
            if scale <= 0:
                return False
            lower.append((lo[j]*scale - base[j], slope))
            upper.append((hi[j]*scale - base[j], slope))
        low, high = 0.0, q/weight
        for (a, b), (c, d) in product(lower, upper):
            slope = b - d
            if abs(slope) < EPSILON:
                if a > c + EPSILON:
                    return False
            elif slope > 0:
                high = min(high, (c - a)/slope)
            else:
                low = max(low, (c - a)/slope)
        if low > high + EPSILON:
            return False
        u_lo.append(low)
        u_hi.append(max(low, high))
        p_ranges.append((lower, upper))
    u = _closest_weighted(u_lo, u_hi, q)
    if u is None:
        return False
    p_lo, p_hi = [], []
    for (lower, upper), uj in zip(p_ranges, u, strict=True):
        lo = max(a+b*uj for a, b in lower)
        hi = min(a+b*uj for a, b in upper)
        if lo > hi + EPSILON:
            return False
        p_lo.append(lo)
        p_hi.append(max(lo, hi))
    baseline = _closest_weighted(p_lo, p_hi, p)
    if baseline is None or luma(u) >= 1:
        return False
    a = inverse(u)
    if opaque:
        normalized = tuple(max(0, (b-glass*x)/opaque) for b, x in zip(baseline, u, strict=True))
        if luma(normalized) >= 1:
            return False
        fixed = transform(inverse(normalized))
    else:
        fixed = ZERO
    for clear, interval in zip(clears, bounds, strict=True):
        sky = transform(clear)
        tinted = transform(tuple(x + TRANSMISSION*c for x, c in zip(a, clear, strict=True)))
        pixel = tuple(bare*x + glass*y + opaque*z for x, y, z in zip(sky, tinted, fixed, strict=True))
        if luma(pixel) >= 1 or not within(inverse(pixel), interval):
            return False
    return True


def _p_for_opaque(bounds, clears, bare, lo, hi):
    """Intersect the affine luma constraints exactly for sky/opaque mixtures."""
    lower, upper = [], []
    for j in range(3):
        below, above = [(0, 0)], []
        for clear, (low, high) in zip(clears, bounds, strict=True):
            sky = transform(clear)
            delta = bare*luma(sky)
            below.append((low[j]*(1-delta) - bare*sky[j], -low[j]))
            above.append((high[j]*(1-delta) - bare*sky[j], -high[j]))
        lower.append(below)
        upper.append(above)
    inequalities = [((a, b), (c, d)) for low, high in zip(lower, upper, strict=True)
                    for (a, b), (c, d) in product(low, high)]
    for choices in product(*lower):
        a, b = zip(*choices, strict=True)
        inequalities.append(((luma(a), luma(b)), (0, 1)))
    for choices in product(*upper):
        a, b = zip(*choices, strict=True)
        inequalities.append(((0, 1), (luma(a), luma(b))))
    for (a, b), (c, d) in inequalities:
        slope = b-d
        if abs(slope) < EPSILON:
            if a > c + EPSILON:
                return None
        elif slope > 0:
            hi = min(hi, (c-a)/slope)
        else:
            lo = max(lo, (c-a)/slope)
    return (lo+hi)/2 if lo <= hi + EPSILON else None


def _samples(lo, hi):
    """Deterministic witness search. Unsearched points remain in the outer bound."""
    if lo <= hi + EPSILON:
        yield (lo+hi)/2
        if hi - lo > EPSILON:
            for i in (4, 12, 2, 6, 10, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 16):
                yield lo + (hi-lo)*i/16


def _glass_range(domains, bare, glass, opaque, clear_luma):
    """Narrow the equal-radiance witness q using the two monotone luma responses."""
    (lb, hb), (lw, hw), (lv, hv) = domains
    lo, hi = max(0, (lb-opaque)/glass), min(1, hb/glass)
    for h, low, high in ((1, lw, hw), (clear_luma, lv, hv)):
        if lo > hi + EPSILON:
            break
        sky = bare*h/(1+h)
        # delta = sky + glass * x*u²/(1+x*u), with u = 1-q and x = t*h.
        x = TRANSMISSION*h
        for wanted, lower in (((low-hb-sky)/glass, True), ((high-lb-sky)/glass, False)):
            if wanted < 0:
                if not lower:
                    return 1.0, 0.0
                continue
            u = (wanted + math.sqrt(wanted*wanted + 4*wanted/x))/2
            if lower:
                hi = min(hi, 1-u)
            else:
                lo = max(lo, 1-u)
    return lo, hi


def _ue_witness(bounds, domains, clear, candidates):
    clears = (ZERO, WHITE, clear)
    clear_luma = luma(clear)
    (lb, hb), (lw, hw), (lv, hv) = domains
    for n, s, _ in candidates:
        bare, glass = n/4, s/4
        opaque = 1-bare-glass
        if s == 4:
            if _linear_witness(bounds, clear, TRANSMISSION):
                return True
            # With equal glass radiance and no other samples, f and its inverse cancel.
            continue
        if not s:
            dw, dv = bare/2, bare*clear_luma/(1+clear_luma)
            p = _p_for_opaque(bounds, clears, bare, max(lb, lw-dw, lv-dv, 0),
                              min(hb, hw-dw, hv-dv, opaque))
            if p is not None and _pixel_witness(bounds, clears, bare, 0, opaque, 0, p):
                return True
        else:
            for q in _samples(*_glass_range(domains, bare, glass, opaque, clear_luma)):
                if not 0 <= q < 1:
                    continue
                dw = bare/2 + glass*_phi(1, q)
                dv = bare*clear_luma/(1+clear_luma) + glass*_phi(clear_luma, q)
                lo = max(lb, lw-dw, lv-dv, glass*q)
                hi = min(hb, hw-dw, hv-dv, glass*q+opaque)
                if any(_pixel_witness(bounds, clears, bare, glass, opaque, q, p)
                       for p in _samples(lo, hi)):
                    return True
    return False


@lru_cache(maxsize=65536)
def _pixel(black, white, viewport, clear, unreal):
    colors = (black, white, viewport)
    bounds = tuple(rgb_interval(codes) for codes in colors)
    clipped = any(max(codes) >= 254 for codes in colors)
    is_sky = within(ZERO, bounds[0]) and within(WHITE, bounds[1]) and within(clear, bounds[2])
    identical = black == white == viewport
    if any(w < b for w, b in zip(white, black, strict=True)):
        return None, "white_decreased"
    if black == white and not identical:
        return None, "static_controls_viewport_changed"
    if unreal:
        possible = tuple(_ue_candidates(tuple(_p_domain(b, c, clipped=True)
                                              for b, c in zip(bounds, colors, strict=True)), luma(clear)))
        verified = bool(possible) and (identical or is_sky or _ue_witness(
            bounds, tuple(_p_domain(b, c, clipped=False) for b, c in zip(bounds, colors, strict=True)),
            clear, possible))
    else:
        possible = tuple((n, s, value) for n, s, value in COUNTS
                         if _linear_witness(bounds, clear, (SCALE-value)/SCALE,
                                            clipped=True, colors=colors))
        verified = bool(possible) and (identical or is_sky or any(
            _linear_witness(bounds, clear, (SCALE-value)/SCALE) for _, _, value in possible))
    if not possible:
        return None, "no_physical_coverage_candidate"
    if not verified:
        return None, "no_common_finite_rgb_witness"
    lo = min(row[2] for row in possible)
    hi = max(row[2] for row in possible)
    return (lo, hi, is_sky, identical, clipped), None


def measure(buffers, size, clear, *, unreal, calibrate=False, calibrated=False):
    model = UE_MODEL if unreal else RUST_MODEL
    if not unreal:
        linear = mask.measure(buffers, size, clear, calibrate=calibrate, calibrated=calibrated)
    else:
        mask.require_restoration(buffers["viewport"], buffers["restored"], size)
        require(calibrate or calibrated, "Geometry controls require a valid CP01 calibration")
        linear = None
    width, height = size
    clear = tuple(clear)
    calibration = "independently_confirmed" if calibrate else "established_at_CP01"
    sky = bytearray(width * height) if calibrate else None
    foreground = False
    totals = Counter()
    issues = {}
    lo_total = hi_total = 0
    images = [memoryview(buffers[role]) for role in ("black", "white", "viewport")]
    require(all(len(image) == width*height*3 for image in images), "Geometry RGB buffer size differs")
    # Count exact nine-byte observations a strip at a time. The second pass only
    # handles calibration pixels or collects failure coordinates when necessary.
    for y in range(0, height, 32):
        start, end = y*width*3, min(y+32, height)*width*3
        strip = Counter(zip(*(zip(image[start:end:3], image[start+1:end:3], image[start+2:end:3])
                              for image in images), strict=True))
        unproven, sky_colors = {}, set()
        for colors, count in strip.items():
            pixel, failure = _pixel(*colors, clear, unreal)
            if failure:
                unproven[colors] = failure
                totals["unproven_pixels"] += count
                continue
            lo, hi, is_sky, identical, clipped = pixel
            lo_total += lo*count
            hi_total += hi*count
            totals["ambiguous_pixels"] += count if lo != hi else 0
            totals["potentially_clipped_pixels"] += count if clipped else 0
            totals["identical_control_pixels"] += count if identical else 0
            if calibrate:
                if is_sky and lo == hi == 0:
                    sky_colors.add(colors)
                foreground |= identical and lo == hi == SCALE
        if unproven or sky_colors:
            for off in range(start, end, 3):
                colors = tuple(tuple(image[off:off+3]) for image in images)
                if colors in unproven:
                    pixel = off//3
                    mask._issue(issues, unproven[colors], 1, [[pixel % width, pixel // width]])
                if sky is not None and colors in sky_colors:
                    sky[off//3] = 1
    diagnostics = {"model": model, "restore_matched": True, **{key: totals[key] for key in
                   ("unproven_pixels", "ambiguous_pixels", "potentially_clipped_pixels", "identical_control_pixels")}}
    diagnostics["linear_estimate"] = (linear if linear is not None else
                                      {"status": "NOT_APPLICABLE", "reason": "Metal HDR pre-tonemap resolve"})
    if issues:
        raise mask.PhysicalMismatch("Geometry controls are incompatible with the fixed resolve model",
                                    **diagnostics, physical_mismatches=issues)
    if calibrate:
        block = mask.SKY_BLOCK
        found_sky = any(all(sky[(y+dy)*width+x:(y+dy)*width+x+block].count(1) == block
                            for dy in range(block))
                        for y in range(0, height-block+1, block) for x in range(0, width-block+1, block))
        if not (found_sky and foreground):
            raise mask.PhysicalMismatch("CP01 lacks uniquely calibrated sky or stationary opaque foreground",
                                        **diagnostics, calibration="unavailable",
                                        pure_sky_block_found=found_sky, static_foreground_found=foreground)
    denominator = SCALE*width*height
    return {**diagnostics, "calibration": calibration, "fully_occluded": lo_total == denominator,
            "coverage_min_numerator": lo_total, "coverage_max_numerator": hi_total,
            "coverage_denominator": denominator, "mean_coverage_bounds": [lo_total/denominator, hi_total/denominator]}


def decision(structure, rust, unreal):
    denominator = rust["coverage_denominator"]
    require(unreal["coverage_denominator"] == denominator, "Geometry coverage dimensions differ")
    rl, rh = rust["coverage_min_numerator"], rust["coverage_max_numerator"]
    ul, uh = unreal["coverage_min_numerator"], unreal["coverage_max_numerator"]
    best, worst = max(0, rl-uh, ul-rh), max(rh-ul, uh-rl)

    def threshold(worst_pass, best_pass):
        return "PASS" if worst_pass else "UNAVAILABLE" if best_pass else "FAIL"

    checks = {"structure": structure["status"],
              "rust_minimum_coverage": threshold(50*rl >= denominator, 50*rh >= denominator),
              "unreal_minimum_coverage": threshold(50*ul >= denominator, 50*uh >= denominator),
              "maximum_coverage_delta": threshold(20*worst <= denominator, 20*best <= denominator)}
    status = "FAIL" if "FAIL" in checks.values() else "UNAVAILABLE" if "UNAVAILABLE" in checks.values() else "PASS"
    return {"status": status, "structure_pass": structure["status"] == "PASS", "ssim": structure["ssim"],
            "min_tile_ssim": structure["min_tile_ssim"], "checks": checks,
            "coverage_delta_bounds": [best/denominator, worst/denominator],
            "failed_checks": [name for name, value in checks.items() if value == "FAIL"],
            "unavailable_checks": [name for name, value in checks.items() if value == "UNAVAILABLE"]}
