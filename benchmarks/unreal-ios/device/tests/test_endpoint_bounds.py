import hashlib
from itertools import product
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import endpoint_bounds as a1


def rgb(code):
    return (code,) * 3


def fixture(background, foreground, *, hole=False, bad_restore=False, bad_same_code=False):
    size = (9, 8)
    b, w, v = bytearray(), bytearray(), bytearray()
    for y, x in product(range(size[1]), range(size[0])):
        sky = x < 8 and not (hole and x == 7 and y == 7)
        bb, ww = (rgb(background[0]), rgb(background[1])) if sky else (rgb(foreground),) * 2
        b.extend(bb)
        w.extend(ww)
        code = (85, 160, 190) if sky else bb
        if bad_same_code and x == 8 and y == 0:
            code = (bb[0] + 1, bb[1], bb[2])
        v.extend(code)
    r = v.copy()
    if bad_restore:
        r[-1] ^= 1
    return {"viewport": v, "restored": r, "black": b, "white": w}, size


class EndpointTests(unittest.TestCase):
    def test_sky_acceptance_is_channelwise(self):
        for b in product((0, 1), repeat=3):
            for w in product((254, 255), repeat=3):
                self.assertEqual(a1.classify(b, w), (a1.SKY, None))
        for i in range(3):
            b = [0] * 3
            b[i] = 2
            self.assertEqual(a1.classify(tuple(b), rgb(255))[0], a1.UNKNOWN)
            w = [255] * 3
            w[i] = 253
            self.assertEqual(a1.classify(rgb(0), tuple(w))[0], a1.UNKNOWN)

    def test_full_blockage_requires_strict_same_code_and_range(self):
        self.assertEqual(a1.classify(rgb(32), rgb(32)), (a1.BLOCKED, None))
        for codes in ((4, 32, 32), (32, 251, 32), (32, 32, 255), rgb(155), rgb(210)):
            self.assertEqual(a1.classify(codes, codes)[0], a1.UNKNOWN)
        self.assertEqual(a1.classify(rgb(32), (32, 33, 32)),
                         (a1.UNKNOWN, "controls_differ_by_one_code"))
        self.assertEqual(a1.classify(rgb(88), rgb(255))[0], a1.UNKNOWN)

    def test_inverse_srgb_encloses_every_code(self):
        for code in range(256):
            s = code / 255
            real = s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055)**2.4
            lo, hi = a1._inverse_srgb(code)
            self.assertLessEqual(lo / a1.CHANNEL_SCALE, real + 1e-14)
            self.assertGreaterEqual(hi / a1.CHANNEL_SCALE, real - 1e-14)
            self.assertLessEqual(hi - lo, 1)

    def test_possible_resolves_never_prove_incorrect_endpoints(self):
        rng = random.Random(48)

        def sample(kind, t):
            if kind == 0:
                return [0.0] * 3, [1.0] * 3
            color = [rng.choice((0.0, 0.005, 0.035, 0.25, 0.99, 1.2, 3.5, 12.0)) for _ in range(3)]
            return color, color if kind == 1 else [c + t for c in color]

        def y(rgb_value):
            return sum(c * weight / 1000 for c, weight in zip(rgb_value, a1.LUMA))

        def resolve(cloud, mode):
            if mode == "clipped_box":
                cloud = [[min(c, 1) for c in pix] for pix in cloud]
            elif mode == "hdr":
                cloud = [[c / (1 + y(pix)) for c in pix] for pix in cloud]
            average = [sum(channel) / len(channel) for channel in zip(*cloud)]
            return [c / (1 - y(average)) for c in average] if mode == "hdr" else average

        def encoded(color, bias):
            values = [12.92 * c if c <= 0.0031308 else 1.055 * c**(1 / 2.4) - 0.055 for c in color]
            return tuple(min(255, max(0, round(255 * c) + delta)) for c, delta in zip(values, bias))

        trials = 0
        for count in (1, 2, 4):
            for kinds in product(range(3), repeat=count):
                for t, mode in product((0.5, 0.58, 2/3), ("clipped_box", "linear_box", "hdr")):
                    for _ in range(4):
                        black, white = zip(*(sample(kind, t) for kind in kinds))
                        b, w = resolve(black, mode), resolve(white, mode)
                        for error in (4, 8):
                            for sign in (-1, 0, 1):
                                biases = (sign * error, -sign * error, sign * error)
                                label, _ = a1.classify(encoded(b, biases), encoded(w, biases[::-1]), error)
                                if label == a1.SKY:
                                    self.assertEqual(set(kinds), {0})
                                elif label == a1.BLOCKED:
                                    self.assertEqual(set(kinds), {1})
                                trials += 1
        self.assertEqual(trials, 20_088)

    def test_exact_rgb_restoration_calibration_and_hashes(self):
        frames, size = fixture((0, 255), 32)
        report = a1.measure(frames, size, calibrate=True)
        self.assertEqual(report["status"], "AVAILABLE")
        self.assertEqual(report["calibration"]["aligned_sky_tile_xy"], [0, 0])
        obs = report["endpoint_observations"]
        self.assertEqual((obs["sky"], obs["blocked"], obs["unknown"]), (64, 8, 0))
        self.assertEqual(obs["classification_sha256"], hashlib.sha256((bytes(8) + b"\1") * 8).hexdigest())
        # V can change arbitrarily where B and W differ if R matches.
        frames["viewport"][:3] = bytes((9, 12, 42))
        frames["restored"][:3] = frames["viewport"][:3]
        self.assertEqual(a1.measure(frames, size, calibrate=True), report)

    def test_calibration_fails_on_one_missing_sky_pixel_or_no_blockage(self):
        for frames, size in (fixture((0, 255), 32, hole=True), fixture((0, 255), 255)):
            result = a1.measure(frames, size, calibrate=True)
            self.assertEqual(result["status"], "UNAVAILABLE")
            self.assertFalse(result["checks"]["cp01_calibrated"])

    def test_static_same_code_is_conditional_and_clipping_stays_unknown(self):
        image = bytes(rgb(250)) * 64
        frames = dict.fromkeys(a1.ROLES, image)
        no_cp01 = a1.measure(frames, (8, 8), calibrate=True)
        self.assertEqual(no_cp01["status"], "UNAVAILABLE")
        later = a1.measure(frames, (8, 8), calibrated=True)
        self.assertEqual(later["status"], "AVAILABLE")
        self.assertEqual(later["endpoint_observations"]["unknown"], 64)

    def test_control_errors_are_per_pixel_with_first_coordinate(self):
        frames, size = fixture((0, 255), 32, bad_restore=True, bad_same_code=True)
        frames["white"][:3] = bytes((0, 254, 254))
        frames["black"][:3] = bytes((1, 1, 1))
        report = a1.measure(frames, size, calibrate=True)
        self.assertEqual(report["status"], "UNAVAILABLE")
        self.assertEqual(report["control_issues"], {
            "restored_rgb_changed": {"count": 1, "first_xy": [8, 7]},
            "static_control_differs_from_viewport": {"count": 1, "first_xy": [8, 0]},
            "white_below_black": {"count": 1, "first_xy": [0, 0]},
        })

    def test_eight_code_stress_does_not_change_primary_labels(self):
        frames, size = fixture((1, 254), 8)
        report = a1.measure(frames, size, calibrate=True)
        self.assertEqual(report["status"], "AVAILABLE")
        self.assertGreater(report["stress_observations"]["additional_unknown"], 0)
        self.assertEqual(report["endpoint_observations"]["blocked"], 8)


def observation(lo, hi, n):
    return {"status": "AVAILABLE", "endpoint_observations": {
        "coverage_min_numerator": lo, "coverage_max_numerator": hi, "coverage_denominator": n}}


class DecisionTests(unittest.TestCase):
    def decide(self, r, u, n, struct="PASS"):
        return a1.decide({"status": struct}, observation(*r, n), observation(*u, n), n)

    def test_integer_equalities_and_adjacent_values(self):
        n = 100
        for difference, verdict in ((4, "PASS"), (5, "PASS"), (6, "FAIL")):
            self.assertEqual(self.decide((2, 2), (2 + difference,) * 2, n)["status"], verdict)
        self.assertEqual(self.decide((1, 1), (2, 2), n)["status"], "FAIL")
        self.assertEqual(self.decide((1, 2), (2, 2), n)["status"], "UNAVAILABLE")

    def test_native_discrete_boundaries(self):
        n = 1208 * 2624
        lo, max_gap = 63_396, 158_489
        self.assertEqual(self.decide((lo, lo), (lo + max_gap,) * 2, n)["status"], "PASS")
        self.assertEqual(self.decide((lo, lo), (lo + max_gap + 1,) * 2, n)["status"], "FAIL")
        self.assertEqual(self.decide((lo - 1,) * 2, (lo, lo), n)["status"], "FAIL")

    def test_unknown_crossings_and_independence(self):
        score = self.decide((10, 25), (10, 25), 100)
        self.assertEqual(score["status"], "UNAVAILABLE")
        self.assertEqual(score["coverage_delta_bounds"],
                         {"best_numerator": 0, "worst_numerator": 15, "denominator": 100})
        self.assertEqual(self.decide((10, 15), (22, 40), 100)["status"], "FAIL")

    def test_complete_failure_retained_when_other_evidence_is_unavailable(self):
        unavailable = {"status": "UNAVAILABLE"}
        structure = a1.decide({"status": "FAIL"}, unavailable, unavailable, 100)
        self.assertEqual(structure["failed_checks"], ["structure"])
        self.assertEqual(structure["status"], "FAIL")
        minimum = a1.decide({"status": "UNAVAILABLE"}, unavailable, observation(1, 1, 100), 100)
        self.assertEqual(minimum["failed_checks"], ["unreal_minimum_coverage"])
        self.assertEqual(minimum["status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
