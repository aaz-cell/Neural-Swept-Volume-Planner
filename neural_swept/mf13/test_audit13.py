"""Isolated proof/quality tests, no access to outcome tables."""
import json
import unittest

import numpy as np

import threshold11
from audit13 import GATES, LEVELS, quality, segment_jerk
from protocol import Grid, coeff, partition


def blank():
    return Grid(np.zeros((100, 100), dtype=bool), .1).setup()


def scene(q, t):
    return "rect", np.asarray(q, dtype=float), np.asarray(t, dtype=float), None


class ReviewTests(unittest.TestCase):
    def test_exact_integral_and_units(self):
        rng = np.random.default_rng(130031)
        c = rng.standard_normal((12, 6, 3))
        dt = np.geomspace(.04, 6., len(c))
        xy, yaw = segment_jerk(c, dt).T
        # Independent Gauss-Legendre quadrature in real time.
        x, weights = np.polynomial.legendre.leggauss(7)
        tt = dt[:, None] * (x + 1) / 2
        j = sum(c[:, None, k] * (k * (k - 1) * (k - 2))
                * tt[:, :, None] ** (k - 3) for k in range(3, 6))
        v = ((j ** 2) * weights[None, :, None]).sum(axis=1) * dt[:, None] / 2
        np.testing.assert_allclose(xy, v[:, 0] + v[:, 1], rtol=2e-13)
        np.testing.assert_allclose(yaw, v[:, 2], rtol=2e-13)
        twice_as_long = c * 2. ** -np.arange(6)[None, :, None]
        np.testing.assert_allclose(segment_jerk(twice_as_long, 2*dt),
                                   segment_jerk(c, dt) / 32, rtol=1.e-13)

    def test_cross_pi(self):
        sc = scene([[2., 2., 3.1], [2.5, 2., 3.14], [3., 2., 3.2]], [2., 2.])
        _, q, t, _ = sc
        c = coeff(q, t)
        r = quality(blank(), sc, c, t)
        json.dumps(r, allow_nan=False)
        self.assertEqual(r["recheck_ok"], 1)
        self.assertEqual(r["rms_yaw"], 0.)
        # The stored heading is continuous, including past pi.
        self.assertLess(r["jerk_yaw"], .1)
        self.assertGreater(r["jerk_yaw"], 0.)
        self.assertEqual(sum(r[f"p{mm}"] for mm in LEVELS), len(LEVELS))
        c[1, 0, 2] -= 2*np.pi
        r = quality(blank(), sc, c, t)
        self.assertGreater(r["seam_err"], 6.)
        self.assertEqual(r["recheck_ok"], 0)

    def test_changed_total_or_pva(self):
        sc = scene([[2, 2, 0], [2.5, 2, 0], [3, 2, 0]], [3, 3])
        _, q, t, _ = sc
        for q1, t1 in [(q.copy(), t + .1), (q + .01, t)]:
            r = quality(blank(), sc, coeff(q1, t1), t1)
            self.assertEqual(r["p90"], 1)
            self.assertEqual(r["recheck_ok"], 0)

    def test_dynamic_or_seam_violation(self):
        sc = scene([[2, 2, 0], [2.5, 2, 0], [3, 2, 0]], [.2, .2])
        _, q, t, _ = sc
        r = quality(blank(), sc, coeff(q, t), t)
        self.assertEqual((r["p90"], r["limits_ok"], r["recheck_ok"]), (1, 0, 0))
        sc = scene(q, [2., 2.])
        c = coeff(q, sc[2])
        c[0, 3, 1] += .001
        r = quality(blank(), sc, c, sc[2])
        self.assertGreater(r["seam_err"], 1.e-7)
        self.assertEqual(r["recheck_ok"], 0)

    def test_threshold_separation(self):
        # Left map edge, 103 mm from the rectangular robot.
        sc = scene([[.503, 3., 0.]] * 3, [1., 1.])
        _, q, t, _ = sc
        c = np.zeros((2, 6, 3))
        c[:, 0] = q[0]
        r = quality(blank(), sc, c, t)
        self.assertEqual([r[f"status{mm}"] for mm in LEVELS],
                         ["ok"]*3 + ["witness"]*3)
        self.assertEqual(r["recheck_ok"], 1)
        self.assertEqual(r["endpoint110"], 0)
        self.assertEqual(r["stops"], 1)
        self.assertEqual(threshold11.SAFE, .09)

    def test_undecided_at_extra_threshold(self):
        # At exactly 110 mm, the enclosure cannot release, and no witness
        # strictly below threshold is available. 90 mm remains provable.
        sc = scene([[.510, 3., 0.]] * 3, [1., 1.])
        _, q, t, _ = sc
        c = np.zeros((2, 6, 3))
        c[:, 0] = q[0]
        b = partition("rect")[0]
        self.assertEqual(GATES[110](blank(), b, c, t, depth=2)[0], "unresolved")
        r = quality(blank(), sc, c, t)
        self.assertEqual((r["p110"], r["status110"]), (0, "unresolved"))
        self.assertEqual(r["recheck_ok"], 1)
        # No reuse after a coefficient change.
        c[:, 0, 0] = .488
        q[:, 0] = .488
        bad = quality(blank(), sc, c, t)
        self.assertEqual((bad["recheck_ok"], bad["status90"]), (0, "witness"))


if __name__ == "__main__":
    unittest.main()
