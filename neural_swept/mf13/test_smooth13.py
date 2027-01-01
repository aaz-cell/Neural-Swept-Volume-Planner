"""Deterministic unit tests, no benchmark tasks or ground-truth labels."""
import unittest
import numpy as np
import smooth13 as smooth
import reference11 as ref
import repair11
from solid11 import SEG, TIME, NX, YAW, DIST, NY, control, Solid, arr
from protocol import Grid, partition, coeff
from knot11 import insert


def integrate(c, t):
    # Independent 8-node quadrature in physical time, including nonuniform t.
    u, w = np.polynomial.legendre.leggauss(8)
    result = np.zeros(3)
    for row, duration in zip(c, t):
        poly = np.polynomial.polynomial.polyder(row, m=3, axis=0)
        values = np.polynomial.polynomial.polyval((u+1)*duration/2, poly)
        result += ((values**2) @ w) * duration/2
    return result[:2].sum(), result[2]


class TestSmoothing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = arr([2.54, 1.88, 2.79, 1.7, 1.92])
        q = np.array([[3., 4., 3.0], [3.5, 4.07, 3.08], [4., 3.95, -3.12],
                      [4.5, 4.16, -3.07], [5.2, 4., -2.90], [5.68, 4.2, -3.03]])
        q[:, 2] = np.unwrap(q[:, 2])
        cls.q = q
        cls.c = arr(coeff(q, cls.t))
        cls.J = arr(control(cls.t))
        cls.s = Solid(partition("L")[0], Grid(np.zeros((12, 15), bool), 1.).setup(), gate=1)
        cls.R = cls.s.radius

    def test_exact_integral_continuous_yaw_and_split(self):
        self.assertGreater(self.q[:, 2].max(), np.pi)
        real = integrate(self.c, self.t)
        np.testing.assert_allclose(smooth.jerk_pair(self.c, self.t), real, rtol=1e-10)
        shifted = self.c.copy()
        shifted[:, 0, 2] -= 2 * np.pi
        np.testing.assert_allclose(smooth.jerk_pair(shifted, self.t), real, rtol=1e-10)
        _, time, split = insert(self.q, self.t, self.c, [1, 3], .32)
        np.testing.assert_allclose(smooth.jerk_pair(split, time), real, rtol=1e-10)
        rng = np.random.default_rng(130013)
        for _ in range(16):
            c = rng.normal(size=(6, 6, 3))
            t = rng.uniform(.2, 3., len(c))
            np.testing.assert_allclose(smooth.jerk_pair(c, t), integrate(c, t), rtol=1e-11)

    def test_exact_native_difference_and_gradient(self):
        z = arr(np.random.default_rng(130107).uniform(-.018, .018, (len(self.t)-1, 3)))
        raw = (self.s, self.c, self.t, self.J, "wide", 1, 1000.)
        w = .001

        def evaluate(x):
            return smooth._invoke(.138, w)(*raw, z=x)

        v0, g0 = ref.invoke(*raw, z=z)
        v, g = evaluate(z)
        updated = self.c + self.J @ (z/[1., 1., self.R])
        jp, ja = integrate(updated, self.t)
        self.assertAlmostEqual(v - v0, .5*w*(jp + self.R**2 * ja), places=12)
        grad = smooth._operator(self.t, self.J)[0] @ updated[:,3:,:].reshape(-1, 3)
        np.testing.assert_allclose(g-g0, w*grad*[1., 1., self.R], rtol=1e-10, atol=1e-12)

        fd = np.empty_like(g)
        for j in range(z.size):
            e = np.zeros_like(z)
            e.flat[j] = 1.e-6
            fd.flat[j] = (evaluate(z+e)[0]-evaluate(z-e)[0]) / 2.e-6
        np.testing.assert_allclose(g, fd, atol=1.e-10, rtol=1.e-8)
        print("native max |g - FD|", np.abs(g-fd).max())
        self.assertIs(smooth._invoke(.138, 0.), ref.invoke)
        self.assertIs(smooth._invoke(.106, 0.).__globals__["fn"], ref.fn)
        self.assertEqual(ref.SPEC["arms"]["wide"][2:4], [.138, 0])

    def test_budget_exhausted_no_obsolete_plan(self):
        trial = smooth.b3(target=.106, jerk=.001, deadline=0.)
        result, c = trial(self.s_grid(), ("L", self.q, self.t, None), repair11.cfg("fast_base", cap=1.e4))
        self.assertIsNone(c)
        self.assertEqual(result["reason"], "timeout")
        self.assertEqual(result["inner"], 0)

    def s_grid(self):
        return Grid(np.zeros((12, 15), bool), 1.).setup()

    def test_majorization(self):
        op = smooth._operator(self.t, self.J)
        reg, w = .002, .001
        rho, prior = smooth._majorant(op, self.c, self.R, reg, w)
        jp0, ja0 = integrate(self.c, self.t)
        for z in np.random.default_rng(130129).normal(size=(32, len(prior)))*.04:
            c = self.c + self.J @ (z.reshape(-1, 3)/[1., 1., self.R])
            jp, ja = integrate(c, self.t)
            change = .5*w*(jp-jp0 + self.R**2*(ja-ja0)) + .5*reg*(z@z)
            major = rho*(.5*(z@z) - prior@z)
            self.assertLessEqual(change, major + 1.e-12)

    def test_box_update_modes_and_grid_refresh(self):
        h = np.zeros((3,13))
        h[:,SEG] = [1, 1, 2]
        h[:,TIME] = [.6, .7, 1.]
        h[:,NX] = [1., -1., 0.]
        h[:,NY] = [0., 0., 1.]
        h[:,YAW] = [.2, .1, .08]
        h[:,DIST] = [.04, .145, .072]
        np.testing.assert_allclose(smooth.adaptive(self.t, h), [.094,.094,.138])
        conf = repair11.cfg("fast_bridge")
        _, new_t, new_c = insert(self.q, self.t, self.c, [0, 3])
        for mode in ("default", "high", "allow", "adaptive"):
            for jerk in (0., .001):
                step = smooth.b4(mode, jerk)
                for t, c in [(self.t, self.c), (new_t, new_c)]:
                    J = arr(control(t))
                    u, info = step(c, t, J, self.s, h, conf, j=3)
                    self.assertEqual(info["rows"], 3)
                    self.assertTrue(np.isfinite(u).all())
                    diff = repair11.joints(u-c, t)
                    self.assertLess(abs(diff[1,0]).max(), 1.e-8)
                    self.assertLess(abs(diff[0,-1]).max(), 1.e-8)
                    self.assertLess(abs(diff[1,1:] - diff[0,:-1]).max(), 1.e-8)
                    fresh, _ = smooth.b4(mode, jerk)(c, t, J, self.s, h, conf, j=3)
                    np.testing.assert_array_equal(u, fresh)
                    if mode == "allow":
                        self.assertTrue(.094-1.e-12 <= info["buffer"] <= .138+1.e-12)


if __name__ == "__main__":
    unittest.main()
