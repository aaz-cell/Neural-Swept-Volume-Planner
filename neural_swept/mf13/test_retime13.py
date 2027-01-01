"""Algebra and guarded integration checks for the supplemental retiming arm."""
import unittest
from functools import partial
from time import perf_counter
import numpy as np

from block import joints
from flow11 import limits
from protocol import Grid
from serial13 import attempt
from smooth13 import jerk_pair
import lift11
import quick11
import retime13 as rt


class Tests(unittest.TestCase):
    def test_box_and_kkt(self):
        rng = np.random.default_rng(130117)
        for n in (2, 5, 12, 60):
            for _ in range(50):
                cost = 10.**rng.uniform(-5, 4, size=n)
                lo = rng.uniform(.5, 3., n)
                hi = lo + rng.uniform(.05, 2., n)
                T = rng.uniform(lo.sum(), hi.sum())
                t = rt.allocate(cost, lo, hi, T)
                self.assertLess(abs(t.sum()-T), 1.e-9)
                self.assertTrue(np.all((t>=lo)&(t<=hi)))
                slope = 5*cost/t**6
                can_grow = slope[t<hi-1.e-9]
                can_shrink = slope[t>lo+1.e-9]
                # No transfer from a donor to a receiver improves jerk.
                self.assertLessEqual(max(can_grow), min(can_shrink)*(1.+1.e-8)+1.e-7)

    def test_reparameterization(self):
        p = np.array([[2.,2.,3.1], [2.05,2.,3.1], [2.85,2.,3.1], [2.85,2.,3.6],
                      [2.85,2.,4.2], [2.85,2.,4.2]])
        t0 = np.full(9, 1.5)
        c0, old = lift11.lift(p, t0, False)
        stats = dict(retime_ms=0.)
        c, t = rt.adapt(p, t0, .41, stats, float("inf"), False)
        self.assertEqual(stats["retime_changed"],1)
        self.assertAlmostEqual(t.sum(), t0.sum(), places=9)
        self.assertAlmostEqual(t[-1], old[-1], places=10)  # dwell
        self.assertLessEqual(np.max(abs(t/old-1.)), .15 + 1.e-10)
        self.assertTrue((limits(c,t)[0] == 1).all())
        np.testing.assert_allclose(c*t[:,None,None]**np.arange(6)[None,:,None],
                                   c0*old[:,None,None]**np.arange(6)[None,:,None],atol=1.e-10)
        self.assertTrue(np.all(np.array(jerk_pair(c,t)) <= np.array(jerk_pair(c0,old))+1.e-9))
        np.testing.assert_allclose(jerk_pair(c,t), [stats["retime_after_xy"],stats["retime_after_yaw"]])
        f,u = rt.adapt(p, t0, .41, stats, float("inf"))
        np.testing.assert_allclose(jerk_pair(f,u), jerk_pair(c,t), atol=1.e-9)
        end,start = joints(f,u)
        np.testing.assert_allclose(end[:-1],start[1:],atol=1.e-8)
        np.testing.assert_allclose(start[0,0],p[0],atol=1.e-8)
        np.testing.assert_allclose(end[-1,0],p[-1],atol=1.e-8)
        np.testing.assert_allclose([start[0,1:],end[-1,1:]],0.,atol=1.e-8)

    def test_reserve_or_no_slack(self):
        p = np.array([[3.,2.,0.],[4.,3.,-.1],[4.5,3.,-.4]])
        stats = dict(retime_ms=0.)
        t0 = np.array([5.,5.])
        c,t = rt.adapt(p,t0,.3,stats,perf_counter())
        c0,u = lift11.lift(p,t0)
        np.testing.assert_array_equal(c,c0)
        np.testing.assert_array_equal(t,u)
        self.assertEqual(stats["retime_reason"],"reserve")
        self.assertIsNone(rt.adapt(p,t0*.01,.3,stats,float("inf")))
        self.assertEqual(stats["retime_reason"],"duration")

    def test_real_reseed_and_disabled_equivalence(self):
        occupied = np.zeros((14,14),bool)
        occupied[6:8,6:8] = True
        g = Grid(occupied,1.).setup()
        sc = ("L",np.linspace([2.5,6.5,0.],[10.5,6.5,0.],3),np.full(2,12.),None)
        q, t = sc[1].copy(), sc[2].copy()
        r0,p0 = attempt(g,sc,"B4",perf_counter()+5.)
        self.assertTrue(r0["success"] and r0["repair_front"])
        r,p = attempt(g,sc,"B4",perf_counter()+5.,partial(rt.backend,enabled=False))
        np.testing.assert_array_equal(p.coefficients,p0.coefficients)
        np.testing.assert_array_equal(p.durations,p0.durations)
        r,p = attempt(g,sc,"B4",perf_counter()+5.,rt.backend)
        self.assertTrue(r["success"] and r["retime_changed"])
        self.assertEqual(r["veto_code"],"ok")
        self.assertEqual(r["integer_code"],1)
        self.assertAlmostEqual(p.durations.sum(),t.sum(),places=8)
        jp,ja = jerk_pair(p.coefficients,p.durations)
        self.assertAlmostEqual(jp,r["retime_after_xy"],places=7)
        self.assertAlmostEqual(ja,r["retime_after_yaw"],places=7)
        self.assertLess(jp,r["retime_before_xy"])
        np.testing.assert_array_equal(q,sc[1])
        np.testing.assert_array_equal(t,sc[2])

    def test_qx_control(self):
        from schedule13 import Policy
        occupied=np.zeros((14,14),bool)
        occupied[6:8,6:8]=True
        g=Grid(occupied,1.).setup()
        gate=Policy(mode="high",penalty=.0003,only_gate=True).second()
        for n in (3,7):
            sc=("L",np.linspace([2.5,6.5,0.],[10.5,6.5,0.],n),np.full(n-1,24./(n-1)),None)
            _,p0=attempt(g,sc,"B4",perf_counter()+5.,gate)
            r,p=attempt(g,sc,"B4",perf_counter()+5.,partial(rt.backend,enabled=False,quality=True))
            self.assertIsNotNone(p0)
            np.testing.assert_array_equal(p.coefficients,p0.coefficients)
            np.testing.assert_array_equal(p.durations,p0.durations)

    def test_dispatch_and_disabled_path(self):
        g = Grid(np.zeros((14,14),bool),1.).setup()
        sc = ("L",np.linspace([3.,4.,0.],[6.,4.,.2],5),np.full(4,3.),None)
        baseline = attempt(g,sc,"B4",perf_counter()+5.)[1]
        self.assertIsNotNone(baseline)
        for enabled in [False,True]:
            r,p = attempt(g,sc,"B4",perf_counter()+5.,partial(rt.backend,enabled=enabled))
            self.assertTrue(r["success"])
            self.assertEqual(r["retime_called"],0)
            np.testing.assert_array_equal(p.coefficients,baseline.coefficients)
            np.testing.assert_array_equal(p.durations,baseline.durations)
        self.assertIs(quick11.lift,lift11.lift)
        self.assertIs(quick11.stacked.__globals__["lift"],lift11.lift)
        r,p = rt.backend(g,sc,"L","B4",1.e-10)
        self.assertEqual(r["reason"],"timeout")
        self.assertIsNone(p)


if __name__=="__main__":
    unittest.main()
