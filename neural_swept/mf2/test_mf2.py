import unittest
from scenarios import *
from engine import *
from solver import verify, feedback, solve, objective
from regions2 import fixed


class TestMF2(unittest.TestCase):
    def test_coverage_routing(self):
        for name in SHAPES:
            p, b, parts, w = partition(name)
            for k, loops in enumerate(parts):
                self.assertLessEqual(
                    np.linalg.norm(np.vstack(loops) - b[k, :2], axis=1).max(), b[k, 2]
                )
            for mode in ["top1", "top2", "top4", "all"]:
                q = np.zeros((3, 3))
                o = [[0.031, 0.072]]
                v = evaluate(name, q, [1, 1], o, mode, "hard_min", "audit")
                np.testing.assert_array_equal(
                    np.flatnonzero(v.r[0, 0, :8, F.selected]),
                    np.sort(fixed(np.zeros((5, 3)), np.array(o[0]), b, mode)),
                )

    def test_zero_and_endpoints(self):
        name, q, t, o = make("open", 2)
        v = evaluate(name, q, t, o, "adaptive", "hard_min", "network")
        self.assertEqual(v.m["rows"], 0)
        q = np.array([[-2.0, 0, 0], [0.0, 0, 0], [2.0, 0, 0]])
        v = evaluate("rect", q, [1, 1], [[2.45, 0]], "all", "hard_min", "verify")
        self.assertAlmostEqual(v.r[-1, 0, 8, F.d], 0.05)
        self.assertAlmostEqual(v.r[-1, 0, 8, F.t], 1.0, places=5)

    def test_internal(self):
        scene = make("interior", 2)
        name, q, t, o = scene
        v = evaluate(*scene, "adaptive", "multi_active", "audit", steps=256, sub=1)
        self.assertLess(v.r[1, 0, 8, F.d], 0)
        self.assertGreater(min(abs(q[1:3, 0] - o[0, 0])), 0.5)
        self.assertTrue(v.r[1, 0, :8, F.selected].any())
        self.assertFalse(verify(scene, q, CFG)[0])

    def test_spin(self):
        q = np.zeros((3, 3))
        q[:, 2] = np.unwrap([2.3, -np.pi, -2.3])
        v = evaluate(
            "rect", q, [1, 1], [[0.55, 0]], "adaptive", "hard_min", "audit", steps=192
        )
        self.assertAlmostEqual(v.r[:, :, 8, F.d].min(), 0.55 - 0.5, places=6)

    def test_recall_and_invariance(self):
        for i, k in enumerate(CASES):
            s = make(k, i)
            v = evaluate(*s, "adaptive", "multi_active", "audit", steps=96)
            a = v.r[:, :, :8]
            self.assertTrue((a[:, :, :, F.lower] <= a[:, :, :, F.d] + 1e-9).all())
            self.assertFalse(
                ((a[..., F.d] <= CFG["safe"]) & (a[..., F.selected] == 0)).any()
            )
            z = evaluate(*s, "all", "multi_active", "local", steps=96)
            self.assertAlmostEqual(v.cost, z.cost, places=10)
            np.testing.assert_allclose(v.g, z.g, atol=1e-9)

    def test_fd(self):
        q = np.array([[-0.3, 0, 0], [0, 0.03, 0.2], [0.4, 0, 0.3]])
        rng = np.eye(5) * 1e-5
        for o in [[[0.08, 0.57], [0.2, -0.49]], [[0.1, 0.51], [0.15, -0.44]]]:
            for mode, agg in [
                ("top1", "hard_min"),
                ("all", "hard_min"),
                ("all", "soft_min"),
                ("all", "multi_active"),
            ]:
                for penalty in [False, True]:

                    def calc(x):
                        z = q.copy()
                        z[1] += x[:3] + 0.001
                        return objective(
                            ("L", q, [1, 1] + x[3:], o),
                            z,
                            [mode, agg, "local"],
                            CFG
                            | dict(
                                steps=96,
                                jerk=0.00015 if penalty else 0,
                                dynamic=0.1 if penalty else 0,
                                reference=0.55 if penalty else 0,
                            ),
                        )

                    v = calc(np.zeros(5))
                    g = np.r_[v.g[0], v.gt]
                    fd = np.array([(calc(h).cost - calc(-h).cost) / 2e-5 for h in rng])
                    self.assertLess(
                        np.linalg.norm(g - fd) / max(0.05, np.linalg.norm(fd)),
                        0.002,
                        (mode, agg, g, fd),
                    )

    def test_pose_and_switch(self):
        q = np.zeros((3, 3))

        def distance(z, o):
            return evaluate("rect", q + z, [1, 1], [o], "all", "hard_min", "verify").r[
                0, 0, 8, F.d
            ]

        fd = [
            (distance(h, [0.5, 0.1]) - distance(-h, [0.5, 0.1])) / 2e-6
            for h in np.eye(3) * 1e-6
        ]
        np.testing.assert_allclose(fd, [-1, 0, 0.1], atol=1e-7)
        # At the center two opposing nearest edges coexist.
        a = distance(0, [0, 0])
        for h in [-1e-5, 1e-5]:
            self.assertAlmostEqual((distance([0, h, 0], [0, 0]) - a) / abs(h), 1)

    def test_feedback(self):
        scene = make("interior", 2)
        q = scene[1]
        scene = (*scene[:3], np.vstack([scene[3], q[0, :2]]))
        ok, m, v = verify(scene, q, CFG)
        self.assertFalse(ok)
        events = feedback(scene, q, CFG["groups"]["E1"], CFG, v)
        self.assertTrue(events and events[0]["regions"])
        r, t = solve(scene, "E8", "long", CFG | dict(iterations=1))
        self.assertTrue(r["repairs"] == 1 and t["failures"])
        self.assertFalse(r["success"] and r["collision"])

    def test_multi_minima(self):
        # The same point is approached three times, with equal minima in different pieces.
        q = np.zeros((4, 3))
        q[:, 0] = [-0.8, 0.8, -0.8, 0.8]
        v = evaluate(
            "rect",
            q,
            [1, 1, 1],
            [[0, 0.35]],
            "adaptive",
            "multi_active",
            "audit",
            steps=128,
            sub=1,
        )
        np.testing.assert_allclose(v.r[:, 0, 8, F.d], 0.05, atol=1e-7)
        self.assertTrue(v.r[:, 0, 8, F.ambiguous].all())

    def test_reselect(self):
        # A displaced trial leaves the initial cached empty region set.
        q = np.zeros((3, 3))
        o = [[0.0, 1.0]]
        a = evaluate("rect", q, [1, 1], o, "adaptive", "multi_active")
        q[1, 1] = 0.9
        b = evaluate("rect", q, [1, 1], o, "adaptive", "multi_active")
        self.assertEqual(a.m["active"], 0)
        self.assertGreater(b.m["active"], 0)

    def test_dedup(self):
        v = evaluate(
            "rect",
            [[-1.0, 0, 0], [0.0, 0, 0], [-1.0, 0, 0]],
            [1, 1],
            [[0.46, 0]],
            "all",
            "multi_active",
            sub=1,
        )
        self.assertGreater(v.m["duplicates"], 0)

    def test_network_fallback(self):
        v = evaluate(
            "L", np.zeros((3, 3)), [1, 1], [[2.0, 0]], "all", "hard_min", "network"
        )
        self.assertTrue(v.m["fallback_count"] == 4 and v.m["rows"] == 32)

    def test_mf1(self):
        import yaml

        cfg = yaml.safe_load(
            (ROOT / "isweep_planner/config/minco_swept.yaml").read_text()
        )
        self.assertEqual(
            (cfg["margin"], cfg["safe"], cfg["guard"], cfg["inner"]),
            (0.004, 0.09, 1, 6),
        )
        self.assertNotIn("region_selection", cfg)
        s = make("single", 2)
        v = evaluate(*s, "top2", "hard_min", "network")
        self.assertEqual(v.m["rows"], 2 * int(v.r[:, :, :8, F.best].sum()))
        self.assertRaises(ValueError, evaluate, *s, "top2", "multi_active", "network")


if __name__ == "__main__":
    unittest.main(verbosity=2)
