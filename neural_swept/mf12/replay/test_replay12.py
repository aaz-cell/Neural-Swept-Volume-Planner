"""Contract tests on a real frozen BARN task. No surrogate trajectory generators."""

import time
import unittest
from unittest.mock import patch

import numpy as np
from replay12 import baseline, cases, coeff, validate


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        i, cls.g, tasks = next(cases())
        cls.m, cls.sc = tasks[0]
        if i != 0 or cls.m["uid"] != "barn.0.0":
            raise RuntimeError("unexpected first frozen task")
        r, p = baseline(cls.g, cls.sc, cap_ms=1000.0)
        if p is None:
            raise RuntimeError(r)
        cls.c, cls.t = p.coefficients, p.durations

    def run_gate(self, c=None, t=None):
        return validate(self.g, self.sc, self.c if c is None else c,
                        self.t if t is None else t, time.perf_counter(), 1000.)

    def test_valid_rechecks(self):
        r, p = self.run_gate()
        self.assertIsNotNone(p)
        self.assertEqual(r["success"], 1)
        self.assertGreaterEqual(r["lower"], 0.09)
        self.assertEqual(r["integer_code"], 1)
        self.assertEqual((r["veto_code"], r["replay_code"], r["extra_why"]), ("ok",) * 3)
        self.assertFalse(p.coefficients.flags.writeable)
        self.assertTrue(np.array_equal(p.coefficients, self.c))

    def test_existing_unsafe_curve(self):
        _, q, t, _ = self.sc
        r, p = self.run_gate(coeff(q, t), t)
        self.assertIsNone(p)
        self.assertEqual(r["reason"], "grid_witness")

    def test_changes(self):
        for malformed in [self.c[:-1], self.c * np.nan]:
            r, p = self.run_gate(malformed)
            self.assertEqual(r["reason"], "invalid")
            self.assertIsNone(p)
        moved = self.c.copy()
        moved[0, 0, 0] += 0.0001
        r, p = self.run_gate(moved)
        self.assertEqual(r["reason"], "endpoints")
        self.assertIsNone(p)
        r, p = self.run_gate(t=self.t * 1.002)
        self.assertEqual(r["reason"], "duration")
        self.assertIsNone(p)

    def test_unresolved(self):
        with patch("jointcover11.combined", return_value=("unresolved", {})):
            r, p = self.run_gate()
            self.assertIsNone(p)
            self.assertEqual(r["reason"], "veto_unresolved")

    def test_audit_refusal(self):
        with patch("integer11.threshold", return_value=("witness", .04, .07, 42, None)):
            r, p = self.run_gate()
            self.assertIsNone(p)
            self.assertEqual(r["success"], 0)
            self.assertEqual(r["wrong"], 1)

    def test_late(self):
        r, p = validate(self.g, self.sc, self.c, self.t, time.perf_counter() - .5)
        self.assertIsNone(p)
        self.assertEqual(r["reason"], "timeout")


if __name__ == "__main__":
    unittest.main(verbosity=2)
