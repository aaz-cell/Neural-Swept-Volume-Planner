"""Cross-scope join guards. No dataset, solver or random seed selection."""

from pathlib import Path
import tempfile
import unittest
from collections import defaultdict
import numpy as np
from linkbook11 import trial, write, register, interval


class Linkage(unittest.TestCase):
    def setUp(self):
        self.good = [
            dict(
                method="x",
                uid="same",
                name="robot",
                map="a",
                front="repair",
                success="1",
                archive="a.npz",
                coef_sha="abc",
                wrong=0,
            ),
            dict(
                method="x",
                uid="bad",
                name="robot",
                map="a",
                front="endpoint",
                success="0",
            ),
        ]
        self.refs = {"same": dict(state="constructed", name="robot", map="a")}

    def test_scope(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "test.csv"
            write(p, self.good)
            self.assertEqual(trial(p, self.refs, "x", 1)[1], 2)
            for rows in [
                [self.good[0]],
                self.good * 2,
                self.good[::-1] + [dict(self.good[1], method="y", success=1)],
                [self.good[0], dict(self.good[1], uid="same")],
                [self.good[0], dict(self.good[1], success=1)],
            ]:
                write(p, rows)
                with self.assertRaises(ValueError):
                    trial(p, self.refs, "x", 1)

    def test_altered(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "test.csv"
            for kwargs in [
                dict(wrong=1),
                dict(name="other"),
                dict(map="not_a"),
                dict(coef_sha=""),
                dict(archive=""),
            ]:
                write(p, [dict(self.good[0], **kwargs)])
                with self.assertRaises(ValueError):
                    trial(p, self.refs, "x")
            write(p, self.good)
            for label in [
                "fixed",
                "duration",
                "moving_cut",
                "cspace",
                "separated",
                "unknown",
            ]:
                with self.assertRaises(ValueError):
                    trial(p, {"same": dict(state=label)}, "x", 1)

    def test_registration(self):
        pool = defaultdict(dict)
        row = dict(uid="A")
        register(pool, row, "local", "fixed")
        register(pool, row, "route", "verified")
        self.assertEqual(set(pool), {"window", "route"})
        for part, tag in [
            ("local", "fixed"),
            ("other", "constructed"),
            ("window", "undetermined"),
        ]:
            with self.assertRaises(ValueError):
                register(pool, row, part, tag)

    def test_map_intervals(self):
        mixed = [dict(cluster="same", status=i % 2) for i in range(100)]
        result = interval(mixed, "status", 208)
        self.assertEqual([0.5, 0.5], list(result.values()))
        for i, x in enumerate(mixed):
            x["cluster"] = str(i % 2)
        self.assertEqual([0.0, 1.0], list(interval(mixed, "status", 208).values()))


if __name__ == "__main__":
    unittest.main()
