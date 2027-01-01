"""Offline input checks. No repair backend or tuning loop runs in these tests."""
from collections import Counter
import json
import unittest
import numpy as np
from generate13 import KINDS, scene, check_ref
from inputs13 import (BASE, EXPECTED, batches, load, manifest, _digest)
from maps2 import canonical
from protocol import coeff, read, sha
from wc3hold13 import relation


class Inputs(unittest.TestCase):
    def test_historical_evidence(self):
        records = [m for b in batches("original") for m in b["tasks"]]
        self.assertEqual(sum(m["initial_status"] == "verified" for m in records), 6)
        self.assertEqual(sum(m["evidence"] == "feasible" for m in records), 2645)
        self.assertEqual(sum(m["evidence"] != "feasible" for m in records), 405)

    def test_no_silent_input_change(self):
        first = batches("original")[0]
        for bad in (dict(first, sha="0"*64),
                    dict(first, tasks=[dict(first["tasks"][0], curve_sha="0"*64)])):
            with self.assertRaises(ValueError):
                load("original", bad)

    def test_dedup(self):
        a = np.random.default_rng(133209).random((31, 43)) < .27
        self.assertEqual(relation(a, np.rot90(a)), "D4")
        self.assertEqual(relation(a, a[2:13, 4:15][::-1]), "crop")
        self.assertEqual(relation(a[-9:, -12:].T, a), "crop")
        self.assertEqual(relation(a, ~a), "distinct")

    def test_synthetic(self):
        maps, pitches, seeds = set(), set(), set()
        for split in ("dev", "confirm"):
            records = batches(split)
            self.assertEqual(len(records), EXPECTED[split])
            for rec in records:
                path = manifest(split).parent
                m = rec["tasks"][0]
                self.assertEqual(sha(path / f"ref{rec['key']}.npz"), rec["ref_sha"])
                with np.load(path / f"map{rec['key']}.npz") as z:
                    maps.add(canonical(z["a"]))
                    pitches.add(float(z["r"]))
                seeds.add(m["seed"])
            for k, kind in enumerate(KINDS):
                rec = records[100*k]
                g, sc, witness, seed, size = scene(split, kind, 0)
                m = rec["tasks"][0]
                self.assertEqual((m["seed"], m["perturb"]), (seed, size))
                self.assertEqual(_digest(coeff(sc[1],sc[2]), sc[2]), m["curve_sha"])
                self.assertEqual(check_ref(g, sc, witness), m["reference_reason"])
        self.assertEqual((len(maps), len(pitches), len(seeds)), (1000, 1000, 1000))

    def test_unused_maps(self):
        root = manifest("unseen").parent
        lock = json.loads((root/"lock.json").read_text())
        for source, checksum in lock["archives"].items():
            self.assertEqual(sha(BASE/source), checksum)
        for field, file in (("tasks", "raw_tasks.csv"), ("dedup", "dedup.csv")):
            self.assertEqual(lock[field], sha(root/file))
        rows = read(root/"raw_tasks.csv")
        self.assertEqual(len(rows), 900)
        self.assertEqual(Counter(r["front"] for r in rows), lock["counts"])
        old = {m["map"] for b in batches("wc3") for m in b["tasks"]}
        new = {m["map"] for m in rows}
        self.assertEqual((len(old), len(new), len(old & new)), (6, 30, 0))
        compared = read(root/"dedup.csv")
        self.assertEqual(len(compared), 299*30 + 30*29//2)
        self.assertFalse(any(r["state"] not in ("distinct","uniform") for r in compared))
        self.assertEqual(len(batches("unseen")), 30)


if __name__ == "__main__":
    unittest.main()
