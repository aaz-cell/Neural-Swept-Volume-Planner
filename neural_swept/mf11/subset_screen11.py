"""Optimistic inscribed-disk connectivity, crop before full-map fallback.
A positive graph can ONLY skip a refusal. A local cut MUST NOT stop search.
"""

import sys, json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from collections import Counter
import numpy as np
from flat11 import Wider, shadow, now, ms, window
from solid11 import Solid
from protocol import Grid, OUT, SAFE, write, read, partition
from joint_trial11 import compare
from oneclock11 import execute, control, startup
from ordering11 import LIMIT, attempt, costs, stress
from maps10 import rot

S = json.loads(Path(__file__).with_suffix(".json").read_text())


def preview(s, ends):
    # Work in the original grid axes. Marking everything outside the
    # subrectangle occupied can remove paths but cannot add any usable ones.
    R = rot(s.origin[2])
    ab = ((ends[:, :2] - s.origin[:2]) @ R) / s.r
    if not np.isfinite(ab).all() or np.abs(ab).max() > 1.0e9:
        return -1, 0
    lo = np.floor(np.min(ab, axis=0)).astype(int)
    hi = np.floor(np.max(ab, axis=0)).astype(int) + 1
    pad = int(np.ceil((2 * s.radius + SAFE) / s.r)) + 2
    left, bottom = np.maximum(0, lo - pad)
    right, top = np.minimum(s.mask.shape[::-1], hi + pad)
    n = (top - bottom) * (right - left)
    if min(top - bottom, right - left) <= 0 or n >= s.mask.size:
        return -1, 0
    mask = np.ascontiguousarray(s.mask[bottom:top, left:right])
    origin = s.origin.copy()
    origin[:2] += R @ np.array([left * s.r, bottom * s.r])
    part = SimpleNamespace(a=mask, origin=origin, r=s.r, discs=False)
    snippet = Solid(s.body, part, gate=1)
    return shadow(snippet, ends)[0], int(mask.size)


def screened(s, ends):
    start = now()
    d = s.query(ends, 0.1)
    extra = dict(end_ms=ms(start), end_pairs=s.counts()["pairs"])
    if d[:, 0].min() < LIMIT:
        return 0, dict(portal_code=-1, at_end=1, **extra)
    tic = now()
    flag, n = preview(s, ends)
    extra.update(preview_ms=ms(tic), preview_size=n, preview_status=flag)
    if flag == 1:
        return 1, dict(portal_code=1, **extra)
    # A wall created by cropping may be absent on the original grid.
    tic = now()
    code, report = shadow(s, ends)
    return code, dict(report, complete_ms=ms(tic), **extra)


class Crop(Wider):
    portal_screen = staticmethod(screened)


def backend(g, sc, name, mode, cap):
    if mode != "crop" or g.r >= 0.1 or g.discs:
        raise ValueError("only for closed fine cells")
    r, p = window(g, sc, name, "axial", cap, review=Crop)
    r["queries"] = r.get("queries", 0) + r.get("end_pairs", 0)
    if r.get("at_end") and r["reason"] == "disconnected":
        r.update(reason="endpoint", initial="endpoint")
    return r, p


def run_one(g, sc, name, arm, cap):
    if arm == "crop_joint":
        return execute(g, sc, name, "crop", cap, verification="joint", backend=backend)
    return attempt(g, sc, name, arm, cap)


def tests():
    startup([])
    rng = np.random.default_rng(S["seed"])
    counts = Counter()
    for i in range(360):
        a = np.zeros((190, 260), bool)
        a[:, 128:130] = True
        if i % 3 == 0:
            a[149:185, 128:130] = False
        if i % 3 == 1:
            a[67:127, 128:130] = False
        a[rng.integers(140, 164, 14), rng.integers(10, 60, 14)] = True
        g = Grid(a, 0.05, rng.uniform(-3.0, 3.0, 3))
        ends = np.column_stack(
            [g.world(np.array([[86, 84], [92, 168]])), g.origin[2] + rng.normal(size=2)]
        )
        name = ["rect", "L", "U", "long", "recess11"][i % 5]
        scene = Solid(partition(name)[0], g, gate=1)
        r, meta = screened(scene, ends)
        full = shadow(scene, ends)[0]
        counts[int(meta["preview_status"]), int(full)] += 1
        assert r == full and r == (0 if i % 3 == 2 else 1)
    assert counts[0, 1] >= 100 and counts[0, 0] >= 100 and counts[1, 1] >= 100
    checks = []
    for i, g, items in stress():
        if i >= 6:
            break
        for m, sc in items:
            a, p = run_one(g, sc, m["name"], "crop_joint", 1500.0)
            b, q = run_one(g, sc, m["name"], "detour_joint", 1500.0)
            assert (
                bool(a["success"])
                == (p is not None)
                == (q is not None)
                == bool(b["success"])
            )
            if p is not None:
                assert np.array_equal(
                    p.coefficients, q.coefficients
                ) and np.array_equal(p.durations, q.durations)
                control(g, sc, m["name"], "crop_joint", a, p)
                assert a["success"] and a["veto_code"] == "ok" and not a["wrong"]
                with patch("jointcover11.combined", return_value=("unresolved", {})):
                    row, u = run_one(g, sc, m["name"], "crop_joint", 500.0)
                    assert (
                        not row["success"]
                        and row["reason"] == "veto_unresolved"
                        and u is None
                    )
            row, u = run_one(g, sc, m["name"], "crop_joint", 1.0e-10)
            assert row["reason"] == "timeout" and u is None
            checks.append(
                dict(uid=m["uid"], status=a["reason"], original=b["reason"], **a)
            )
    write(OUT / "subset_screen_tests.csv", checks)
    print("preview vs full", counts, "end-to-end", len(checks), flush=True)


def trial(split):
    tag = "order2_" + split
    compare(tag, split, S, S["populations"][split], run=run_one)
    costs(tag, S["methods"])
    part = [r for r in read(OUT / (tag + ".csv")) if r["method"] == "crop_joint"]
    output = []
    for key in ("all", "endpoint", "0", "1", "-1"):
        rows = [
            r
            for r in part
            if key == "all"
            or ("endpoint" if r.get("at_end") else r.get("preview_status")) == key
        ]
        if not rows:
            continue
        z = dict(
            phase=key,
            n=len(rows),
            ok=sum(int(r["success"]) for r in rows),
            full_search=sum(bool(r.get("complete_ms")) for r in rows),
            whole_connected=sum(
                r.get("portal_code") == "1" and bool(r.get("complete_ms")) for r in rows
            ),
        )
        for k in "ms portal_ms preview_ms end_ms complete_ms queries".split():
            z[k] = np.mean([float(r.get(k) or 0) for r in rows])
        output.append(z)
    write(OUT / "tables" / tag / "preview.csv", output)


if __name__ == "__main__":
    for split in sys.argv[1:]:
        if split == "test":
            tests()
        else:
            trial(split)
