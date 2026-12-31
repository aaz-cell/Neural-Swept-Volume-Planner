"""Independent scrutiny of the combined enclosure on collisions and clearances."""

from collections import Counter
from pathlib import Path
import sys, json
from unittest.mock import patch
import hashlib
import numpy as np

from protocol import OUT, pin, read, write, Grid, partition, basis, group
from jointcover11 import combined, previous
from predicate11 import reference
from entry11 import World, footprint
from clock11 import dataset

P = json.loads(Path(__file__).with_name("jointcover11.json").read_text())


def check(g, b, c, t):
    result, cost = combined(g, b, c, t)
    independent = previous(g, b, c, t)[0]
    if result == "ok":
        assert independent == "ok" and reference(g, b, c, t) == "ok", (
            result,
            independent,
        )
    # Resource exhaustion must be a genuine fallback, even on an empty map.
    fallback, w = combined(g, b, c, t, budget=0)
    assert fallback == independent and w["joint_fallback"] == 1
    return dict(result=result, reference=independent, **cost)


def tests():
    pin()
    rng = np.random.default_rng(P["seed"])
    rows = []
    # High angular rates, joins and overlapping footprints. These tests
    # exercise only the veto, not endpoint or speed admissibility.
    for i in range(1600):
        n = 1 + i % 5
        a = rng.random((23, 27)) < rng.uniform(0.005, 0.15)
        r = (0.2, 0.42, 1.0, 1.5)[(i // 2) % 4]
        g = Grid(a, r, rng.uniform(-5, 5, 3), i % 2 == 1).setup()
        b = partition(
            ["jackal", "circle", "rect", "long", "L", "U", "asym", "hook"][i % 8]
        )[0]
        b = b * rng.uniform(0.3, 1.6)
        t = rng.uniform(0.12, 2.9, n)
        c = (
            rng.normal(size=(n, 6, 3))
            * rng.uniform(0.01, 0.21)
            / t[:, None, None] ** np.arange(6)[None, :, None]
        )
        c[:, 0, :2] = g.world(rng.uniform([0, 0], [26, 22], (n, 2)))
        c[:, 0, 2] += rng.normal(0, 7, n)
        if i % 5 == 0:
            c[:, 1, 2] += rng.normal(0, 11) / t
        rows.append(dict(test="motion", i=i, **check(g, b, c, t)))
    b = partition("long")[0]
    a = np.zeros((16, 16), bool)
    a[8, 8] = True
    for discs in (True, False):
        g = Grid(a, 0.2, discs=discs).setup()
        t = np.ones(1)
        c = np.zeros((1, 6, 3))
        c[0, 0] = [1.1, 1.7, -np.pi / 2]
        c[0, 1] = [0.0, 0.0, np.pi]
        assert g.distances(b, basis(np.array([0.0, 1.0])) @ c[0]).min() > 0.09
        z = check(g, b, c, t)
        assert z["result"] != "ok"
        rows.append(dict(test="spin", i=int(discs), **z))
        s = b[:, 0].max()
        for test, x, sign in [("cell", 1.6 - s - 0.09, -1), ("boundary", s + 0.09, 1)]:
            for d in (-1.0e-6, 0.0, 1.0e-8, 1.0e-6):
                c = np.zeros((1, 6, 3))
                c[0, 0] = [x + sign * d, 1.7, 0.0]
                z = check(g, b, c, t)
                if d <= 0.0:
                    assert z["result"] != "ok"
                if d > 1.0e-7:
                    assert z["result"] == "ok"
                rows.append(dict(test=test, i=int(discs), d=d, **z))
    c[0, 0, 0] = np.nan
    assert combined(g, b, c, t)[0] == "invalid"
    world = World(a, 1.0)
    body = footprint([[-0.28, -0.22], [0.28, -0.22], [0.28, 0.22], [-0.28, 0.22]])
    q = np.linspace([4.5, 7.24, 0.0], [12.5, 7.24, 0.0], 9)
    t = np.full(8, 2.6)
    good = world.repair(body, q, t, cap_ms=500.0, review="joint")
    assert good.plan is not None and good.stats["veto_code"] == "ok"
    with patch("jointcover11.combined", return_value=("unresolved", {})):
        bad = world.repair(body, q, t, cap_ms=500.0, review="joint")
        assert bad.plan is None and bad.stats["reason"] == "veto_unresolved"
    with patch("oneclock11.ms", return_value=502.0):
        late = world.repair(body, q, t, cap_ms=500.0, review="joint")
        assert late.plan is None and late.stats["reason"] == "timeout"
    write(OUT / "jointcover_tests.csv", rows)
    print(Counter((r["result"], r["reference"]) for r in rows), flush=True)


def replay(split, tag, focus):
    """Independent baseline veto of every accepted joint-cover trajectory."""
    selected = group(
        [
            r
            for r in read(OUT / (tag + ".csv"))
            if int(r["success"]) and r["method"] in focus
        ],
        "archive",
    )
    rows = []
    for i, g, items in dataset(split):
        lab = f"accepted_{i}.npz"
        if (lab,) not in selected:
            continue
        with np.load(OUT / tag / lab, allow_pickle=False) as bundle:
            for r in selected.pop((lab,)):
                k = r["record"]
                c, t = bundle[k + "_c"], bundle[k + "_t"]
                assert (
                    r["coef_sha"]
                    == hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
                )
                b = partition(r["name"])[0]
                verdict, cost = previous(g, b, c, t)
                rows.append(
                    dict(
                        uid=r["uid"],
                        method=r["method"],
                        archive=lab,
                        verified=verdict,
                        coef_sha=r["coef_sha"],
                        nodes=r.get("veto_nodes"),
                        **cost,
                    )
                )
    if selected:
        raise ValueError("skipped archives")
    write(OUT / "tables" / tag / "separate_veto.csv", rows)
    print("replay", tag, len(rows), Counter(r["verified"] for r in rows), flush=True)
    assert rows and all(r["verified"] == "ok" for r in rows)


if __name__ == "__main__":
    for op in sys.argv[1:]:
        if op == "test":
            tests()
        elif op == "dev":
            replay("dev", "jointcover_dev", {"base_joint", "gate_joint"})
        else:
            raise ValueError(op)
