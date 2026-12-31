"""Exact deduplication by y phase; no change of x stride, yaw graph or footprint."""

from pathlib import Path
from functools import partial
from collections import Counter
import json, sys, ctypes as ct
import numpy as np
from protocol import Grid, pin, OUT, partition, write, read, group
from confirm11 import shapes
from cornerlinks11 import strategy as original, corner
from bands_route11 import queries, run, measure
from pages11 import invoke
from front11 import compact, profile

S = json.loads(Path(__file__).with_suffix(".json").read_text())
lib = ct.CDLL(str(OUT / "phase11.so"))
fast = lib.phase11
fast.restype = ct.c_int
fast.argtypes = corner.argtypes


def staged(binding, events):
    native = queries(events, [1], test=6, binding=binding)
    adaptive = queries(events, [1, 3], test=6, binding=binding)

    def branch(s, a, b, c, d, k, *args):
        return (native if k == 1 else adaptive)(s, a, b, c, d, k, *args)

    return branch


def strategy(method, events):
    if method == "merged":
        return staged(fast, events)
    return original(method, events)


def equivalence(candidate, tag, seed):
    from dyadic11 import verify

    pin()
    shapes()
    rng = np.random.default_rng(seed)
    results = []
    for j in range(240):
        body = partition(
            [
                "rect",
                "L",
                "jackal",
                "recess11",
                "chisel11",
                "long",
                "circle",
                "hook",
                "U",
                "T",
            ][j % 10]
        )[0]
        pitch = float(rng.choice([0.105, 0.135, 0.185, 0.23]))
        wh = int(np.ceil((np.linalg.norm(body, axis=1).max() + 0.11) / pitch))
        h, w = 3 * wh + 12, 6 * wh + 16
        occupancy = rng.random((h, w)) < rng.uniform(0.001, 0.043)
        ep = [(wh, wh), (h - 1 - wh, w - 1 - wh)]
        for y, x in ep:
            occupancy[y - wh : y + wh + 1, x - wh : x + wh + 1] = False
        f = [1, 3, 5, 7][j % 4]
        k = (1, 4, 8, 12, 16, 24)[(j // 4 + j) % 6]
        g = Grid(occupancy, pitch, (*rng.uniform(-5, 5, 2), rng.uniform(-8, 8)))
        prev = {}
        new = {}
        a, q, u = invoke(g, body, ep, k, queries(prev, [f], test=6, binding=corner))
        b, p, v = invoke(g, body, ep, k, queries(new, [f], test=6, binding=candidate))
        if b < 0 or b != a or not np.array_equal(q, p) or not np.array_equal(u, v):
            raise ValueError((j, a, b, u, v))
        assert (
            prev["band_turns"] == new["band_turns"]
            and new["band_runs"] == prev["band_runs"]
        )
        if b:
            p[:, 2] = np.unwrap(p[:, 2])
            c, t = profile(compact(p))
            assert verify(g, body, c, t, limit=10000000)["status"] == "ok"
        results.append(
            dict(
                j=j,
                k=k,
                f=f,
                solved=int(b > 0),
                old=prev["band_ops"],
                new=new["band_ops"],
            )
        )
    write(OUT / (tag + "_tests.csv"), results)
    print(
        len(results),
        "equal graphs on path and counts",
        sum(r["solved"] for r in results),
        "paths",
    )
    for (f,), x in group(results, "f").items():
        print("phase", f, *(sum(r[v] for r in x) for v in ("old", "new")), flush=True)


def agree(tag, study, ref):
    rows = []
    for (uid,), grouped in group(read(OUT / (tag + ".csv")), "uid").items():
        a, b = [next(x for x in grouped if x["method"] == m) for m in (ref, study)]
        if a["front"] == "endpoint":
            continue
        common = "timeout" not in (a["reason"], b["reason"])
        if common:
            for key in [
                "coef_sha",
                "reason",
                "expanded",
                "band_runs",
                "cells_tested",
                "graph_edges",
            ]:
                if a.get(key) != b.get(key):
                    raise ValueError(("non-runtime divergence", uid, key))
        rows.append(
            dict(
                uid=uid,
                shared=int(common),
                prev=a["reason"],
                current=b["reason"],
                prev_ops=a.get("band_ops"),
                current_ops=b.get("band_ops"),
            )
        )
    write(OUT / "tables" / tag / "agreement.csv", rows)
    print(tag, Counter((x["prev"], x["current"]) for x in rows), flush=True)


if __name__ == "__main__":
    for split in sys.argv[1:]:
        if split == "test":
            equivalence(fast, "phase", S["test_seed"])
        else:
            run(split, S, partial(measure, strategy=strategy), "phase")
            agree("phase_" + split + "_route", "merged", "staged")
