"""Compare two constructors, each with and without verified chord reduction."""

from collections import Counter
from pathlib import Path
import json, sys, time
import numpy as np
from protocol import Grid, pin, OUT, partition, write, read, group
from confirm11 import shapes
from solid11 import Solid
from front11 import compact, profile
from cornerlinks11 import strategy
from pages11 import invoke
from bands_route11 import run, measure
from reduce11 import shorten

S = json.loads(Path(__file__).with_suffix(".json").read_text())


def dag(s, p, cap):
    tick = time.perf_counter()
    route, charge = shorten(
        s, p, mode="shortcut", cap=max(0.0, cap - 0.04 * len(p)), h=S["horizon"]
    )
    charge.update(
        chord_ms=1e3 * (time.perf_counter() - tick),
        knots_in=len(p),
        knots_out=len(route),
    )
    return route, charge


def evaluate(grid, task, name, kind, cap):
    return measure(
        grid,
        task,
        name,
        kind.removeprefix("pull_"),
        cap,
        strategy=strategy,
        reducer=dag if kind.startswith("pull_") else None,
    )


def test():
    from dyadic11 import verify

    pin()
    shapes()
    rng = np.random.default_rng(S["test_seed"])
    results = []
    for j in range(192):
        body = partition(
            ["rect", "L", "jackal", "recess11", "chisel11", "long", "circle", "hook"][
                j % 8
            ]
        )[0]
        pitch = float(rng.choice([0.09, 0.12, 0.19, 0.21]))
        wh = int(np.ceil((np.linalg.norm(body, axis=1).max() + 0.11) / pitch))
        h, w = 3 * wh + 14, 5 * wh + 25
        occupancy = rng.random((h, w)) < rng.uniform(0.001, 0.027)
        ep = [(wh, wh), (h - 1 - wh, w - 1 - wh)]
        for y, x in ep:
            occupancy[y - wh : y + wh + 1, x - wh : x + wh + 1] = False
        g = Grid(occupancy, pitch, (*rng.uniform(-5, 5, 2), rng.uniform(-8, 8)))
        k = (1, 8, 16)[j % 3]
        record = dict(i=j)
        for method in ["diagonal", "pages"]:
            code, poses, _ = invoke(g, body, ep, k, strategy(method, {}))
            if code < 0:
                raise ValueError(code)
            record[method] = code > 0
            if code == 0:
                continue
            poses = poses[::-1].copy()
            poses[:, 2] = np.unwrap(poses[:, 2])
            p = compact(poses)
            s = Solid(body, g, gate=2)
            q, charge = dag(s, p, 500.0)
            ref, info = shorten(s, p, mode="densepath", cap=3000.0, h=S["horizon"])
            assert np.array_equal(q, ref) and not charge.get("fallback")
            assert np.array_equal(q[[0, -1]], p[[0, -1]])
            c, t = profile(q)
            assert t.sum() <= profile(p)[1].sum() + 1.0e-9
            assert abs(charge["predicted_duration"] - t.sum()) < 1.0e-7
            assert verify(g, body, c, t, limit=10000000)["status"] == "ok"
            record[method + "_removed"] = len(p) - len(q)
        assert record["diagonal"] == record["pages"]
        results.append(record)
    write(OUT / "pull_tests.csv", results)
    print(len(results), sum(r["pages"] for r in results), "paired paths")
    assert sum(r.get("diagonal_removed", 0) for r in results) > 0


def summary(tag):
    rows = [r for r in read(OUT / (tag + ".csv")) if r["front"] != "endpoint"]
    common = {
        uid
        for (uid,), grp in group(rows, "uid").items()
        if all(int(x["success"]) for x in grp)
    }
    summary = []
    for (m,), rr in group(rows, "method").items():
        ok = [r for r in rr if r["uid"] in common]
        rec = dict(
            method=m,
            n=len(rr),
            success=sum(int(r["success"]) for r in rr),
            common=len(ok),
        )
        for scope, values, keys in [
            (
                "every",
                rr,
                "queries ms chord_ms front_ms verify_ms fit_ms priced blocked",
            ),
            (
                "common",
                ok,
                "queries ms chord_ms knots_in knots_out length duration jerk lateral speed acc",
            ),
        ]:
            for key in keys.split():
                rec[scope + "_" + key] = np.mean(
                    [float(r.get(key) or 0) for r in values]
                )
        summary.append(rec)
    write(OUT / "tables" / tag / "quality.csv", summary)


if __name__ == "__main__":
    for op in sys.argv[1:]:
        if op == "test":
            test()
        else:
            run(op, S, evaluate, "pull")
            summary("pull_" + op + "_route")
