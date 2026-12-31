"""Reachability-preserving run contraction for the axis-motion graph.
All measures include template construction on this map/shape, not a cached graph.
"""

import ctypes as ct
import json, sys, time
from pathlib import Path
from collections import Counter
import numpy as np
from protocol import OUT, read, write, Grid, partition, group, pin, SAFE
from confirm11 import shapes
from traverse11 import travel, evaluate, paired11, audit_route
from pages11 import paged, cohort, invoke
from solid11 import Solid, ptr
from front11 import compact, profile
from subcover_trial11 import report

SPEC = json.loads(Path(__file__).with_suffix(".json").read_text())
lib = ct.CDLL(str(OUT / "bands_route11.so"))
kernel = lib.bands_route11
kernel.argtypes = travel.argtypes + [ct.c_int, ct.c_void_p]
kernel.restype = ct.c_int


def queries(usage, levels, *, test=False, binding=kernel):
    def search(s, a, b, c, d, k, yaw, skip, p, n, cap, info):
        tick = time.perf_counter()
        work = np.zeros(5)
        counters = np.zeros(4)
        code = -1
        for f in levels:
            part = np.zeros_like(work)
            saved = np.zeros_like(counters)
            seconds = cap - (time.perf_counter() - tick)
            if seconds <= 0:
                return -1
            code = binding(
                s, a, b, c, d, k, yaw, f, p, n, seconds, ptr(part), test, ptr(saved)
            )
            work += part
            counters += saved
            usage.update(scale_used=f, heading_count=k, last_status=code)
            usage["attempts_band"] = usage.get("attempts_band", 0) + 1
            if code != 0:
                break
        for key, value in zip(
            ("band_runs", "band_ops", "band_parts", "band_turns"), counters
        ):
            usage[key] = int(value) + usage.get(key, 0)
        np.ctypeslib.as_array(ct.cast(info, ct.POINTER(ct.c_double)), shape=(5,))[:] = (
            work
        )
        return code

    return search


def test():
    from dyadic11 import verify

    pin()
    shapes()
    rng = np.random.default_rng(SPEC["seeds"][0])
    rows = []
    for j in range(320):
        h, w = map(int, rng.integers([17, 23], [45, 65]))
        r = float(rng.choice([0.08, 0.1, 0.15, 0.2]))
        body = partition(
            ["jackal", "circle", "chisel11", "rect", "recess11", "U", "L", "hook"][
                j % 8
            ]
        )[0]
        wh = int(np.ceil((np.linalg.norm(body, axis=1).max() + 0.1) / r))
        h = max(h, 2 * wh + 1)
        w = max(w, 4 * wh + 4)
        a = rng.random((h, w)) < rng.uniform(0.0, 0.028)
        ends = ((wh, wh), (h - 1 - wh, w - 1 - wh))
        for y, x in ends:
            a[y - wh : y + wh + 1, x - wh : x + wh + 1] = False
        g = Grid(a, r, (*rng.uniform(-3, 5, 2), rng.uniform(-np.pi, np.pi))).setup()
        k = (1, 8, 16, 12)[(j // 4 + j % 3) % 4]
        f = 3 if j % 3 == 0 else 1
        cost = {}
        code, p, work = invoke(g, body, ends, k, queries(cost, [f], test=True))
        assert code >= 0, (j, code)
        assert invoke(g, body, ends, k, queries({}, [2]))[0] == -2
        assert invoke(g, body, ends, k, queries({}, [f]), watch=0.0)[0] == -1
        if code > 2:
            assert invoke(g, body, ends, k, queries({}, [f]), limit=2)[0] == -2
        record = dict(
            j=j, r=r, k=k, f=f, solutions=int(code > 0), expanded=work[0], **cost
        )
        if code:
            assert np.max(abs(p[[0, -1], :2] - g.world(ends[::-1]))) < 1.0e-10
            p[:, 2] = np.unwrap(p[:, 2])
            z = compact(p)
            dif = np.abs(np.diff(z, axis=0))
            assert (np.max(dif[:, :2], axis=1)[dif[:, 2] > 1e-8] < 1e-9).all()
            margin = g.distances(body, p).min()
            assert margin >= SAFE - 1.0e-11, (j, margin)
            c, t = profile(z)
            report = verify(g, body, c, t, limit=10000000)
            # If the continuous and integer tests disagree, report rather than
            # returning a trajectory even when the discrete edges were valid.
            assert report["status"] == "ok", (j, report)
            record.update(
                turns=(dif[:, 2] > 1.0e-8).sum(), yaw=dif[:, 2].sum(), distance=margin
            )
        rows.append(record)
    write(OUT / "bands_equivalence.csv", rows)
    print(
        "checks",
        len(rows),
        "constructed",
        sum(r["solutions"] for r in rows),
        "using spin",
        sum(int(r.get("turns", 0) > 0) for r in rows),
        flush=True,
    )
    assert any(r.get("turns", 0) > 0 for r in rows)


def default(kind, rec):
    if kind == "pages":
        return paged(rec)
    if kind not in ["bands", "fine"]:
        raise KeyError(kind)
    return queries(rec, [1, 3] if kind == "fine" else [1])


def measure(grid, task, name, kind, cap, *, strategy=default, reducer=None):
    tick = time.perf_counter()
    use = {}
    fn = strategy(kind, use)
    row, p = evaluate(grid, task, name, "hybrid", cap, fine_search=fn, reducer=reducer)
    row.update(use)
    ms = (time.perf_counter() - tick) * 1000
    row.update(ms=ms, over=max(0.0, ms - cap))
    if ms > cap:
        row.update(success=0, reason="timeout")
        p = None
    return row, p


def run(split, config=SPEC, fn=measure, prefix="bands"):
    tag = prefix + "_" + split + "_route"
    paired11.compare(
        tag,
        split,
        True,
        config["control"],
        config["wall_ms"],
        config["seed"],
        fn,
        audit_route,
        stamp=config,
        population=config["case_counts"][split],
        source=lambda: cohort(split),
    )
    report(tag, config["hypotheses"])
    stage = []
    rows = [r for r in read(OUT / (tag + ".csv")) if r["front"] != "endpoint"]
    for (grid, method), part in sorted(group(rows, "map", "method").items()):
        rec = dict(map=grid, method=method, n=len(part))
        counts = Counter(x["reason"] for x in part)
        rec.update(counts)
        for v in [
            "expanded",
            "front_ms",
            "queries",
            "ms",
            "graph_edges",
            "band_runs",
            "band_ops",
            "band_turns",
            "attempts_band",
            "label_bytes",
        ]:
            rec["mean_" + v] = np.mean([float(x.get(v) or 0) for x in part])
        for f in ["1", "3"]:
            rec["solution_at_" + f] = sum(
                x.get("scale_used") == f and int(x["success"]) for x in part
            )
        for k in ["1", "16"]:
            rec["headed_" + k] = sum(
                (x.get("heading_count") or x.get("k")) == k and int(x["success"])
                for x in part
            )
        stage.append(rec)
    write(OUT / "tables" / tag / "effort.csv", stage)


if __name__ == "__main__":
    for op in sys.argv[1:]:
        if op == "test":
            test()
        else:
            run(op)
