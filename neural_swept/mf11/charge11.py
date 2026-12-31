"""Place a winding correction on a free portion of the path, offline only."""

import os, sys, json, time, hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from protocol import OUT, read, write, partition, parallel, sha
from extension11 import inputs, bundle
from tether11 import chain, inventory
from bonn11 import make_grid, data, shapes, lock, grid_hash
from weave11 import correct
from strand11 import improve, fringe11
from pulse11 import rest, stretch, split, metrics, shorten, Solid, check, limits

S = json.loads(Path(__file__).with_suffix(".json").read_text())
dest = OUT / "charge"


def load_case(uid):
    cohort, area, n, body, *_ = uid.split(".")
    if cohort == "laserhold":
        g, b, items = inputs(area, body)
        (sc,) = [z for m, z, t, ep in items if m["uid"] == uid]
    elif cohort == "bonn":
        shapes()
        g = make_grid(area)
        h = lock()
        b = partition(body)[0]
        assert (
            h["grids"][area] == grid_hash(g)
            and h["bodies"][body] == hashlib.sha256(b.tobytes()).hexdigest()
        )
        (sc,) = [z for m, z in data(area, g, body)[0] if m["uid"] == uid]
    else:
        raise ValueError(uid)
    return g, b, sc


def variants(p, ends):
    winding = int(np.rint((ends[1, 2] - p[-1, 2]) / (2 * np.pi)))
    assert winding and np.allclose(ends[0], p[0], rtol=0, atol=1e-12)
    change = np.array([0.0, 0.0, winding * 2 * np.pi])
    for j, v in enumerate(p):
        a = np.vstack([p[: j + 1], p[j:] + change])
        a[-1] = ends[-1]
        yield "start" if not j else "stationary", j, 0.0, a
    for i, (a, b) in enumerate(zip(p, p[1:])):
        for f in S["spans"]:
            mid = a + f * (b - a)
            x = np.vstack(
                (
                    p[: i + 1],
                    np.empty((0, 3)) if f == 1.0 else mid[None, :] + change,
                    p[i + 1 :] + change,
                )
            )
            x[-1] = ends[-1]
            yield "moving", i, f, x
            if f < 1.0:
                x = np.vstack((p[: i + 1], b - f * (b - a), p[i + 1 :] + change))
                x[-1] = ends[-1]
                yield "terminal", i, f, x


def time_law(p, t0):
    lo = S["minimum_ramp"]
    hi = S["nominal_ramp"]

    def duration(r):
        return rest(p, r)[1].sum()

    v = duration(hi)
    if v <= t0.sum():
        r = hi
    elif duration(lo) > t0.sum():
        return v, lo, None
    else:
        for i in range(18):
            m = (lo + hi) * 0.5
            if duration(m) <= t0.sum():
                lo = m
            else:
                hi = m
        r = lo
    return v, r, stretch(*rest(p, r), t0)


def run(job):
    uid, f, k = job
    prefix = uid + "_" + str(f)
    out = dest / (prefix + ".csv")
    if out.exists():
        return read(out)
    g, b, sc = load_case(uid)
    s = Solid(b, g, gate=2)
    target = sc[1][[0, -1]]
    delta = int(np.rint(np.diff(target[:, 2])[0] / (2 * np.pi)))
    assert delta
    ep = target.copy()
    ep[-1, 2] -= 2 * np.pi * delta
    task = dict(
        uid=uid,
        map=uid.split(".")[1],
        name=sc[0],
        f=f,
        k=k,
        wind=delta,
        part="window",
        allocated=sc[2].sum(),
        outcome="undetermined",
    )
    tic = time.perf_counter()
    runs, _ = fringe11.sparse(g, b, f, k, 40000000)
    p, stat = chain(g, b, ep, f, k, runs)
    task.update(stat, graph_s=time.perf_counter() - tic)
    if p is None:
        task.update(reason="seed")
        write(out, [task])
        return read(out)
    meta, history, arr = improve(g, b, ep, p)
    if "path" not in arr:
        meta, history, arr = correct(g, b, ep, arr["failed"], False)
    if "path" not in arr:
        task.update(reason="projection")
        write(out, [task])
        return read(out)
    p = arr["path"]
    for _ in range(2):
        p, _ = shorten(s, p, h=32, cap=60000.0)
    rows = []
    for i, (mode, j, u, polyline) in enumerate(variants(p, target)):
        assert np.array_equal(polyline[[0, -1]], target)
        c, t = rest(polyline)
        r = dict(
            **task,
            mode=mode,
            index=j,
            fraction=u,
            nominal=t.sum(),
            reason="geometry",
            upper="",
        )
        rows.append(r)
        code, _, v, _ = s.check(c, t, depth=18)
        r.update(geometry=code, upper=v[1])
        if code != 1:
            continue
        nominal, ramp, ct = time_law(polyline, sc[2])
        r.update(ramp=ramp, reason="duration" if ct is None else "verification")
        if ct is None:
            continue
        for mul in (1, 8, 32):
            c, t = split(*ct, mul)
            ok, a = check(g, sc, c, t)
            if not ok:
                continue
            r.update(
                bundle(
                    g,
                    b,
                    sc,
                    target,
                    r,
                    "winding",
                    mode,
                    dest / f"{f}_{i}",
                    dict(c=c, t=t, path=polyline),
                )
            )
            r.update(
                reason="ok",
                subdivision=mul,
                **{
                    j: metrics(c, t)[j]
                    for j in ["length", "jerk", "acc", "omega", "alpha"]
                },
            )
            break
    print(uid, f, Counter((r["mode"], r["reason"]) for r in rows), flush=True)
    write(out, rows)
    return read(out)


def test():
    rng = np.random.default_rng(S["seed"])
    trial = []
    for winding in [1, -1, 2, -2]:
        p = rng.uniform(-0.12, 0.12, (4, 3))
        ep = p[[0, -1]]
        ep[-1, 2] += 2 * np.pi * winding
        for mode, j, t, x in variants(p, ep):
            assert np.array_equal(x[[0, -1]], ep)
            v, r, ct = time_law(x, np.array([10.0, 10.0]))
            assert ct is not None and (limits(*ct)[0] == 1).all()
            assert time_law(x, np.array([0.1, 0.1]))[-1] is None
            trial.append(dict(wind=winding, mode=mode, i=j, t=t, required=v))
    write(dest / "tests.csv", trial)
    print("turns", len(trial), flush=True)


def roster():
    ids = [
        r["uid"]
        for r in inventory()
        if r["part"] == "window" and r["outcome"] == "undetermined"
    ]
    ids += list(
        json.loads(Path(__file__).with_name("yawcase11.json").read_text())["names"]
    )
    group = []
    for uid in ids:
        g, b, sc = load_case(uid)
        if abs(sc[1][-1, 2] - sc[1][0, 2]) > np.pi:
            group.append(uid)
    return group


if __name__ == "__main__":
    for op in sys.argv[1:]:
        if op == "test":
            test()
        elif op == "run":
            jobs = [(u, f, k) for u in roster() for f, k in S["levels"]]
            print("winding tasks", jobs, flush=True)
            rows = [
                x
                for batch in parallel(run, jobs, min(4, int(os.getenv("WORKERS", 1))))
                for x in batch
            ]
            write(OUT / "charge.csv", rows)
        else:
            raise ValueError(op)
