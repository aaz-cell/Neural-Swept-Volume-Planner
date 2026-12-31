"""Demand evaluation vs eager construction in the same contracted graph."""

import sys, ctypes as ct, json, time
import numpy as np
from pathlib import Path
from stencil_cost11 import plans, S as PROFILE
from protocol import OUT, read, write, group, pin, Grid, partition
from phase11 import fast, invoke, queries, shapes, compact, profile
from dyadic11 import verify

selected = ct.CDLL(str(OUT / "rowrequest11.so")).rowrequest11
selected.argtypes = fast.argtypes
selected.restype = fast.restype
S = json.loads(Path(__file__).with_suffix(".json").read_text())


def audit(g, b, ep, m, k, f, j, rng, *, strict=True, retain_limits=False):
    rows = {}
    jobs = list(m.items())
    rng.shuffle(jobs)
    for name, fun in jobs:
        tick = time.perf_counter()
        counts = {}
        length, path, work = invoke(
            g, b, ep, k, queries(counts, [f], test=6, binding=fun), watch=30.0
        )
        ms = (time.perf_counter() - tick) * 1.0e3
        if strict and length < 0:
            raise ValueError((j, name, length))
        if not strict and length < 0 and length != -2:
            raise ValueError("unexpected limit")
        row = dict(
            j=j,
            size=g.a.shape[0],
            k=k,
            f=f,
            code=length,
            method=name,
            elapsed=ms,
            visited=work[0],
            edges=work[1],
            templates=work[2],
            pairs=work[3],
            loaded=work[4],
            **counts,
        )
        rows[name] = row, path
    control, p = rows["eager"]
    ok = control["code"] >= 0
    for name, (a, q) in rows.items():
        if retain_limits and a["code"] == -2:
            continue
        if ok and (
            not np.array_equal(q, p)
            or any(
                a[l] != control[l] for l in ["code", "visited", "edges", "band_turns"]
            )
        ):
            raise AssertionError((j, a, control))
        if (strict or not ok) and a["code"] > 0 and name != "eager":
            z = q.copy()
            z[:, 2] = np.unwrap(z[:, 2])
            u, t = profile(compact(z))
            assert verify(g, b, u, t, limit=10000000)["status"] == "ok"
    return [row for row, p in rows.values()]


def small(seed, count=288):
    rng = np.random.default_rng(seed)
    shapes()
    for j in range(count):
        b = partition(
            [
                "rect",
                "U",
                "T",
                "circle",
                "jackal",
                "recess11",
                "chisel11",
                "hook",
                "L",
                "long",
            ][j % 10]
        )[0]
        r = rng.choice([0.085, 0.125, 0.18, 0.24])
        n = int(np.ceil((np.linalg.norm(b, axis=1).max() + 0.09) / r)) + 1
        h = 4 * n + int(rng.integers(12, 27))
        w = 7 * n + int(rng.integers(8, 23))
        a = rng.random((h, w)) < rng.uniform(0.002, 0.052)
        ep = [(n, n), (h - 1 - n, w - n - 1)]
        if j % 9 != 0:
            for y, x in ep:
                a[y - n : y + n + 1, x - n : x + n + 1] = False
        g = Grid(a, r, (*rng.uniform(-2, 2, 2), rng.uniform(-4, 4))).setup()
        k = [1, 4, 8, 12, 16, 24][(j // 4 + j) % 6]
        f = [1, 3, 5, 7][j % 4]
        yield j, g, b, ep, k, f


def book(tag, methods, phase, rows):
    write(OUT / (tag + "_" + phase + ".csv"), rows)
    records = []
    for (f, k, n), block in group(rows, "f", "k", "size").items():
        sizes = [r for r in block if r["method"] == "eager"]
        if phase == "small":
            continue
        for name in methods:
            v = [r for r in block if r["method"] == name]
            assert len(v) == len(sizes)
            selected = {r["j"] for r in sizes if r["code"] >= 0}
            part = [r for r in v if r["j"] in selected and r["code"] >= 0]
            rec = dict(
                arm=name,
                f=f,
                k=k,
                n=n,
                inputs=len(v),
                accepted=sum(r["code"] > 0 for r in v),
                controls=len(part),
                limit=sum(r["code"] < 0 for r in v),
                ms_all=np.mean([r["elapsed"] for r in v]),
            )
            if part:
                rec.update(
                    ms=np.mean([r["elapsed"] for r in part]),
                    median=np.median([r["elapsed"] for r in part]),
                    work=np.mean([r["band_ops"] for r in part]),
                    runs=np.mean([r["band_runs"] for r in part]),
                )
            records.append(rec)
    if records:
        write(OUT / "tables" / (tag + "_dev.csv"), records)
    print(
        tag,
        phase,
        len(rows),
        [(i, sum(r["method"] == i and r["code"] > 0 for r in rows)) for i in methods],
        flush=True,
    )


def experiment(tag, cfg, methods, phase, *, retain_limits=False):
    pin()
    st = cfg["test_seed"]
    rng = np.random.default_rng(cfg["repeat_seed"])
    if phase == "small":
        rows = [
            r
            for j, g, b, ep, k, f in small(st)
            for r in audit(g, b, ep, methods, k, f, j, rng)
        ]
    elif phase == "dev":
        rows = []
        for j, name, g, b, ep in plans():
            for f, k in PROFILE["regimes"]:
                x = OUT / tag / f"{j}_{f}_{k}.csv"
                if x.exists():
                    v = read(x)
                    assert set(methods) == {r["method"] for r in v}
                    for d in v:
                        for key in set(d) - {"method"}:
                            d[key] = float(d[key])
                else:
                    v = audit(
                        g,
                        b,
                        ep,
                        methods,
                        k,
                        f,
                        j,
                        rng,
                        strict=False,
                        retain_limits=retain_limits,
                    )
                    write(x, v)
                rows += v
            print(
                "elapsed",
                j,
                [
                    (v["method"], int(v["elapsed"]), v["code"])
                    for v in rows[-len(methods) :]
                ],
                flush=True,
            )
    else:
        raise ValueError(phase)
    book(tag, methods, phase, rows)


if __name__ == "__main__":
    for op in sys.argv[1:]:
        experiment("rowrequest", S, dict(eager=fast, demand=selected), op)
