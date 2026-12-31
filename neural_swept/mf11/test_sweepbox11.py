"""Numerical tests and timing diagnostics of the optional interval filter."""

from collections import Counter
from time import perf_counter
import hashlib
from math import comb
import sys
import numpy as np
from protocol import OUT, pin, read, write, Grid, partition, basis, group
from predicate11 import reference, SAFE, T, offsets
from nest11 import shared
from sweepbox11 import boxes, enclosure


def test():
    pin()
    rows = []
    rng = np.random.default_rng(119500)
    for i in range(720):
        g = Grid(
            rng.random((17, 19)) < 0.052,
            (0.25, 0.6, 1.0, 1.5)[i % 4],
            rng.normal(size=3),
            i % 3 == 1,
        ).setup()
        b = partition(["rect", "circle", "L", "U", "jackal", "long", "hook"][i % 7])[
            0
        ] * rng.uniform(0.18, 1.8)
        t = rng.uniform(0.1, 5.1, 1 + i % 5)
        c = (
            rng.normal(size=(len(t), 6, 3))
            * 0.04
            / t[:, None, None] ** np.arange(6)[None, :, None]
        )
        c[:, 0, :2] += g.world(rng.uniform(0, 16, (len(t), 2)))
        c[:, 0, 2] += rng.normal(0, 4, len(t))
        if i % 3 == 0:
            c[:, 1, 2] += rng.normal(0, 13) / t
        if i % 5 == 0:
            c[:, 3:] = (
                np.array([10, -15, 6])[None, :, None]
                * rng.normal(0, 0.4, (len(t), 1, 3))
                / t[:, None, None] ** np.arange(3, 6)[None, :, None]
            )
        z = T @ (c * t[:, None, None] ** np.arange(6)[None, :, None])
        low, high = enclosure(b, z, np.linalg.norm(b, axis=1).max())
        tau = np.r_[0.0, rng.random(22), 1.0]
        p = basis(tau * t[:, None]) @ c
        xy = p[:, :, None, :2] + offsets(b, p[:, :, 2].ravel()).reshape(
            len(t), len(tau), len(b), 2
        )
        violation = max(
            np.max(low - xy.min(axis=(1, 2))), np.max(xy.max(axis=(1, 2)) - high)
        )
        assert violation < 1.0e-12
        code, x = boxes(g, b, c, t)
        base = shared(g, b, c, t)[0]
        ref = reference(g, b, c, t)
        assert not (code == "ok" and ref != "ok"), (i, code, ref, x)
        rows.append(
            dict(i=i, near=ref, shared=base, boxed=code, sampled_escape=violation, **x)
        )
    b = partition("long")[0]
    a = np.zeros((16, 16), bool)
    a[8, 8] = True
    g = Grid(a, 0.2).setup()
    c = np.zeros((1, 6, 3))
    c[0, 0] = [1.1, 1.7, -np.pi / 2]
    c[0, 1] = [0.0, 0.0, np.pi]
    assert min(g.distances(b, basis(np.array([0.0, 1.0])) @ c[0])) > SAFE
    assert boxes(g, b, c, np.ones(1))[0] != "ok"
    for discs in (0, 1):
        g = Grid(a, 0.2, discs=discs).setup()
        s = b[:, 0].max()
        for x, sign in [(1.6 - s - SAFE, -1), (s + SAFE, 1)]:
            for d in [-1.0e-7, 1.0e-7]:
                c = np.zeros((1, 6, 3))
                c[0, 0] = [x + sign * d, 1.7, 0.0]
                ok = boxes(g, b, c, np.ones(1))[0] == "ok"
                assert ok == (d > 0), (x, d, ok, s)
    write(OUT / "sweepbox_tests.csv", rows)
    print(Counter((r["near"], r["shared"], r["boxed"]) for r in rows))


def benchmark(dev):
    from clock11 import dataset

    pin()
    tag = "batch_dev" if dev else "junction_capacity"
    accepted = group(
        [
            r
            for r in read(OUT / (tag + ".csv"))
            if int(r["success"])
            and (
                r["method"] == "gate"
                if dev
                else r["method"] == "swing" and r.get("junction_result")
            )
        ],
        "archive",
    )
    rng = np.random.default_rng(119502)
    out = []
    for i, g, items in dataset("dev" if dev else "junction"):
        lab = f"accepted_{i}.npz"
        if (lab,) not in accepted:
            continue
        with np.load(OUT / tag / lab, allow_pickle=False) as s:
            for r in accepted[(lab,)]:
                k = r["record"]
                c, t = s[k + "_c"], s[k + "_t"]
                assert (
                    r["coef_sha"]
                    == hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
                )
                b = partition(r["name"])[0]
                for fn in rng.permutation(["boxes", "shared"]):
                    tic = perf_counter()
                    status, v = (
                        boxes(g, b, c, t) if fn == "boxes" else shared(g, b, c, t)
                    )
                    dt = 1.0e3 * (perf_counter() - tic)
                    assert status == "ok", r["uid"]
                    out.append(
                        dict(
                            uid=r["uid"],
                            method=fn,
                            dataset=r["dataset"],
                            name=r["name"],
                            state=status,
                            ms=dt,
                            **v,
                        )
                    )
    write(OUT / ("sweepbox_" + tag + ".csv"), out)
    for (m,), v in group(out, "method").items():
        print(
            tag,
            m,
            len(v),
            Counter((r["state"], r.get("fallback", 0)) for r in v),
            np.mean([r["ms"] for r in v]),
            np.percentile([r["ms"] for r in v], 95),
            np.mean([r.get("polygons", 0) for r in v]),
        )


if __name__ == "__main__":
    for op in sys.argv[1:]:
        if op == "test":
            test()
        elif op in ("dev", "junction"):
            benchmark(op == "dev")
        else:
            raise ValueError(op)
