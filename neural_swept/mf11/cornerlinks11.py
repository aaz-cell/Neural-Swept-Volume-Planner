"""Unit and controlled end-to-end tests of the diagonal portal criterion."""

import ctypes as ct
import json, sys
from collections import Counter
from pathlib import Path
from functools import partial
import numpy as np
from protocol import Grid, OUT, partition, write, pin
from confirm11 import shapes
from solid11 import ptr
from pages11 import invoke, paged
from bands_route11 import queries, run, measure, default, kernel
from front11 import compact, profile

SPEC = json.loads(Path(__file__).with_suffix(".json").read_text())
lib = ct.CDLL(str(OUT / "cornerlinks11.so"))
corner = lib.cornerlinks11
corner.argtypes = kernel.argtypes
corner.restype = ct.c_int


def strategy(kind, events):
    if kind in ("pages", "bands"):
        return default(kind, events)
    if kind == "fixed":
        return queries(events, [1, 3], test=2, binding=corner)
    if kind == "diagonal":
        return queries(events, [1], test=6, binding=corner)
    if kind == "staged":

        def branch(s, a, b, c, d, k, *args):
            return queries(events, [1, 3] if k > 1 else [1], test=6, binding=corner)(
                s, a, b, c, d, k, *args
            )

        return branch
    raise KeyError(kind)


def test():
    from dyadic11 import verify

    pin()
    shapes()
    rng = np.random.default_rng(SPEC["test_seed"])
    cases = []
    for i in range(384):
        body = partition(
            ["rect", "chisel11", "recess11", "circle", "hook", "jackal", "L", "long"][
                i % 8
            ]
        )[0]
        h, w = map(int, rng.integers([18, 31], [47, 76]))
        pitch = float(rng.choice([0.1, 0.12, 0.15, 0.18]))
        wh = int(np.ceil((np.linalg.norm(body, axis=1).max() + 0.10) / pitch))
        h = max(h, 2 * wh + 1)
        w = max(w, 4 * wh + 7)
        cells = rng.random((h, w)) < rng.uniform(0.002, 0.04)
        endpoints = ((wh, wh), (h - 1 - wh, w - 1 - wh))
        for y, x in endpoints:
            cells[y - wh : y + wh + 1, x - wh : x + wh + 1] = False
        f = 1 if i % 4 != 1 else 3
        yaw = rng.uniform(-7, 7)
        g = Grid(cells, pitch, (*rng.uniform(-4, 4, 2), yaw))
        k = [1, 4, 8, 12, 16][i % 5]
        fixed, path, _ = invoke(
            g, body, endpoints, k, queries({}, [f], test=3, binding=corner)
        )
        assert fixed >= 0
        code, p, stats = invoke(
            g, body, endpoints, k, queries({}, [f], test=6, binding=corner)
        )
        assert code >= 0
        dense = Grid(
            np.repeat(np.repeat(g.a, f, axis=0), f, axis=1), pitch / f, g.origin
        )
        ep = np.array(endpoints) * f + f // 2
        other, _, _ = invoke(dense, body, ep, k, paged({}))
        assert other >= 0 and (code > 0) == (other > 0) and (code or not fixed), (
            i,
            k,
            code,
            other,
            fixed,
        )
        row = dict(
            index=i, k=k, f=f, dense=other >= 1, axis=fixed >= 1, contracted=code >= 1
        )
        if code:
            p[:, 2] = np.unwrap(p[:, 2])
            assert np.max(abs(p[[0, -1], :2] - g.world(ep[::-1] // f))) < 1.0e-9
            c, t = profile(compact(p))
            assert verify(g, body, c, t, limit=10000000)["status"] == "ok"
            u = g.local(p[:, :2])
            moves = abs(np.diff(u, axis=0))
            diagonal = moves.min(1) > 1.0e-7
            assert (moves[diagonal].max(axis=1) <= pitch / f + 1.0e-9).all()
            row.update(
                diagonal=int(diagonal.sum()),
                turns=int((abs(np.diff(p[:, 2])) > 1.0e-8).sum()),
            )
        cases.append(row)
    # Explicit counterexample at 5cm: k=1 has no angular moves whatsoever.
    body = partition("recess11")[0]
    g = Grid(np.zeros((54, 70), bool), 0.05)
    ep = ((14, 15), (34, 48))
    assert invoke(g, body, ep, 1, queries({}, [3]))[0] == -2
    assert invoke(g, body, ep, 1, queries({}, [3], test=3, binding=corner))[0] > 0
    diag = sum(r.get("diagonal", 0) > 0 for r in cases)
    assert diag > 0
    write(OUT / "cornerlinks_tests.csv", cases)
    print(
        len(cases),
        "reference component pairs, axis/diagonal",
        Counter((x["axis"], x["contracted"]) for x in cases),
        "diagonal paths",
        diag,
    )


if __name__ == "__main__":
    for op in sys.argv[1:]:
        if op == "test":
            test()
        else:
            run(
                op,
                config=SPEC,
                fn=partial(measure, strategy=strategy),
                prefix="cornerlinks",
            )
