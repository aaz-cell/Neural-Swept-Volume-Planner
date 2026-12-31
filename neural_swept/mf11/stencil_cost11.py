"""Synthetic development with no inherited map or real source vertex."""

import sys, json, time, ctypes as ct
import numpy as np
from pathlib import Path
from protocol import OUT, Grid, pin, partition, read, group, write
from solid11 import Solid, ptr
from confirm11 import shapes
from pages11 import invoke
from phase11 import queries, fast

S = json.loads(Path(__file__).with_suffix(".json").read_text())


def plans():
    shapes()
    rng = np.random.default_rng(S["seed"])
    for j, (n, name) in enumerate((n, z) for n in S["sizes"] for z in S["bodies"]):
        g = np.zeros((n, n), bool)
        # Unmeasured margins + an orthogonal labyrinth. Keep gaps even when
        # a particular footprint cannot pass them.
        g[: n // 8] = True
        g[-n // 8 :] = True
        g[:, : n // 8] = True
        g[:, -n // 8 :] = True
        for v in [g, g.T]:
            for i in range(n // 8 + 67, n * 7 // 8 - 20, 89):
                v[i : i + 2] = True
                for x in range(n // 8 + 22, n * 7 // 8 - 24, 63):
                    a = x + rng.integers(-9, 9)
                    b = a + rng.integers(14, 23)
                    v[i : i + 2, a:b] = False
        p = (n // 4, n // 4)
        q = (n * 3 // 4, n * 3 // 4)
        g |= rng.random(g.shape) < 0.0003
        for y, x in (p, q):
            g[y - 16 : y + 17, x - 16 : x + 17] = False
        world = Grid(
            g, S["resolution"], (*rng.uniform(-3, 3, 2), rng.uniform(-np.pi, np.pi))
        ).setup()
        yield j, name, world, partition(name)[0], (p, q)


def profile():
    pin()
    solver = ct.CDLL(str(OUT / "stencil_cost11.so")).stencil_cost11
    solver.restype = ct.c_int
    solver.argtypes = (
        [ct.c_void_p] + [ct.c_int] * 6 + [ct.c_void_p, ct.c_int, ct.c_void_p]
    )
    rows = (
        read(OUT / "stencil_profile.csv")
        if (OUT / "stencil_profile.csv").exists()
        else []
    )
    for d in rows:
        for key in d:
            if key not in ["name"]:
                d[key] = float(d[key])
        for key in ["n", "j", "rep", "connected", "f", "k"]:
            d[key] = int(d[key])
        d.setdefault("state", "ok")
    assert len(rows) % 12 == 0
    for j, name, g, body, ep in plans():
        if j < len(rows) // 12:
            continue
        s = Solid(body, g, gate=2)
        for f, k in S["regimes"]:
            b, p, _ = invoke(
                g, body, ep, k, queries({}, [f], test=6, binding=fast), watch=20.0
            )
            for i in range(S["repeat"]):
                record = np.full(11, np.nan)
                q = np.empty((65536, 3))
                tick = time.perf_counter()
                a = solver(s.handle, *ep[0], *ep[1], k, f, ptr(q), len(q), ptr(record))
                elapsed = (time.perf_counter() - tick) * 1.0e3
                assert a == b and (a == -2 or (a >= 0 and np.array_equal(q[:a], p))), (
                    j,
                    a,
                    b,
                )
                d = dict(
                    zip(
                        "mask spin erode erode_spin graph total ops visited checks runs diagonals".split(),
                        record,
                    )
                )
                rows.append(
                    dict(
                        j=j,
                        name=name,
                        n=g.a.shape[0],
                        rep=i,
                        f=f,
                        k=k,
                        state=("limit" if a == -2 else "ok"),
                        elapsed=elapsed,
                        connected=int(a > 0),
                        **d
                    )
                )
        write(OUT / "stencil_profile.csv", rows)
        print("case", j, name, g.a.shape[0], len(rows), flush=True)
    summary = []
    for (n, f, k), batch in sorted(group(rows, "n", "f", "k").items()):
        a = dict(
            n=n,
            f=f,
            k=k,
            samples=len(batch),
            limited=sum(r["state"] == "limit" for r in batch),
        )
        a.update(
            {
                key: np.nanmean([r[key] for r in batch])
                for key in "mask spin erode erode_spin graph total ops visited checks runs diagonals".split()
            }
        )
        summary.append(a)
        print(
            n,
            f,
            k,
            *(
                round(a[key], 2)
                for key in "mask spin erode erode_spin graph total".split()
            ),
            flush=True
        )
    write(OUT / "tables/stencil_profile.csv", summary)


if __name__ == "__main__":
    profile()
