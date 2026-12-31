"""Separate spatial from angular resolution on all finite-horizon tasks."""

import json, sys, time, ctypes as ct
from pathlib import Path
from functools import partial
from collections import Counter
import numpy as np
from protocol import OUT, pin, partition, Grid, read, write, group
from solid11 import ptr
from confirm11 import shapes
from pages11 import invoke
from phase11 import queries, fast
from guard11 import solve, audit
from bands_route11 import run
from front11 import profile, compact

S = json.loads(Path(__file__).with_suffix(".json").read_text())


def recipe(arm, usage):
    factor, levels = [int(s) for s in arm[1:].split("a")]
    native = queries(usage, [1], test=6, binding=fast)
    extra = queries(usage, [factor], test=6, binding=fast)

    def search(s, a, b, c, d, k, yaw, skip, p, n, cap, info):
        start = time.perf_counter()
        result = native(s, a, b, c, d, k, yaw, skip, p, n, cap, info)
        if k != 16 or result:
            return result
        usage["high"] = 1
        store = np.zeros(5)
        cost = cap - (time.perf_counter() - start)
        if cost <= 0:
            return -1
        code = extra(s, a, b, c, d, levels, yaw, skip, p, n, cost, ptr(store))
        base = np.ctypeslib.as_array(ct.cast(info, ct.POINTER(ct.c_double)), shape=(5,))
        base += store
        return code

    return search


def attempt(g, task, name, method, cap):
    return solve(g, task, name, "compact_" + method, cap, selector=recipe)


def test():
    from dyadic11 import verify

    pin()
    shapes()
    rng = np.random.default_rng(S["test_seed"])
    rows = []
    for j in range(80):
        name = ["recess11", "chisel11", "rect", "hook", "L"][j % 5]
        b = partition(name)[0]
        r = 0.145
        shape = (24, 54)
        a = np.zeros(shape, bool)
        # The barrier is an adversarial test of disconnected and very narrow openings.
        gap = int(rng.integers(3, 11))
        a[:, 27] = True
        a[7 : 7 + gap, 27] = False
        g = Grid(a, r, (*rng.normal(size=2), rng.uniform(-4.0, 4.0)))
        ends = ((7, 10), (15, 45))
        arm = S["control"][j % 4]
        usage = {}
        n, p, charges = invoke(g, b, ends, 16, recipe(arm, usage))
        x, k = [int(s) for s in arm[1:].split("a")]
        used = bool(usage.get("high"))
        assert usage["heading_count"] == (k if used else 16)
        assert usage["scale_used"] == (x if used else 1)
        ref, raw, v = invoke(
            g,
            b,
            ends,
            k if used else 16,
            queries({}, [x if used else 1], test=6, binding=fast),
        )
        assert ref >= 0 and n == ref and np.array_equal(raw, p)
        if n:
            p[:, 2] = np.unwrap(p[:, 2])
            c, t = profile(compact(p))
            assert verify(g, b, c, t, limit=10_000_000)["status"] == "ok"
        rows.append(
            dict(
                i=j,
                arm=arm,
                high=int(used),
                success=int(n > 0),
                gap=gap,
                expanded=int(charges[0]),
            )
        )
    assert all(any(x["high"] and x["arm"] == a for x in rows) for a in S["control"])
    assert any(not x["high"] and x["success"] for x in rows)
    write(OUT / "angular_tests.csv", rows)
    print(Counter((r["high"], r["success"]) for r in rows))


def inspect(split):
    tag = "angular_" + split + "_route"
    audit(tag)
    rows = [r for r in read(OUT / (tag + ".csv")) if r["front"] != "endpoint"]
    if any(r["reason"] == "timeout" for r in rows):
        raise ValueError("offline watchdog exceeded")
    matrix = []
    for (uid,), grp in sorted(group(rows, "uid").items()):
        state = {int(r.get("high") or 0) for r in grp}
        assert len(state) == 1
        if state == {0}:
            assert len({r.get("coef_sha") for r in grp}) == 1
        matrix.append(
            dict(
                uid=uid,
                map=grp[0]["map"],
                name=grp[0]["name"],
                high=state.pop(),
                **{r["method"]: int(r["success"]) for r in grp},
            )
        )
    print(
        Counter(tuple(x[k] for k in S["control"]) for x in matrix if x["high"]),
        flush=True,
    )
    write(OUT / "tables" / tag / "resolution.csv", matrix)


if __name__ == "__main__":
    for split in sys.argv[1:]:
        if split == "test":
            test()
        else:
            run(split, S, attempt, "angular")
            inspect(split)
