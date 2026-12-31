"""Exact lazy labels on the existing fine-cell angular graph.

This is an independent full replan. It cannot replace a result of a timed
first-window repair in any of the historical score tables.
"""

from pathlib import Path
import json, sys, time, ctypes as ct
from collections import Counter
import numpy as np
from protocol import OUT, Grid, partition, pin, read, group, write
from solid11 import Solid, ptr
from confirm11 import shapes
from traverse11 import evaluate, choose, iterator, paired11, audit_route, travel
from subcover_trial11 import report

P = json.loads(Path(__file__).with_suffix(".json").read_text())
lib = ct.CDLL(str(OUT / "pages11.so"))
native = lib.pages11
native.argtypes = travel.argtypes + [ct.c_uint64, ct.c_void_p]
native.restype = ct.c_int
DENSE = choose(2)
LIMIT = 650000000


def paged(calls, capacity=LIMIT):
    def query(s, a, b, c, d, k, yaw, skip, p, n, cap, info):
        counts = np.zeros(2)
        code = native(s, a, b, c, d, k, yaw, 2, p, n, cap, info, capacity, ptr(counts))
        calls.update(
            {
                "labels": int(counts[0]),
                "directory": int(counts[1]),
                "k": k,
                "code": int(code),
            }
        )
        return code

    return query


def invoke(g, body, ep, k, engine, watch=8.0, limit=65536):
    s = Solid(body, g, gate=2)
    mem = np.empty((limit, 3))
    info = np.zeros(5)
    n = engine(
        s.handle,
        *ep[0],
        *ep[1],
        k,
        g.origin[-1],
        0,
        ptr(mem),
        len(mem),
        watch,
        ptr(info)
    )
    return n, mem[: max(n, 0)].copy(), info


def tests():
    shapes()
    pin()
    rng = np.random.default_rng(P["test_seed"])
    cases = []
    for j in range(256):
        h, w = map(int, rng.integers(22, 99, size=2))
        pitch = float(rng.choice([0.05, 0.08, 0.13, 0.2]))
        body = partition(
            ["rect", "chisel11", "recess11", "U", "circle", "long", "L"][j % 7]
        )[0]
        k = [1, 4, 8, 16][j % 4]
        r = max(3, int(np.ceil((0.095 + np.linalg.norm(body, axis=1).max()) / pitch)))
        h = max(h, 2 * r + 1)
        w = max(w, 2 * r + 18)
        obs = rng.random((h, w)) < rng.uniform(0, 0.03)
        ep = ((r, r), (h - 1 - r, w - 1 - r))
        for y, x in ep:
            obs[max(y - r, 0) : y + r + 1, max(0, x - r) : x + r + 1] = False
        g = Grid(obs, pitch, [0.4, -2.4, j * 0.04])
        state = {}
        a, u, q = invoke(g, body, ep, k, DENSE)
        b, v, z = invoke(g, body, ep, k, paged(state))
        if a < 0 or a != b or not np.array_equal(u, v) or not np.array_equal(q, z):
            raise ValueError(("paged discrepancy", j, a, b, q, z))
        assert 0 < state["labels"] <= LIMIT
        calls = {}
        assert invoke(g, body, ep, k, paged(calls, 1))[0] == -2
        assert invoke(g, body, ep, k, paged(calls), watch=0.0)[0] == -1
        if a > 2:
            assert invoke(g, body, ep, k, paged(calls), limit=2)[0] == -2
        cases.append(
            dict(
                id=j,
                h=h,
                w=w,
                levels=k,
                code=a,
                expanded=q[0],
                words=q[4],
                dense_elements=h * w * k,
                bytes_used=state["labels"],
            )
        )
    g = Grid(np.zeros((2000, 2000), bool), 0.05)
    ep = ((1200, 1200), (1208, 1220))
    body = partition("rect")[0]
    assert invoke(g, body, ep, 16, DENSE)[0] == -2
    calls = {}
    a, u, _ = invoke(g, body, ep, 16, paged(calls))
    assert a > 2 and np.max(abs(u[[0, -1], :2] - g.world(ep[::-1]))) < 1.0e-10
    assert 0 < calls["labels"] < LIMIT
    write(OUT / "pages_tests.csv", cases)
    print(
        len(cases),
        "exact path comparisons, paths",
        sum(int(v["code"] > 0) for v in cases),
        "wide grid",
        a,
        calls,
        flush=True,
    )


def measure(g, task, name, kind, cap):
    tick = time.perf_counter()
    events = {}
    chooser = DENSE if kind == "hybrid" else paged(events)
    r, p = evaluate(g, task, name, "hybrid", cap, fine_search=chooser)
    if events:
        r.update(
            label_bytes=events["labels"],
            directory_bytes=events["directory"],
            last_k=events["k"],
        )
    elapsed = (time.perf_counter() - tick) * 1000
    r.update(ms=elapsed, over=max(elapsed - cap, 0.0))
    if elapsed > cap:
        r.update(reason="timeout", success=0)
        return r, None
    return r, p


def cohort(split):
    if split == "bonn":
        from bonn11 import stream

        return stream(True)
    if split == "rosplus":
        from transfer11 import source

        return source(True)
    if split == "ros2":
        return iterator(split)
    raise KeyError(split)


def agreement(tag):
    rows = read(OUT / (tag + ".csv"))
    exact = []
    for (uid,), part in group(rows, "uid").items():
        a, b = [next(x for x in part if x["method"] == k) for k in P["methods"]]
        if a["front"] == "endpoint":
            continue
        if {a["reason"], b["reason"]}.isdisjoint({"limit", "timeout"}):
            assert a["reason"] == b["reason"] and a.get("coef_sha") == b.get("coef_sha")
            for k in [
                "expanded",
                "graph_edges",
                "queries",
                "stencils",
                "cells_tested",
                "words",
            ]:
                assert a.get(k) == b.get(k), (uid, k, a.get(k), b.get(k))
        exact.append(
            dict(
                uid=uid,
                map=b["map"],
                shape=b["name"],
                dense=a["reason"],
                sparse=b["reason"],
                sparse_bytes=b.get("label_bytes"),
                directory=b.get("directory_bytes"),
                levels=b.get("last_k"),
                expanded=b.get("expanded"),
                same=int(b["success"] == "1" and a["coef_sha"] == b["coef_sha"]),
            )
        )
    write(OUT / "tables" / tag / "states.csv", exact)
    print(
        tag,
        len(exact),
        "by status",
        Counter((r["dense"], r["sparse"]) for r in exact),
        "peak label bytes",
        max(float(r["sparse_bytes"] or 0) for r in exact),
        flush=True,
    )


def compare(split):
    n = P["counts"][split]
    name = "pages_" + split + "_route"
    paired11.compare(
        name,
        split,
        True,
        P["methods"],
        P["ceiling_ms"],
        P["seed"],
        measure,
        audit_route,
        stamp=P,
        source=lambda: cohort(split),
        population=n,
    )
    agreement(name)
    report(name, P["contrast"])


if __name__ == "__main__":
    for op in sys.argv[1:]:
        if op == "test":
            tests()
        else:
            compare(op)
