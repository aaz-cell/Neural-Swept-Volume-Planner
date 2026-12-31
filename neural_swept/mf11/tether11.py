"""Posterior evidence. Use refined over-approximations on both routes and
windows, restoring the original yaw lift and the exact endpoints of each splice.
"""

from pathlib import Path
from collections import Counter
import ctypes as ct, math, time, json, hashlib, io, os, sys
import numpy as np
import fringe11
from solid11 import P, I, D, ptr, Solid
from protocol import (
    OUT,
    SAFE,
    Grid,
    atomic,
    write,
    read,
    group,
    parallel,
    sha,
    partition,
)
from extension11 import inputs, identity, bundle
from strand11 import improve, path
from weave11 import correct
from front11 import profile
from reduce11 import shorten
from lift11 import lift
from closure11 import check

S = json.loads(Path(__file__).with_suffix(".json").read_text())
root = OUT / "tether"
solver = ct.CDLL(str(OUT / "tether11.so")).tether11
solver.argtypes = [P, I, I, I, P, P, I, D, D, I, P]
solver.restype = I


def chain(g, b, q, f, k, z):
    assert not g.origin[2] and not g.discs
    assert z.shape[1] == 5 and z.dtype == np.int32 and z.flags.c_contiguous
    bins = []
    for a in q:
        x, y = [
            math.floor((fringe11.Q(r) - fringe11.Q(o)) * f / fringe11.Q(g.r))
            for r, o in zip(a[:2], g.origin[:2])
        ]
        bins.extend([y, x, round(a[2] * k / (2 * np.pi))])
    bins = np.array(bins, np.int32)
    route = np.empty((1000000, 2), np.int32)
    counts = np.zeros(2, np.int64)
    h = g.r / f
    radius = np.linalg.norm(b, axis=1).max()
    n = solver(
        ptr(z),
        len(z),
        g.a.shape[0] * f,
        k,
        ptr(bins),
        ptr(route),
        len(route),
        h,
        radius,
        S["node_limit"],
        ptr(counts),
    )
    m = dict(chain=n, nodes=counts[0], edges=counts[1])
    if n < -2:
        raise ValueError(m)
    if n <= 0:
        return None, m
    indices, angles = route[:n][::-1].T
    cells = z[indices].astype(float)
    assert (angles % k == cells[:, 0]).all() and (abs(np.diff(angles)) <= 1).all()
    assert (abs(np.diff(cells[:, 1])) <= 1).all()
    # Intersections of neighbouring closed runs. The proposals can be
    # smoothed within them. Coordinates need not have been grid centres.
    low = np.maximum(cells[:-1, 2], cells[1:, 2]) * h + g.origin[0]
    high = np.minimum(cells[:-1, 3], cells[1:, 3]) * h + g.origin[0]
    assert (low <= high).all()
    padding = np.minimum(0.48 * (high - low), 0.065)
    low += padding
    high -= padding
    x = np.linspace(q[0, 0], q[-1, 0], n + 1)
    for i in range(n - 1):
        x[i + 1] = np.clip(x[i], low[i], high[i])
    for i in range(n - 2, -1, -1):
        x[i + 1] = np.clip(x[i + 2], low[i], high[i])
    for j in range(40):
        x[1:-1] = np.clip(0.25 * x[:-2] + 0.5 * x[1:-1] + 0.25 * x[2:], low, high)
    centres = np.c_[(cells[:, 1] + 0.5) * h + g.origin[1], angles * 2 * np.pi / k]
    seed = np.c_[x, np.vstack((q[0, 1:], 0.5 * (centres[:-1] + centres[1:]), q[1, 1:]))]
    assert np.array_equal(seed[[0, -1]], q)
    return seed, m


def test():
    rng = np.random.default_rng(S["seed"])
    samples = []
    b = partition("rect")[0]
    for j in range(48):
        a = np.zeros((42, 64), bool)
        if j % 4:
            a[:, 32] = True
            if j % 4 > 1:
                a[11:31, 32] = False
        g = Grid(a, 0.0625).setup()
        f, k = j % 3 + 1, 48
        q = np.array(
            [
                [1.0, 1.0, 0.0],
                [2.8, 1.4, 2 * np.pi * (j % 5 - 2) + rng.uniform(-0.4, 0.4)],
            ]
        )
        z, _ = fringe11.sparse(g, b, f, k, 1000000)
        status = fringe11.classify(g, b, z, f, k, q)
        p, info = chain(g, b, q, f, k, z)
        assert (p is None) == (status == "separated") == (j % 4 == 1)
        if p is not None:
            assert np.max(abs(np.diff(p[:, 2]))) <= 2 * np.pi / k + 1e-8
            a, stat = chain(g, b, q[::-1], f, k, z)
            assert a is not None and np.array_equal(a[[0, -1]], q[::-1])
        samples.append(dict(id=j, angle=q[1, 2], status=status, **info))
    write(root / "tests.csv", samples)
    print("lifts", len(samples), Counter(x["status"] for x in samples))


def inventory():
    assert identity()["tasks"] == S["lock"]
    rows = read(OUT / "extension.csv")
    assert len(rows) == len(group(rows, "uid", "part")) == 1516
    return rows


def name(x):
    return x["uid"] + "_" + x["part"]


def run(job):
    key, body, batch, j = job
    part = root / str(j)
    out = part / (key + "_" + body + ".csv")
    if out.exists():
        return read(out)
    f, k = S["levels"][j]
    g, b, items = inputs(key, body)
    ts = time.perf_counter()
    z, diag = fringe11.sparse(g, b, f, k, 150000000)
    build = time.perf_counter() - ts
    digest = hashlib.sha256(memoryview(z)).hexdigest()
    tasks = {m["uid"]: (sc, t, ep) for m, sc, t, ep in items}
    result = []
    for x in batch:
        uid = x["uid"]
        scope = x["part"]
        sc, t, ep = tasks[uid]
        q = ep if scope == "route" else sc[1][[0, -1]]
        code = fringe11.classify(g, b, z, f, k, q)
        rec = dict(
            uid=uid,
            map=key,
            name=body,
            part=scope,
            level=j,
            outer=code,
            init_s=build,
            f=f,
            k=k,
            runs=len(z),
            cover_sha=digest,
            margin=diag[0] / 2**26,
        )
        assert code != "fixed" or x["outcome"] == "fixed"
        if x["outcome"] == "constructed" and code != "undetermined":
            raise ValueError(("contradiction", x, rec))
        if code == "undetermined" and x["outcome"] == "undetermined":
            tic = time.perf_counter()
            if scope == "route":
                p, a = path(g, b, t[1:3], f, k, z)
            else:
                p, a = chain(g, b, q, f, k, z)
            rec.update(a, search_s=time.perf_counter() - tic)
            if p is not None:
                buf = io.BytesIO()
                np.savez_compressed(buf, seed=p, endpoints=q)
                fn = part / (name(x) + ".npz")
                atomic(fn, buf.getvalue())
                rec.update(proposal=fn.name, hash=sha(fn))
        result.append(rec)
    write(out, result)
    print(
        key,
        body,
        f,
        k,
        len(z),
        round(build, 3),
        Counter((x["part"], x["outer"]) for x in result),
        flush=True,
    )
    return read(out)


def cover(j):
    rows = inventory()
    jobs = [
        (k, b, a, j)
        for (k, b), a in group(rows, "map", "name").items()
        if any(x["outcome"] == "undetermined" for x in a)
    ]
    v = [
        x
        for part in parallel(run, jobs, min(4, int(os.getenv("WORKERS", 2))))
        for x in part
    ]
    write(OUT / ("tether_" + str(j) + ".csv"), v)
    table = {(x["uid"], x["part"]): x for x in v}
    print(
        Counter(
            (x["part"], table[x["uid"], x["part"]]["outer"])
            for x in rows
            if x["outcome"] == "undetermined"
        )
    )


if __name__ == "__main__":
    for op in sys.argv[1:]:
        if op == "test":
            test()
        elif op.isdigit():
            cover(int(op))
        else:
            raise ValueError(op)
