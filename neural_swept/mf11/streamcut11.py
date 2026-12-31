"""A low-memory, periodic necessary-condition test. No positive safety verdict."""

import ctypes as ct
import sys, json, os, time, math
from pathlib import Path
from collections import Counter
import numpy as np
from protocol import OUT, write, read, group, sha, atomic, parallel, partition
import fringe11 as fg
from solid11 import P, I, D, arr, ptr
from indoorproof11 import key, source
from ipa11 import grid, register
import orient11

S = json.loads(Path(__file__).with_suffix(".json").read_text())
lib = ct.CDLL(str(OUT / "streamcut11.so"))
fn = lib.streamcut11
fn.argtypes = [P, I, P, I, I, D, I, I, I, P, P, P]
fn.restype = I
dest = orient11.DEST.parent / "stream"


def labels(g, b, term, f, k):
    # Zero origin, no yaw offset, material strictly covers the reference point.
    if (
        g.discs
        or any(g.origin)
        or not fg.sh.Polygon(b).is_valid
        or not fg.interior(b, [0.0, 0.0])
    ):
        raise ValueError("only valid centred polygonal footprints and raster graphs")
    x = arr(b)
    m = np.ascontiguousarray(g.a, np.uint8)
    v = np.ascontiguousarray(term, np.int32)
    if v.ndim != 2 or v.shape[1] != 3 or not ((0 <= v[:, 0]) & (v[:, 0] < k)).all():
        raise ValueError("expected valid heading, row, column labels")
    s = np.zeros(4, np.int64)
    y = np.zeros(len(v), np.int32)
    start = time.perf_counter()
    good = fn(
        ptr(x), len(x), ptr(m), *m.shape, g.r, f, k, len(v), ptr(v), ptr(y), ptr(s)
    )
    if good != 1:
        raise RuntimeError(("stream proof unavailable", m.shape, f, k, good))
    return y, dict(
        margin=s[0],
        markers=s[1],
        runs=s[2],
        peak=s[3],
        seconds=time.perf_counter() - start,
    )


def map_poses(g, p, f, k):
    labels = []
    for pose in p:
        x, y = [math.floor(fg.Q(t) * f / fg.Q(g.r)) for t in pose[:2]]
        a = round(pose[2] * k / (2 * np.pi))
        if max(
            abs(fg.Q(pose[2]) * fg.unit * k - 4 * a * m) for m in (fg.PI2, fg.PI2 + 1)
        ) > 2 * fg.PI2 + fg.Q(fg.unit * k, 10**8):
            raise ValueError("uncertain terminal orientation")
        labels.append((a % k, y, x))
    return np.asarray(labels, np.int32)


def test():
    register()
    rows = []
    rng = np.random.default_rng(S["seed"])
    for j in range(48):
        name = ["slot126", "arm141", "rect"][j % 3]
        b = partition(name)[0]
        f, k = j % 5 + 1, [48, 64, 96, 128][j % 4]
        a = rng.random((48, 80)) >= rng.choice([0.0, 0.0, 0.001, 0.004])
        if j % 2:
            a[:, 40] = 0
        if j % 4 == 1:
            a[15:34, 40] = 1
        g = grid(a)
        z, inf = fg.sparse(g, b, f, k, 2000000)
        t = rng.integers(
            [0, 0, 0], [k, len(a) * f, a.shape[1] * f], (48, 3), dtype=np.int32
        )
        if len(z):
            u = z[rng.integers(0, len(z), 32)]
            t[:32] = u[:, :3]
            t[:32:2, 2] = u[::2, 3] - 1
        t[32:36] = [[w, f * 24, f * 16] for w in [0, k - 1, 1, k // 2]]
        t[36:38] = [t[0], t[32]]
        t[-1] = [0, -1, 50]
        x, r = labels(g, b, t, f, k)
        y = np.full(len(t), -1)
        for n, (v, h, w) in enumerate(t):
            jx = z[(z[:, 0] == v) & (z[:, 1] == h) & (z[:, 2] <= w) & (w < z[:, 3])]
            assert len(jx) <= 1
            if len(jx):
                y[n] = jx[0, 4]
        eq = lambda v: (v[None, :] == v[:, None]) & (v[:, None] >= 0)
        assert np.array_equal(eq(x), eq(y)) and r["runs"] == len(z)
        assert tuple(inf) == (r["margin"], r["markers"])
        rows.append(
            dict(
                j=j,
                profile=name,
                f=f,
                k=k,
                endpoints=len(t),
                components=len(set(x) - {-1}),
                linked=int(eq(x).sum()),
                **r,
            )
        )
    write(dest / "tests.csv", rows)
    print(
        "all-pairs consistency",
        len(rows),
        sum(r["runs"] for r in rows),
        sum(r["linked"] for r in rows),
        flush=True,
    )


def remaining():
    a = orient11.inputs()
    groups = group(read(orient11.folder / "all.csv"), "uid", "part")
    assert set(groups) == set(map(key, a))
    return [x for x in a if not any(int(v["positive"]) for v in groups[key(x)])]


def solve(job):
    task, j = job
    uid, part = key(task)
    file = dest / str(j) / (uid + "_" + part + ".csv")
    if file.exists():
        return read(file)[0]
    g, b, index = source(task["layout"], task["view"], task["name"])
    sc, t, ep = index[uid]
    p = sc[1][[0, -1]] if part == "window" else ep
    f, k = S["levels"][j]
    for q in p:
        assert fg.witness(g, b, q) is None
    t = map_poses(g, p, f, k)
    ids, meta = labels(g, b, t, f, k)
    exclusion = int(ids[0] != ids[1] or min(ids) < 0)
    r = dict(
        uid=uid,
        part=part,
        f=f,
        k=k,
        separated=exclusion,
        terminals=t.tolist(),
        labels=ids.tolist(),
        **meta,
    )
    if not j:
        assert int(task["runs"]) == r["runs"] and not exclusion
    write(file, [r])
    print(j, r, flush=True)
    return read(file)[0]


def run(j):
    tasks = remaining()
    jobs = [(x, j) for x in tasks]
    if jobs:
        write(
            dest / f"level_{j}.csv",
            parallel(solve, jobs, min(3, int(os.getenv("WORKERS", 2)))),
        )
    else:
        atomic(dest / f"level_{j}.csv", b"uid,part,separated\n")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "test":
            test()
        elif arg in ("0", "1"):
            run(int(arg))
        else:
            raise KeyError(arg)
