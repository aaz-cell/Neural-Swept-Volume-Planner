"""Offline trajectory lifting on an outer graph. No estimate is a certificate.
The optimiser can leave its initial cell chain. Every positive is re-certified
on the original continuous poses, including polygon and dynamics replays.
"""

import os, sys, ctypes as ct, io, time, hashlib, json
from collections import Counter
from pathlib import Path
import numpy as np
import osqp
from scipy import sparse as sp
from protocol import (
    OUT,
    SAFE,
    Grid,
    write,
    read,
    atomic,
    sha,
    partition,
    group,
    parallel,
    pin,
)
import fringe11
from bonn11 import data, make_grid, shapes, grid_hash, lock
from solid11 import Solid, P, I, D, ptr
from route11 import full_audit
from flow11 import limits
from front11 import profile
from reduce11 import shorten
from dyadic11 import verify

S = json.loads(Path(__file__).with_suffix(".json").read_text())
assert S["barrier"] == SAFE and S["target"] > SAFE
lib = ct.CDLL(str(OUT / "strand11.so"))
search = lib.strand11
search.restype = I
search.argtypes = [P, I, I, I, I, I, I, I, P, I, D, D, P]
dest = OUT / "strand"


def path(g, b, ends, f, k, z):
    a, d = np.asarray(ends, int)
    assert g.origin[2] == 0 and not g.discs
    assert (
        z.ndim == 2 and z.shape[1] == 5 and z.dtype == np.int32 and z.flags.c_contiguous
    )
    endpoints = np.c_[g.world(np.array([a, d])), np.zeros(2)]
    h = g.r / f
    radius = np.linalg.norm(b, axis=1).max()
    order = np.empty(1000000, np.int32)
    counts = np.zeros(2, np.int64)
    size = search(
        ptr(z),
        len(z),
        g.a.shape[0] * f,
        k,
        *(a * f + f // 2),
        *(d * f + f // 2),
        ptr(order),
        len(order),
        h,
        radius,
        ptr(counts)
    )
    stat = dict(nodes=int(counts[0]), edges=int(counts[1]), chain=size)
    if size < 0:
        raise ValueError(("corrupt component", size))
    if not size:
        return None, stat
    q = z[order[:size]].astype(float)
    alpha = np.unwrap(q[:, 0] * (2 * np.pi / k))
    y = (q[:, 1] + 0.5) * h
    l = np.maximum(q[:-1, 2], q[1:, 2]) * h
    u = np.minimum(q[:-1, 3], q[1:, 3]) * h
    # Pick points on the shared faces, biasing away from run ends. Each
    # linear segment is in the convex closure of a single run.
    if (
        (u < l).any()
        or (np.abs(np.diff(y)) > h + 1e-9).any()
        or (np.abs(np.diff(alpha)) > 2 * np.pi / k + 1e-10).any()
    ):
        raise ValueError("bad predecessor")
    pad = np.minimum(0.45 * (u - l), 0.055)
    x = np.empty(size + 1)
    x[0] = (a[1] + 0.5) * g.r
    x[-1] = (d[1] + 0.5) * g.r
    for i, (low, hi) in enumerate(zip(l + pad, u - pad)):
        x[i + 1] = min(max(x[i], low), hi)
    for i in range(size - 2, -1, -1):
        x[i + 1] = min(max(x[i + 2], l[i] + pad[i]), u[i] - pad[i])
    # Bounded Jacobi relaxation for horizontal smoothing.
    for _ in range(40):
        x[1:-1] = np.clip(
            0.25 * x[:-2] + 0.5 * x[1:-1] + 0.25 * x[2:], l + pad, u - pad
        )
    ym = np.r_[(a[0] + 0.5) * g.r, 0.5 * (y[1:] + y[:-1]), (d[0] + 0.5) * g.r]
    angle = np.r_[alpha[0], 0.5 * (alpha[1:] + alpha[:-1]), alpha[-1]]
    p = np.c_[np.c_[x, ym] + g.origin[:2], angle]
    p[[0, -1], :2] = endpoints[:, :2]
    return p, stat


def resample(p, r, scale):
    length = np.linalg.norm(np.diff(p, axis=0) * [1.0, 1.0, r], axis=1)
    u = np.r_[0.0, length.cumsum()]
    v = np.linspace(0, u[-1], max(2, int(np.ceil(u[-1] / scale)) + 1))
    out = np.column_stack([np.interp(v, u, row) for row in p.T])
    out[[0, -1]] = p[[0, -1]]
    return out


def contacts(s, p, fractions):
    probe = (1 - fractions[:, None]) * p[:-1, None] + fractions[:, None] * p[1:, None]
    return s.query(probe.reshape(-1, 3), cap=SAFE + S["active_distance"], k=6).reshape(
        len(p) - 1, len(fractions), 6, -1
    )


def step(s, p, q0, hits, fractions, goal, eta):
    # Linearise signed contacts along each affine SE(2) edge. The time
    # polynomial is the monotone rest-to-rest smoothstep on the same edge.
    # Rotation components are scaled by enclosing radius. Endpoints have
    # no variables. The bounded soft step is never an acceptance condition.
    n = len(p) - 2
    if n < 1:
        return p, 0, 0
    scale = np.array([1.0, 1.0, s.radius])
    j, r, i = np.nonzero(hits[:, :, :, 0] < SAFE + S["active_distance"])
    row = hits[j, r, i]
    m = len(row)
    if m == 0:
        return p, 0, 0
    gradient = row[:, [2, 3, 8]] / scale
    a = fractions[r]
    g = np.c_[gradient * (1 - a[:, None]), gradient * a[:, None]]
    idx = 3 * j[:, None] + np.arange(6)
    J = sp.csr_matrix(
        (g.ravel(), idx.ravel(), np.arange(m + 1) * 6), shape=(m, 3 * (n + 2))
    )[:, 3:-3].tocsc()
    eye = sp.eye(n * 3, format="csc")
    diff = sp.diags([1.0, -1.0], [-1, 0], shape=(n + 1, n), format="csc")
    R = sp.kron(diff.T @ diff, sp.eye(3), format="csc")
    H = sp.triu(eye * (1 + S["anchor"]) + S["smoothing"] * R, format="csc")
    # Small preference for a shorter and smoother trajectory while
    # preserving the geometry of the corridor. Anchor the seed, not zero.
    bias = scale * (S["anchor"] * (p - q0)[1:-1] - 0.18 * np.diff(p, n=2, axis=0))
    Q = sp.block_diag([H, eta * sp.eye(m)], format="csc")
    A = sp.bmat([[J, sp.eye(m)], [eye, None]], format="csc")
    gap = goal - row[:, 0]
    cap = S["max_step_m"]
    lower = np.r_[gap, np.full(3 * n, -cap)]
    upper = np.r_[np.full(m, np.inf), np.full(3 * n, cap)]
    opt = osqp.OSQP()
    opt.setup(
        P=Q,
        q=np.r_[bias.ravel(), np.zeros(m)],
        A=A,
        l=lower,
        u=upper,
        eps_abs=1.0e-6,
        eps_rel=2.0e-5,
        verbose=False,
        max_iter=1800,
    )
    ans = opt.solve(raise_error=False)
    if ans.info.status_val not in (1, 2, 7) or not np.isfinite(ans.x).all():
        return p, m, -1
    update = np.clip(ans.x[: 3 * n].reshape(n, 3), -cap, cap)
    candidate = p.copy()
    candidate[1:-1] += update / scale
    # Eliminating the lower bound on slacks is harmless: optimum for a
    # fixed z is [gap-Jz]_+. Finite OSQP steps are proposals only.
    return candidate, m, ans.info.iter


def verified(g, b, ep, p):
    c, t = profile(p)
    if not (limits(c, t)[0] == 1).all():
        return None, dict(status="dynamics")
    s = Solid(b, g, gate=2)
    code, _, bounds, _ = s.check(c, t, depth=18)
    record = dict(status="native", native=code, lower=bounds[0], upper=bounds[1])
    if code != 1 or bounds[0] < SAFE:
        return None, record
    cert = verify(g, b, c, t, limit=10000000)
    record.update(
        status="integer_" + cert["status"],
        pairs=cert["pairs"],
        intervals=cert["intervals"],
    )
    if cert["code"] != 1:
        return None, record
    why, row = full_audit(g, b, c, t, ep)
    record["status"] = "geos_" + why
    if why != "ok" or row["lower"] < SAFE:
        return None, record
    record.update(status="ok", geos=row["lower"], duration=float(t.sum()), n=len(t))
    return (c, t), record


def improve(g, b, ep, seed, spacing=0.055):
    s = Solid(b, g, gate=2)
    orig = resample(seed, s.radius, spacing)
    p = orig.copy()
    trace = []
    best = p
    bestcost = 1e20
    for i in range(S["iterations"] + 1):
        fractions = np.linspace(0, 1, 4 if i < 5 else 7)
        h = contacts(s, p, fractions)
        d = h[..., 0, 0]
        error = np.maximum(0.0, S["target"] - d)
        merit = error.max() + np.sqrt(np.mean(error**2))
        rec = dict(
            i=i, min=d.min(), defects=int((d < SAFE).sum()), merit=merit, knots=len(p)
        )
        trace.append(rec)
        if merit < bestcost:
            bestcost = merit
            best = p
        if d.min() >= SAFE:
            c, t = profile(p)
            code, _, bounds, _ = s.check(c, t, depth=17)
            rec.update(native=code, estimate=bounds[1])
            if code == 1:
                short, info = shorten(s, p, h=24, cap=10000.0)
                for trial in [short, p]:
                    pair, meta = verified(g, b, ep, trial)
                    if pair:
                        return meta, trace, dict(path=trial, c=pair[0], t=pair[1])
                    rec["rejected"] = meta["status"]
        if i == S["iterations"]:
            break
        goal = S["target"] + S["reserve"] * max(0.0, 1.0 - i / 6.0)
        p, m, it = step(s, p, orig, h, fractions, goal, 3000 if i < 5 else 20000.0)
        rec.update(rows=m, iter=it, goal=goal)
        if not m or it < 0:
            break
    return dict(status="candidate"), trace, dict(failed=best)


def unit():
    shapes()
    pin()
    rng = np.random.default_rng(S["seed"])
    rows = []
    for j in range(48):
        # Small corridors with varying gap centres. The robot at the two
        # endpoints is always the original full footprint.
        a = np.zeros((42, 62), bool)
        a[:, 30] = True
        y = int(rng.integers(15, 28))
        width = int(rng.integers(10, 19))
        a[y - width // 2 : y - width // 2 + width, 30] = False
        g = Grid(a, 0.06, (*rng.normal(size=2), 0.0)).setup()
        b = partition(("rect", "chisel11", "recess11")[j % 3])[0]
        f = 2
        k = 48
        z, diag = fringe11.sparse(g, b, f, k, 1000000)
        ends = np.array([[17, 13], [24, 49]])
        p, stat = path(g, b, ends, f, k, z)
        ep = np.c_[g.world(ends), np.zeros(2)]
        hypothesis = fringe11.classify(g, b, z, f, k, ep)
        assert (p is None) == (hypothesis == "separated")
        record = dict(j=j, seed=int(p is not None), success=0, width=width, **stat)
        if p is not None:
            v, trace, arr = improve(g, b, ep, p)
            record.update(
                success=int(v["status"] == "ok"),
                steps=len(trace) - 1,
                d0=trace[0]["min"],
            )
            if "c" in arr:
                assert record["success"] and min(g.distances(b, arr["path"])) >= SAFE
            else:
                assert not record["success"]
        rows.append(record)
    assert 0 < sum(x["success"] for x in rows) < len(rows)
    write(OUT / "strand_tests.csv", rows)
    print(Counter((r["seed"], r["success"]) for r in rows), flush=True)


def schedule(targets):
    assert lock()["tasks"] == S["inputs"]
    items = read(OUT / "bonn" / "tasks.csv")
    records = [x for x in items if x["uid"] in targets]
    assert len(records) == len(targets)
    return [
        (m, k, [a["uid"] for a in v])
        for (m, k), v in group(records, "map", "name").items()
    ]


def experiment(job):
    (key, name, uids), level = job
    f, k = S[level]
    sub = dest / level
    if all((sub / (u + ".csv")).exists() for u in uids):
        return [read(sub / (u + ".csv"))[0] for u in uids]
    shapes()
    g = make_grid(key)
    b = partition(name)[0]
    state = lock()
    assert (
        grid_hash(g) == state["grids"][key]
        and hashlib.sha256(b.tobytes()).hexdigest() == state["bodies"][name]
    )
    items, pairs = data(key, g, name)
    tic = time.perf_counter()
    z, diag = fringe11.sparse(g, b, f, k, 40000000)
    init = time.perf_counter() - tic
    for (m, sc), (task, _) in zip(items, pairs, strict=True):
        u = m["uid"]
        out = sub / (u + ".csv")
        if u not in uids or out.exists():
            continue
        ep = np.c_[g.world(task[1:3]), np.zeros(2)]
        tic = time.perf_counter()
        p, stat = path(g, b, task[1:3], f, k, z)
        search_s = time.perf_counter() - tic
        record = dict(
            uid=u,
            id=m["id"],
            map=key,
            name=name,
            level=level,
            f=f,
            k=k,
            runs=len(z),
            init_s=init,
            search_s=search_s,
            success=0,
            status="separated",
            **stat
        )
        if p is not None:
            v, trace, arr = improve(g, b, ep, p)
            if "c" in arr:
                record.update(
                    success=1,
                    coef_sha=hashlib.sha256(
                        arr["c"].tobytes() + arr["t"].tobytes()
                    ).hexdigest(),
                )
            record.update(
                steps=len(trace) - 1, d0=trace[0]["min"], last=trace[-1]["min"], **v
            )
            buf = io.BytesIO()
            np.savez_compressed(buf, seed=p, **arr)
            archive = sub / (u + ".npz")
            atomic(archive, buf.getvalue())
            record.update(
                archive=archive.name,
                sha=sha(archive),
                total_s=time.perf_counter() - tic,
            )
            write(sub / (u + ".steps.csv"), trace)
        print(
            u,
            level,
            record["status"],
            record.get("n"),
            record.get("steps"),
            round(record.get("last", 0.0), 5),
            round(record.get("total_s", 0.0), 2),
            flush=True,
        )
        write(out, [record])
    return [read(sub / (u + ".csv"))[0] for u in uids]


def batch(level):
    jobs = schedule(S["case_ids"])
    rows = [
        x
        for part in parallel(
            experiment, [(j, level) for j in jobs], min(4, int(os.getenv("WORKERS", 1)))
        )
        for x in part
    ]
    assert len(rows) == len(S["case_ids"])
    write(OUT / ("strand_" + level + ".csv"), rows)
    print(level, len(rows), Counter(x["status"] for x in rows), flush=True)


def replay():
    results = []
    rows = [
        r
        for level in ["first", "next"]
        if (OUT / ("strand_" + level + ".csv")).exists()
        for r in read(OUT / ("strand_" + level + ".csv"))
    ]
    assert rows
    pending = group(rows, "uid")
    shapes()
    for key, name, uids in schedule(S["case_ids"]):
        g = make_grid(key)
        b = partition(name)[0]
        items, pairs = data(key, g, name)
        for (m, _), (task, _) in zip(items, pairs, strict=True):
            u = m["uid"]
            if u not in uids:
                continue
            ep = np.c_[g.world(task[1:3]), np.zeros(2)]
            for r in pending.pop((u,)):
                if r["success"] != "1":
                    continue
                path = dest / r["level"] / r["archive"]
                assert r["status"] == "ok" and sha(path) == r["sha"]
                with np.load(path, allow_pickle=False) as obj:
                    c = obj["c"]
                    t = obj["t"]
                    p = obj["path"]
                assert (
                    hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
                    == r["coef_sha"]
                )
                sol, res = verified(g, b, ep, p)
                assert (
                    sol is not None
                    and np.array_equal(c, sol[0])
                    and np.array_equal(t, sol[1])
                )
                results.append(dict(uid=u, level=r["level"], hash=r["coef_sha"], **res))
    assert not pending
    write(dest / "replay.csv", results)
    print(
        "replays",
        len(results),
        "unique",
        len(set(r["uid"] for r in results)),
        flush=True,
    )


if __name__ == "__main__":
    for op in sys.argv[1:]:
        if op == "test":
            unit()
        elif op in ("first", "next"):
            batch(op)
        elif op == "replay":
            replay()
        else:
            raise ValueError(op)
