"""A posteriori refinement. Recover the true offending material point in
every failed polynomial piece; compare contact exchange with and without
inserting new degrees of freedom. Kept separate from fixed-time windows.
"""

from scipy.optimize import minimize
from strand11 import (
    np,
    OUT,
    Path,
    time,
    data,
    make_grid,
    schedule,
    shapes,
    partition,
    ptr,
    sha,
    read,
    write,
    group,
    atomic,
    parallel,
    profile,
    shorten,
    verify,
    verified,
    Counter,
    os,
    json,
    sys,
    hashlib,
    io,
    Grid,
    Solid,
    SAFE,
)
from strand11 import dest as strand

T = json.loads(Path(__file__).with_suffix(".json").read_text())
dest = OUT / "weave"


def expose(s, p):
    c, t = profile(p)
    _, _, _, v = s.check(c, t, depth=18, all_segments=True)
    at = np.flatnonzero(v != 1)
    u = []
    for j in at:
        code, h, *_ = s.check(c[j : j + 1], t[j : j + 1], depth=18)
        a = np.clip(h[9] / t[j], 0.0, 1.0)
        # The soft optimisation uses affine position on a chord. The
        # certificate reports elapsed time on the quintic time law.
        u.append(a**3 * (10.0 - 15.0 * a + 6.0 * a * a))
    return at, np.array(u)


def local_sites(p, at, u, bands, split):
    n = len(p)
    centres = np.zeros(n - 1, bool)
    centres[at] = True
    active = np.zeros(n, bool)
    for j in at:
        active[max(0, j - bands) : min(n, j + bands + 2)] = True
    active[0] = active[-1] = False
    edges = np.flatnonzero(active[:-1] | active[1:] | centres)
    # Resolve both endpoints (excluding boundary variables), all active
    # samples plus the real verifier's new witness.
    d = np.linalg.norm(np.diff(p, axis=0)[edges] * [1, 1, 0.5], axis=1)
    ns = np.minimum(100, np.maximum(4, np.ceil(d / 0.009))).astype(int)
    j = np.repeat(edges, ns + 1)
    t = np.concatenate([np.arange(m + 1) / m for m in ns])
    sites = np.unique(np.r_[j + t, at + u])
    knots = np.arange(n, dtype=float)
    if split:
        new = []
        for i in at:
            length = np.linalg.norm((p[i + 1] - p[i]) * [1, 1, 0.5])
            if length > T["cutoff"]:
                m = min(T["max_extra"] + 1, int(np.ceil(length / T["cutoff"])))
                new.extend(i + np.arange(1, m) / m)
        knots = np.sort(np.r_[knots, new])
    mid = np.interp(knots, np.arange(n), active.astype(float)) > 0
    points = np.column_stack([np.interp(knots, np.arange(n), v) for v in p.T])
    locs = np.clip(np.searchsorted(knots, sites, side="right") - 1, 0, len(knots) - 2)
    u = (sites - knots[locs]) / (knots[locs + 1] - knots[locs])
    return points, np.flatnonzero(mid), locs, u[:, None]


def objective(s, p, ids, j, u, target, anchor, v):
    scale = np.array([1.0, 1.0, s.radius])
    fresh = p.copy()
    x = v.reshape(-1, 3)
    fresh[ids] += x / scale
    pos = fresh[j] * (1 - u) + fresh[j + 1] * u
    h = s.query(pos, target + 1e-7, k=3)
    cost = np.minimum(h[..., 0] - target, 0.0)
    grad = (h[:, :, [2, 3, 8]] * cost[..., None]).sum(1) / scale
    val = float((cost * cost).sum())
    g = np.zeros_like(fresh)
    np.add.at(g, j, (1 - u) * grad)
    np.add.at(g, j + 1, u * grad)
    curv = np.diff(fresh, n=2, axis=0) * scale
    # Only free-variable derivatives affect the minimizer.
    val += anchor * (float(v @ v) + 0.25 * float((curv * curv).sum()))
    g[:-2] += 0.25 * anchor * curv
    g[1:-1] -= 0.5 * anchor * curv
    g[2:] += 0.25 * anchor * curv
    return 0.5 * val, (anchor * x + g[ids]).ravel()


def correct(g, b, ep, seed, insert):
    s = Solid(b, g, gate=2)
    p = seed.copy()
    trace = []
    for k in range(T["passes"] + 1):
        at, u = expose(s, p)
        record = dict(k=k, knots=len(p), offending=len(at))
        trace.append(record)
        if not len(at):
            short, info = shorten(s, p, h=24, cap=10000.0)
            for candidate in [short, p]:
                pair, rec = verified(g, b, ep, candidate)
                if pair:
                    return rec, trace, dict(path=candidate, c=pair[0], t=pair[1])
                record["verification"] = rec["status"]
            break
        if k >= T["passes"]:
            break
        p, ids, j, r = local_sites(p, at, u, T["halo"], insert)
        if not len(ids):
            break
        anchor = 1.0e-3 if k < 2 else 1.0e-5
        target = T["coarse_target"] if k < 2 else T["target"]
        ans = minimize(
            lambda v: objective(s, p, ids, j, r, target, anchor, v),
            np.zeros(len(ids) * 3),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-T["trust"], T["trust"])] * (3 * len(ids)),
            options=dict(maxiter=T["steps"], ftol=1e-16, gtol=1e-8, maxcor=15),
        )
        if not np.isfinite(ans.x).all():
            break
        p[ids] += ans.x.reshape(-1, 3) / [1.0, 1.0, s.radius]
        record.update(
            moved=len(ids),
            sites=len(j),
            nit=ans.nit,
            nfev=ans.nfev,
            objective=ans.fun,
            increment=np.max(np.abs(ans.x)),
            warn=int(not ans.success),
        )
    return dict(status="candidate"), trace, dict(failed=p)


def test():
    shapes()
    rng = np.random.default_rng(T["seed"])
    g = Grid(np.zeros((80, 96), bool), 0.05)
    g.a[36:46, 40:50] = True
    g.setup()
    b = partition("rect")[0]
    s = Solid(b, g, gate=2)
    p = np.array([[0.8, 1.5, 0.0], [2.21, 1.414, 0.065], [3.3, 1.5, 0.0]])
    at, u = expose(s, p)
    assert len(at)
    rows = []
    for arm in T["methods"]:
        fresh, ids, j, f = local_sites(p, at, u, 2, arm == "insert")
        z = rng.normal(0, 0.001, len(ids) * 3)
        fun = lambda x: objective(s, fresh, ids, j, f, T["target"], 1.0e-4, x)
        val, d = fun(z)
        for _ in range(24):
            v = rng.normal(size=len(z))
            v /= np.linalg.norm(v)
            fd = (fun(z + 1.0e-7 * v)[0] - fun(z - 1.0e-7 * v)[0]) / 2.0e-7
            rows.append(dict(method=arm, fd=fd, gradient=v @ d, error=abs(fd - v @ d)))
        rec, tr, arr = correct(g, b, p[[0, -1]], p, arm == "insert")
        assert rec["status"] == "ok" and len(tr) > 1 and "t" in arr
        assert np.array_equal(arr["path"][[0, -1]], p[[0, -1]])
    write(OUT / "weave_tests.csv", rows)
    print("derivative", len(rows), max(r["error"] for r in rows), flush=True)
    assert max(r["error"] for r in rows) < 1e-6


def failures():
    return [
        x
        for level in ("first", "next")
        for x in read(OUT / ("strand_" + level + ".csv"))
        if x["status"] == "candidate"
    ]


def examine(job):
    key, name, uids = job
    shapes()
    g = make_grid(key)
    b = partition(name)[0]
    seeds = group(failures(), "uid")
    rows = []
    items, pairs = data(key, g, name)
    for (m, _), (task, _) in zip(items, pairs, strict=True):
        uid = m["uid"]
        if uid not in uids:
            continue
        ep = np.c_[g.world(task[1:3]), np.zeros(2)]
        for r in seeds[uid,]:
            source = strand / r["level"] / r["archive"]
            assert sha(source) == r["sha"]
            with np.load(source, allow_pickle=False) as datafile:
                p = datafile["failed"]
            for method in T["methods"]:
                sub = dest / r["level"] / method
                saved = sub / (uid + ".csv")
                if saved.is_file():
                    rows += read(saved)
                    continue
                start = time.perf_counter()
                meta, trace, arr = correct(g, b, ep, p, method == "insert")
                duration = time.perf_counter() - start
                record = dict(
                    uid=uid,
                    map=key,
                    name=name,
                    level=r["level"],
                    seed_sha=r["sha"],
                    method=method,
                    total_s=duration,
                    initial=len(p),
                    knots=trace[-1]["knots"],
                    steps=len(trace) - 1,
                    offending=trace[-1]["offending"],
                    success=int("c" in arr),
                    **meta
                )
                if "c" in arr:
                    record.update(
                        coef_sha=hashlib.sha256(
                            arr["c"].tobytes() + arr["t"].tobytes()
                        ).hexdigest()
                    )
                buf = io.BytesIO()
                np.savez_compressed(buf, **arr)
                archive = sub / (uid + ".npz")
                atomic(archive, buf.getvalue())
                record.update(archive=archive.name, sha=sha(archive))
                print(
                    uid,
                    r["level"],
                    method,
                    record["status"],
                    record["steps"],
                    record["offending"],
                    round(duration, 2),
                    flush=True,
                )
                write(sub / (uid + ".steps.csv"), trace)
                write(saved, [record])
                rows += read(saved)
    return rows


def run():
    tasks = schedule({r["uid"] for r in failures()})
    rows = [
        x
        for part in parallel(examine, tasks, min(4, int(os.getenv("WORKERS", 1))))
        for x in part
    ]
    assert len(rows) == len(failures()) * len(T["methods"])
    write(OUT / "weave.csv", rows)
    print(Counter((r["level"], r["method"], r["status"]) for r in rows))


if __name__ == "__main__":
    for op in sys.argv[1:]:
        if op == "test":
            test()
        elif op == "run":
            run()
        else:
            raise ValueError(op)
