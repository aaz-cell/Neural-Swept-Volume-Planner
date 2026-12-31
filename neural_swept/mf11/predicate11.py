"""Independent Shapely/GEOS check of both MF10 schedules.

The normalized power coefficients, time/heading derivative bounds, unresolved
sets and maps are recomputed from the original inputs. This file must not
consult the optimizing kernel, its active contacts or its certificates.
"""

import collections
from threshold11 import T, HALF, HALVES, near, offsets
from protocol import *
from time import perf_counter

PAD = 1.0e-8
guard = 1.0e-10


def needs(g, b, poses, margin, stats):
    stats["polygons"] += len(poses)
    if not np.all(np.isfinite(poses)) or not np.all(np.isfinite(margin)):
        raise ValueError("nonfinite GEOS argument")
    return near(g, poses[:, None, :2] + offsets(b, poses[:, 2]), margin + guard)


def interval_cover(g, b, z, radius, depth, stats):
    calls = 0
    for level in range(depth + 1):
        mid = HALF @ z
        # A lower bound on all distances in each interval is the midpoint
        # clearance minus the largest weighted control-vector displacement.
        diff = z - mid[:, None]
        bound = np.max(
            np.linalg.norm(diff[:, :, :2], axis=2) + radius * np.abs(diff[:, :, 2]),
            axis=1,
        )
        calls += len(z)
        take = needs(g, b, mid, SAFE + PAD + bound, stats)
        stats["interval"] += len(z)
        if not take.any():
            return "ok"
        # A witness helps diagnostics. Lack of one never proves feasibility.
        if (
            level in (0, 3, 7, depth)
            and needs(g, b, mid[take], np.full(take.sum(), SAFE - 1.0e-7), stats).any()
        ):
            return "witness"
        if level == depth or calls > 30000:
            return "unresolved"
        z = (HALVES[:, None] @ z[None, take]).reshape(-1, 6, 3)
    raise AssertionError()


def veto(g, b, mid, take, stats):
    # Recheck every exact midpoint that the sufficient guard failed to
    # remove. The equality band is refused, with no claim of collision.
    if not stats.get("checked") or not take.any():
        return False
    stats["doubt"] += take.sum()
    return needs(g, b, mid[take], np.full(take.sum(), SAFE), stats).any()


def dense(g, b, c, t, z, radius, stats, grouped):
    dv = 5.0 * np.diff(z, axis=1) / t[:, None, None]
    reach = (np.linalg.norm(dv[:, :, :2], axis=2) + radius * np.abs(dv[:, :, 2])).max(
        1
    ) * t
    ix = np.arange(len(t))
    for n in (16, 64, 256, 1024):
        margin = SAFE + PAD + reach[ix] / (2 * n)
        stats["scheduled"] += len(ix) * n
        if grouped and n >= 64:
            # Certify whole contiguous groups of four midpoints in one call.
            # Revisit all members when the bound cannot remove a group.
            m = n // 4
            p = (basis(t[ix, None] * (np.arange(m) + 0.5) / m) @ c[ix]).reshape(-1, 3)
            p[:, :2] = g.local(p[:, :2])
            p[:, 2] -= g.origin[2]
            fail = needs(g, b, p, np.repeat(margin + 1.5 * reach[ix] / n, m), stats)
            i, j = np.nonzero(fail.reshape(len(ix), m))
            if not len(i):
                return "ok"
            times = t[ix[i], None] * (j[:, None] * 4 + np.arange(4) + 0.5) / n
            sub = (basis(times) @ c[ix[i]]).reshape(-1, 3)
            sub[:, :2] = g.local(sub[:, :2])
            sub[:, 2] -= g.origin[2]
            take = needs(g, b, sub, np.repeat(margin[i], 4), stats)
            if veto(g, b, sub, take, stats):
                return "unresolved"
            keep = np.zeros(len(ix), bool)
            keep[i[take.reshape(-1, 4).any(1)]] = True
            stats["dense_exact"] += len(sub)
        else:
            p = (basis(t[ix, None] * (np.arange(n) + 0.5) / n) @ c[ix]).reshape(-1, 3)
            p[:, :2] = g.local(p[:, :2])
            p[:, 2] -= g.origin[2]
            take = needs(g, b, p, np.repeat(margin, n), stats)
            if veto(g, b, p, take, stats):
                return "unresolved"
            keep = take.reshape(len(ix), n).any(1)
            stats["dense_exact"] += len(p)
        ix = ix[keep]
        if not len(ix):
            return "ok"
    return interval_cover(g, b, z[ix], radius, 14, stats)


def check(g, b, c, t, mode="direct"):
    stats = collections.Counter()
    if (
        c.shape != (len(t), 6, 3)
        or len(t) == 0
        or not np.isfinite(c).all()
        or not np.isfinite(t).all()
        or t.min() <= 0
    ):
        return "invalid", stats
    if mode == "checked":
        stats["checked"] = 1
    if mode not in ("direct", "grouped", "checked"):
        raise ValueError(mode)
    z = T @ (c * t[:, None, None] ** np.arange(6)[None, :, None])
    z[:, :, :2] = g.local(z[:, :, :2])
    z[:, :, 2] -= g.origin[2]
    radius = np.linalg.norm(b, axis=1).max()
    tic = perf_counter()
    status = interval_cover(g, b, z, radius, 11, stats)
    stats["interval_ms"] = 1.0e3 * (perf_counter() - tic)
    if status != "ok":
        return status, stats
    tic = perf_counter()
    status = dense(g, b, c, t, z, radius, stats, mode != "direct")
    stats["dense_ms"] = 1.0e3 * (perf_counter() - tic)
    return status, stats


def reference(g, b, c, t):
    status, lo, _, n = certify(g, b, c, t)
    if status == "ok":
        assert lo >= SAFE
        try:
            old.audit_grid(g, b, c, t)
        except AssertionError:
            return "unresolved"
    return status


def evaluate(g, name, c, t, meta, methods):
    b = partition(name)[0]
    results = []
    ref = None
    for method in methods:
        start = perf_counter()
        if method == "nearest":
            ref = code = reference(g, b, c, t)
            row = {}
        else:
            code, row = check(g, b, c, t, method)
        dt = 1000 * (perf_counter() - start)
        results.append(dict(meta, mode=method, ms=dt, code=code, **row))
    if ref is not None:
        for r in results:
            r.update(changed=int((ref == "ok") != (r["code"] == "ok")))
            if r["code"] == "ok" and ref != "ok":
                raise AssertionError(r)
    return results


MODES = ("nearest", "direct", "grouped")


def test(checked=False):
    modes = (*MODES, "checked") if checked else MODES
    rows = []
    rng = np.random.default_rng(117902)
    for i in range(360):
        mask = rng.random((19, 20)) < 0.03
        r = rng.choice([0.2, 0.4, 0.95])
        g = Grid(mask, r, [3.04, -3.11, rng.normal() * 2], i % 3 == 1).setup()
        name = ("rect", "L", "U", "long", "hook", "jackal")[i % 6]
        center = g.world(rng.uniform(4, 14, (1, 2)))[0]
        c = rng.normal(size=(1 + i % 5, 6, 3)) * 0.01
        c[:, 0, :2] += center
        c[:, 0, 2] += rng.normal() * 9
        t = rng.uniform(0.2, 1.4, len(c))
        rows.extend(evaluate(g, name, c, t, dict(i=i), modes))
    # Walls, arbitrary angles and entire cylinders. Exact contact remains
    # unresolved, not accepted as strict clearance.
    for j, dist in enumerate([0.08, 0.09, 0.090000001, 0.09001, 0.091, 0.099]):
        name = "rect"
        c = np.zeros((1, 6, 3))
        c[0, 0, :2] = [dist - partition(name)[0][:, 0].min(), 2.0]
        g = Grid(np.zeros((5, 5), bool), 1.0).setup()
        rows.extend(evaluate(g, name, c, np.ones(1), dict(i=360 + j), modes))
        if dist <= SAFE:
            assert all(z["code"] != "ok" for z in rows[-len(modes) :])
    print(collections.Counter((r["mode"], r["code"], r["changed"]) for r in rows))
    write(OUT / ("predicate_strict.csv" if checked else "predicate_tests.csv"), rows)


def bench():
    from clock11 import dataset

    pin()
    out = []
    tag = "batch_dev"
    accepted = group(
        [
            r
            for r in read(OUT / (tag + ".csv"))
            if int(r["success"]) and r["method"] == "gate"
        ],
        "archive",
    )
    rng = np.random.default_rng(117901)
    for i, g, items in dataset("dev"):
        lab = f"accepted_{i}.npz"
        if (lab,) not in accepted:
            continue
        with np.load(OUT / tag / lab, allow_pickle=False) as store:
            for r in accepted[(lab,)]:
                k = r["record"]
                c, t = store[k + "_c"], store[k + "_t"]
                assert (
                    r["coef_sha"]
                    == hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
                )
                meta = dict(uid=r["uid"], dataset=r["dataset"], name=r["name"])
                out += evaluate(g, r["name"], c, t, meta, rng.permutation(MODES))
    write(OUT / "predicate_dev.csv", out)
    for (m,), rows in group(out, "mode").items():
        print(
            m,
            len(rows),
            collections.Counter(v["code"] for v in rows),
            {
                k: round(np.mean([float(x.get(k, 0)) for x in rows]), 4)
                for k in [
                    "ms",
                    "interval_ms",
                    "dense_ms",
                    "polygons",
                    "scheduled",
                    "dense_exact",
                ]
            },
            flush=True,
        )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        if s == "test":
            test()
        elif s == "dev":
            bench()
        elif s == "checked":
            test(True)
        else:
            raise ValueError(s)
