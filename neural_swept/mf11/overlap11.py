"""Which duration failures actually require stops? Offline experiment only.

Overlap adjacent rest-to-rest ramps. In each interval combine at most two
cubic polynomials. Each corner has separate slack. Overlapping can leave the
old swept area, so certify anew before counting *any* success.
"""

from ramp11 import *
from lift11 import BINOM


def rise(t):
    # Seven phases with cruise, six without (beta strictly inside (0,1)).
    assert len(t) in (6, 7)
    return t[:3].sum()


def sum_profiles(p, arcs, offsets):
    # Origin of each time law is the preceding position, not the global origin.
    stamps = [0.0]
    boundaries = []
    for i, (_, t) in enumerate(arcs):
        end = stamps[-1] + np.cumsum(t)
        boundaries.append(np.r_[stamps[-1], end])
        if i < len(arcs) - 1:
            stamps.append(end[-1] - offsets[i])
    vec = np.sort(np.concatenate(boundaries))
    v = vec[np.r_[True, np.diff(vec) > 1e-9]]
    if abs(v[-1] - vec[-1]) > 0:
        v[-1] = vec[-1]
    w = v[:-1]
    t = np.diff(v)
    C = np.zeros((len(t), 6, 3))
    C[:, 0] = p[0]
    for i, ((c, dt), a) in enumerate(zip(arcs, boundaries)):
        z = np.searchsorted(a, w + t / 2.0, side="right") - 1
        C[z >= len(dt), 0] += p[i + 1] - p[i]
        keep = (z >= 0) & (z < len(dt))
        j = z[keep]
        d = w[keep] - a[j]
        shift = d[:, None, None] ** np.maximum(
            0, np.arange(6)[None, :] - np.arange(6)[:, None]
        )
        C[keep] += (BINOM * shift) @ c[j]
        C[keep, 0] -= p[i]
    return C, t


def adjust(p, beta, g, name):
    arcs = [ramps(p[i : i + 2], beta) for i in range(len(p) - 1)]
    offsets = []
    s = Solid(partition(name)[0], g, gate=1)
    attempts = 0
    for i, (a, b) in enumerate(zip(arcs, arcs[1:])):
        hi = min(rise(a[1]), rise(b[1]))
        best = 0.0
        for j in reversed(range(1, 9)):
            x = hi * (j / 8)
            c, t = sum_profiles(p[i : i + 3], [a, b], [x])
            attempts += 1
            if (limits(c, t)[0] == 1).all() and s.check(c, t, depth=14)[0] == 1:
                best = x
                break
        offsets.append(best)
    return (*sum_profiles(p, arcs, offsets), offsets, s.counts()["pairs"], attempts)


def evaluate(g, sc, p, beta):
    name, q, t0, o = sc
    tic = now()
    c1, t1, offsets, n, z = adjust(p, beta, g, name)
    b = ramps(p, beta)[1].sum()
    y = stretch(c1, t1, t0)
    r = dict(
        beta=beta,
        required_s=t1.sum(),
        initial_s=b,
        window_s=t0.sum(),
        no_stops=np.count_nonzero(offsets),
        corners=len(offsets),
        queries=n,
        tries=z,
        profile_ms=ms(tic),
    )
    assert abs(b - t1.sum() - sum(offsets)) < 1e-7
    if y is None:
        return dict(r, status="duration"), None
    c, t = y
    body = partition(name)[0]
    s = Solid(body, g, gate=1)
    status, w, bounds, _ = s.check(c, t)
    if status != 1:
        return dict(r, status="unresolved" if status < 0 else "witness"), None
    z, u = limits(c, t)
    if not (z == 1).all():
        return dict(r, status="limits"), None
    why, lo, *_ = threshold(g, body, c, t)
    if why != "ok":
        return dict(r, status="interval_" + why), None
    elapsed = ms(tic)
    now2 = now()
    why, info = audit(g, (name, q, t, o), c)
    if why != "ok":
        return dict(r, status="independent_" + why), None
    assert (
        min(lo, info["lower"], bounds[0]) >= 0.09 and abs(t.sum() - t0.sum()) < 1.0e-8
    )
    return (
        dict(
            r,
            status="proved",
            audit_ms=ms(now2),
            post_ms=elapsed,
            peak=u[:, 1].max(),
            length=info["length"],
            jerk=info["jerk"],
            lower=info["lower"],
        ),
        y,
    )


def check_overlap():
    rng = np.random.default_rng(114501)
    rows = []
    for j in range(120):
        p = np.cumsum(rng.normal(0, 1.0, (3 + j % 9, 3)), axis=0)
        arcs = [ramps(p[i : i + 2], 0.025) for i in range(len(p) - 1)]
        offsets = [
            min(rise(a[1]), rise(b[1])) * rng.uniform(0.01, 0.99)
            for a, b in zip(arcs, arcs[1:])
        ]
        c, t = sum_profiles(p, arcs, offsets)
        b = joints(c, t)
        err = max(
            np.max(abs(b[0, -1] - bc0(p)[3:])),
            np.max(abs(b[1, 0] - bc0(p)[:3])),
            np.max(abs(b[0, :-1] - b[1, 1:])),
        )
        assert err < 1.0e-7
        assert abs(t.sum() + sum(offsets) - sum(w[1].sum() for w in arcs)) < 1.0e-8
        # Independent evaluation at interior times.
        y = np.r_[0, t.cumsum()]
        moments = rng.uniform(0, t.sum(), 100)
        ix = np.searchsorted(y, moments) - 1
        pred = (basis(moments - y[ix])[:, None, :] @ c[ix])[:, 0]
        ref = np.zeros_like(pred) + p[0]
        start = 0.0
        for i, ((C, T), O) in enumerate(zip(arcs, offsets + [0])):
            limits_ = np.r_[0, T.cumsum()]
            w = np.clip(moments - start, 0, T.sum())
            ids = np.clip(np.searchsorted(limits_, w) - 1, 0, len(T) - 1)
            ref += (basis(w - limits_[ids])[:, None, :] @ C[ids])[:, 0] - p[i]
            start += T.sum() - O
        E = abs(pred - ref).max()
        assert E < 1.0e-8
        rows.append(dict(test=j, join=err, error=E))
    write(OUT / "overlap_tests.csv", rows)
    print("overlap unit test", max(v["error"] for v in rows), flush=True)


def study():
    groups = group([v for v in read(OUT / "span.csv") if int(v["code"]) > 1], "uid")
    rows = []
    for job in old.spec():
        if not any(u.startswith(f"{job[0]}.{job[1]}.") for u, in groups):
            continue
        g, tasks = load(job)
        for m, sc in tasks:
            uid = key(m)
            if (uid,) not in groups:
                continue
            for v in groups[uid,]:
                a = f"{uid}_{v['f']}"
                with np.load(OUT / "span" / (a + ".npz"), allow_pickle=False) as data:
                    p = data["path"]
                for beta in [0.25, 0.025]:
                    r, y = evaluate(g, sc, p, beta)
                    if y is not None:
                        buf = io.BytesIO()
                        np.savez_compressed(buf, c=y[0], t=y[1])
                        atomic(OUT / "overlap" / f"{a}_{beta}.npz", buf.getvalue())
                        r["archive"] = f"{a}_{beta}.npz"
                    rows.append(
                        dict(uid=uid, name=job[2], search_ms=v["ms"], level=v["f"], **r)
                    )
                    print(
                        uid,
                        v["f"],
                        beta,
                        r["status"],
                        round(r["required_s"], 3),
                        flush=True,
                    )
    write(OUT / "overlap.csv", rows)
    proven = {r["uid"] for r in rows if r["status"] == "proved"}
    assert not proven & {
        r["uid"] for r in read(OUT / "kin_bound_48_256.csv") if r["incompatible"] == "1"
    }
    print("proved within original time", len(proven))


if __name__ == "__main__":
    check_overlap()
    if "--study" in sys.argv:
        study()
