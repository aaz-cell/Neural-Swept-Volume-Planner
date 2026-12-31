"""Which contacts of a nominal proposal will be active one update later?
Hindsight labels are diagnostics. Online policies never see their values."""

from repair11 import *
from solid_data11 import samples
from synthetic11 import synth
from run11 import summary


def support_overlap(h, f, t):
    q = lambda x: x[:, SEG] + x[:, TIME] / t[x[:, SEG].astype(int)]
    return (h[:, ENTITY, None] == f[None, :, ENTITY]) & (
        abs(q(h)[:, None] - q(f)[None, :]) <= 0.45
    )


def optimize(s, q, t, c, method, limit=8, cap=35.0):
    conf = cfg("fast_base")
    v = collections.Counter()
    J = None
    for k in range(limit + 1):
        tic = now()
        state, w, _, _ = s.check(c, t)
        v["area_ms"] += ms(tic)
        v["area_checks"] += 1
        if state == 1:
            return c, "ok" if valid_dynamics(c, t) else "dynamics", v
        if k == limit:
            break
        tic = now()
        h = contacts(
            s, c, t, conf.band, conf.bins, conf.neighbors, conf.refine, conf.merge
        )
        if h[:, 0].min(initial=1.0) >= SAFE and w[ENTITY] != -10:
            h = np.vstack((h, w))
        v["events_ms"] += ms(tic)
        if not len(h):
            break
        if J is None:
            J = control(t)
        tic = now()
        G = adjoint(h, J, s.radius)
        b = conf.target - h[:, 0]
        r = np.repeat(np.minimum(0.22, 0.075 * np.minimum(t[:-1], t[1:]) ** 2), 3)
        v["offered"] += len(h)
        which = np.arange(len(b))
        if method == "viol":
            which = np.flatnonzero(b > 0)
        if method == "random":
            pick = np.random.default_rng(11751 + len(t) * 100 + k).uniform(size=len(h))
            which = np.flatnonzero((b > 0) | (pick < 0.5))
        if method == "diagonal":
            z0 = np.clip(G.T @ (np.maximum(0.0, b) / ((G * G).sum(1) + 0.002)), -r, r)
            which = np.flatnonzero((b > 0) | (G @ z0 < b + 0.001))
        if method in ("oracle", "dual", "anticipate"):
            begin = now()
            before = s.counts()["pairs"]
            z, dual, it = solve_qp(G, b, r, conf.reg, conf.sweeps)
            candidate = c + J @ (z.reshape(-1, 3) / [1.0, 1.0, s.radius])
            future = contacts(
                s,
                candidate,
                t,
                conf.target,
                conf.bins,
                conf.neighbors,
                conf.refine,
                conf.merge,
            )
            link = support_overlap(h, future, t)
            labels = link.any(axis=1)
            v["label_active"] += int(labels.sum())
            v["future"] += len(future)
            v["outside"] += int((~link.any(axis=0)).sum())
            v["forecast_only"] += int((labels & (b <= 0)).sum())
            if method == "oracle":
                which = np.flatnonzero((b > 0) | labels)
            elif method == "dual":
                # Cherish binding constraints, including those hit by the nonlinear step.
                which = np.flatnonzero((dual > 1e-7) | labels)
            else:
                # Optimistic cutting-plane counterfactual: transport exact future rows
                # into the original tangent model; no row generation time is hidden.
                if len(future):
                    A = adjoint(future, J, s.radius)
                    G = np.vstack((G, A))
                    b = np.r_[b, conf.target - future[:, 0] + A @ z]
                    which = np.arange(len(b))
            v["label_pairs"] += s.counts()["pairs"] - before
            v["label_ms"] += ms(begin)
        if not len(which):
            break
        z, dual, it = solve_qp(G[which], b[which], r, conf.reg, conf.sweeps)
        c = c + J @ (z.reshape(-1, 3) / [1.0, 1.0, s.radius])
        v["active"] += int((dual > 1e-7).sum())
        v["steps"] += 1
        v["constraints"] += len(which)
        v["qp_ms"] += ms(tic)
        if np.max(abs(z)) < 1e-9:
            break
    return c, "unresolved" if state < 0 else "witness", v


def solve(g, sc, method):
    start = now()
    name, q, t, o = sc
    s = Solid(partition(name)[0], g, o if g is None else None, gate=1)
    c = coeff(q, t)
    if s.query(q[[0, -1]], 0.1)[:, 0].min() < SAFE:
        reason = "endpoint"
        v = collections.Counter()
    else:
        c, reason, v = optimize(s, q, t, c, method)
    if reason == "ok" and g is None:
        ok, calls = points(sc, c)
        v["point_calls"] += calls
        if not ok:
            reason = "point_unresolved"
    info = s.counts()
    elapsed = ms(start)
    r = dict(
        success=int(reason == "ok"),
        ms=elapsed,
        reason=reason,
        audit_ms=0.0,
        wrong=0,
        queries=info["pairs"] + int(v["point_calls"]),
        **info,
        ideal_ms=elapsed - v["label_ms"],
        **{
            k: v[k]
            for k in "area_ms area_checks steps offered active constraints events_ms qp_ms label_ms label_pairs point_calls future outside label_active forecast_only".split()
        },
    )
    if r["success"]:
        tic = now()
        why, m = audit(g, sc, c)
        r.update(m, audit_ms=ms(tic))
        if why != "ok":
            r.update(
                success=0,
                wrong=int(why in ["independent", "witness"]),
                reason="audit_" + why,
            )
    return r


def run(tag, solid):
    pin()
    data = []
    if solid:
        tasks = samples("oracle", 900)
    else:

        def stream():
            for i in range(480):
                sc, m = synth("oracle", i)
                yield None, dict(uid=f"oracle.{i}", dataset=m["split"], map=i), sc

        tasks = stream()
    for g, m, sc in tasks:
        f = OUT / tag / (m["uid"] + ".csv")
        if not f.exists():
            a = []
            for method in np.random.default_rng(11071 + int(m["map"])).permutation(
                ["full", "viol", "random", "diagonal", "oracle", "dual", "anticipate"]
            ):
                r = solve(g, sc, method)
                a.append(
                    dict(
                        method=method,
                        uid=m["uid"],
                        dataset=m["dataset"],
                        name=sc[0],
                        map=m["map"],
                        **r,
                    )
                )
            write(f, a)
        data += read(f)
    write(OUT / (tag + ".csv"), data)
    for (k,), rows in group(data, "method").items():
        print(
            k,
            len(rows),
            sum(int(r["success"]) for r in rows),
            [
                round(sum(float(r[n]) for r in rows) / len(rows), 3)
                for n in [
                    "ideal_ms",
                    "ms",
                    "queries",
                    "constraints",
                    "offered",
                    "future",
                    "outside",
                    "forecast_only",
                ]
            ],
            flush=True,
        )


if __name__ == "__main__":
    for k in sys.argv[1:]:
        run("watch_" + k, k == "solid")
