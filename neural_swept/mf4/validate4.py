"""Independent GEOS, cache, multiple minima and final trajectory checks."""

from study4 import *


def reference():
    a = data(3)
    rng = np.random.default_rng(623)
    z = np.load(R4 / "search.npz")["z"]
    X = a["x"]
    worst = np.argsort(abs(z[8, :, 0] - a["d"]))[-60:]
    result = []
    for i, name in enumerate(NAMES):
        ii = np.flatnonzero(a["info"][:, 1] == i)
        ix = np.unique(
            np.r_[rng.choice(ii, 120, replace=False), np.intersect1d(ii, worst)]
        )
        P = sh.Polygon(partition(name)[0])
        sh.prepare(P)
        # Uniform grid independent of optimizer followed by no local minimizer.
        for chunk in np.array_split(ix, 6):
            x = X[chunk]
            T = x[:, 19, None] + (x[:, 20] - x[:, 19])[:, None] * np.linspace(
                0, 1, 2049
            )
            p = basis(T) @ x[:, :18].reshape(-1, 6, 3)
            dx, dy = (x[:, None, 21:23] - p[:, :, :2]).transpose(2, 0, 1)
            co = np.cos(p[:, :, 2])
            sn = np.sin(p[:, :, 2])
            u = sh.points(dx * co + dy * sn, dy * co - dx * sn)
            D = sh.distance(P.boundary, u) * np.where(sh.contains(P, u), -1, 1)
            imin = D.argmin(1)
            hi = D.min(1)
            lo = hi - z[0, chunk, 13] * (x[:, 20] - x[:, 19]) / 4096 - 1e-8
            assert (z[0, chunk, 0] >= lo - 1e-8).all() and (
                z[0, chunk, 0] - z[0, chunk, 9] <= hi + 1e-8
            ).all()
            for j, k in enumerate(chunk):
                result.append(
                    dict(
                        index=int(k),
                        name=name,
                        hi=hi[j],
                        lo=lo[j],
                        time=imin[j] / 2048,
                        ref=z[0, k, 0],
                        net=z[8, k, 0],
                        n_min=int(
                            np.sum((D[j, 1:-1] < D[j, :-2]) & (D[j, 1:-1] <= D[j, 2:]))
                        ),
                    )
                )
    save("geos", result)


def replay(job):
    key, tag, id = job
    d = json.loads((R4 / tag / (id + ".json")).read_text())
    name, t, o = d["name"], np.array(d["t"]), np.array(d["o"])
    checked = 0
    worst = 0.0
    for r in d["rows"]:
        if not r["success"]:
            continue
        c = np.asarray(d["tr"][r["key"]]["coeff"])
        # Rebuild all exterior gate receipts from serialized coefficients, no cache.
        v = gate(name, c, t, o)
        assert abs(v[:, 1].min() - r["lower"]) < 1e-9 and (v[:, 1] > 0).all()
        if tag == "strict":
            assert v[:, 1].min() >= 0.09
        checked += 1
        worst = max(worst, r["join"])
    return key, dict(id=id, tag=tag, checked=checked, worst=worst)


def evidence():
    name, q, t, o = scene(inputs()[0])
    c, J, _ = spline(t, bc0(q), q[1:-1])
    a, log = events(name, c, t, o, 8, log=True)

    def fmt(row, cols):
        return dict(zip(cols.split(), row))

    save(
        "windows",
        [fmt(v, "obstacle region start end lb depth level segment") for v in log],
    )
    queries = []
    for r, g in zip(a, jacobian(a, J)):
        row = fmt(
            r,
            "obstacle region start end lb mask depth time distance wx wy gx gy px py yaw calls iterations u0 sigmaD sigmaT fallback segment",
        )
        row.update(
            absolute=sum(t[: int(r[22])]) + r[7],
            violation=max(0, 0.09 - r[8]),
            status="numerical",
            gradient=g.tolist(),
        )
        queries.append(row)
    save("contacts", queries)
    # Two crossings with opposite motion; flat pause; crossing +/- pi using continuous yaw.
    cf = np.zeros((1, 6, 3))
    cf[0, :3, 0] = [1, -8, 8]
    rows = events("rect", cf, np.ones(1), np.array([[0.0, 0.27]]), 10)
    assert len(rows) >= 2 and np.ptp(rows[:, 7]) > 0.3
    cf[:] = 0
    a = events("rect", cf, np.ones(1), np.array([[0.0, 0.34]]), 8)
    assert len(a) and np.isfinite(a).all()
    # Directly measure influence on full and clamped splines in physical coordinates.
    q = np.c_[np.arange(11) * 0.5, np.zeros(11), np.zeros(11)]
    t = np.ones(10)
    c, _, _ = spline(t, bc0(q), q[1:-1])
    q[4, 1] += 0.05
    full = spline(t, bc0(q), q[1:-1])[0]
    local = c.copy()
    local[3:6] = spline(t[3:6], np.vstack([pva(c[3], 0), pva(c[5], 1)]), q[4:6])[0]
    v = basis(np.linspace(0, 1, 201))
    outside = np.r_[0:3, 6:10]
    dev = [
        float(np.linalg.norm(v @ (u - c)[outside, :, :2], axis=2).max())
        for u in [full, local]
    ]
    assert dev[0] > 0 and dev[1] == 0
    np.savez(R4 / "locality.npz", c=c, full=full, local=local)
    print("outer point deviations m", dev)


if __name__ == "__main__":
    evidence()
    reference()
    for n in NAMES:
        world(n)
    checks = [
        (tag + "_" + f.stem, tag, f.stem)
        for tag in ["last", "strict"]
        for f in sorted((R4 / tag).glob("*.json"))
    ]
    result = repeat("replay", checks, replay, 16)
    save("replay", result)
    print("replayed", sum(r["checked"] for r in result))
