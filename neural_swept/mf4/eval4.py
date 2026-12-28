from time_net import *

search = ct.CDLL(str(R4 / "search.so"))
search.weights4.argtypes = [ct.c_char_p]
search.weights4.restype = ptr
search.bench4.argtypes = [ptr, ct.c_int, arr, ct.c_int, ptr, ptr, arr]
search.bench4.restype = None
nets = {k: search.weights4(bytes(M4 / (k + ".txt"))) for k in "BD"}
assert all(nets.values())


def bench(name, x, k):
    z = np.empty((len(x), 14))
    search.bench4(
        world(name), len(z), x, int(k), nets["D" if k == 9 else "B"], model, z
    )
    return z


def dist(a, key):
    return {
        key + s: v
        for s, v in zip(
            ["", "_std", "_max", "_median", "_p90", "_p95", "_p99"],
            [a.mean(), a.std(), a.max(), *np.percentile(a, [50, 90, 95, 99])],
        )
    }


def run():
    a = data(3)
    x = a["x"]
    n = len(x)
    info = a["info"]
    ref = a["d"]
    tt = a["u"]
    span = x[:, 20] - x[:, 19]
    assert a["ok"].all()
    rng = np.random.default_rng(4)
    z = np.empty((12, n, 14))
    raw = []
    speeds = []
    geom = np.empty((n, 17))
    coords = np.empty((n, 2))
    preds = {}
    for i, name in enumerate(NAMES):
        ix = info[:, 1] == i
        b = x[ix].copy()
        for k in rng.permutation(12):
            bench(name, b[:5], k)
            z[k, ix] = bench(name, b, k)
            for batch in [1, 64]:
                for rep in range(12):
                    j = rng.integers(0, len(b) - batch)
                    q = b[j : j + batch]
                    t = perf_counter()
                    bench(name, q, k)
                    speeds.append(
                        dict(
                            method="T" + str(k),
                            shape=name,
                            batch=batch,
                            rep=rep,
                            us_per_row=(perf_counter() - t) * 1e6 / batch,
                        )
                    )
        t = b[:, 19] + (b[:, 20] - b[:, 19]) * tt[ix]
        q = np.einsum(
            "ij,ijk->ik", np.vander(t, 6, increasing=True), b[:, :18].reshape(-1, 6, 3)
        )
        dx, dy = (b[:, 21:23] - q[:, :2]).T
        co, sn = np.cos(q[:, 2]), np.sin(q[:, 2])
        u = np.c_[co * dx + sn * dy, -sn * dx + co * dy]
        coords[ix] = u
        g = np.empty((len(u), 17))
        core.geom4(world(name), len(u), u, g)
        geom[ix] = g
        P = sh.Polygon(partition(name)[0])
        pts = sh.points(u)
        truth = sh.distance(P.boundary, pts) * np.where(sh.contains(P, pts), -1, 1)
        assert np.max(abs(truth - ref[ix])) < 1e-7
    for k, v in enumerate(z):
        d = v[:, 0]
        risk = ref <= 0.09
        raw.append(
            dict(
                method="T" + str(k),
                n=n,
                **dist(v[:, 12], "us"),
                **dist(abs(d - ref) * 1000, "err_mm"),
                **dist(abs(v[:, 1] - tt) * span * 1000, "time_ms"),
                calls=v[:, 6].mean(),
                iterations=v[:, 7].mean(),
                fallback=v[:, 8].mean(),
                feature=v[:, 10].mean(),
                net=v[:, 11].mean(),
                danger=int(sum(risk)),
                miss=int(sum(risk & (d > 0.09))),
                collision_miss=int(sum((ref <= 0) & (d > 0))),
                over=np.mean((d - ref)[risk] > 1e-6),
                uncertified=int(sum(v[:, 9] > 0.0005)),
                raw_mae=np.mean(abs(v[:, 2] - ref)) * 1000 if k >= 6 else None
            )
        )
        print(
            k,
            *[
                round(raw[-1][s], 4)
                for s in [
                    "us",
                    "err_mm",
                    "time_ms",
                    "calls",
                    "miss",
                    "collision_miss",
                    "uncertified",
                ]
            ],
            flush=True
        )
    assert np.all(z[[5, 9, 11], :, 0] - ref <= z[[5, 9, 11], :, 9] + 1e-7)
    save("times", raw)
    save("bridge", speeds)
    mrows = []
    s, curve, y, u, tie = tensor(3)
    for key in "ABCDE":
        m = net(key)
        m.load_state_dict(torch.load(M4 / (key + ".pt"), weights_only=True))
        m.eval()
        with torch.no_grad():
            d, t, sd, st, _ = predict(m, s, key)
        sd = sd.numpy()
        st = st.numpy()
        mult = np.loadtxt(M4 / (key + ".txt"))[-2:]
        t = t.numpy()
        d = d.numpy()
        preds[key] = np.c_[t, d, sd, st]
        if key == "B":
            np.testing.assert_allclose(t[:, 0], z[7, :, 1], atol=2e-5)
            np.testing.assert_allclose(d, z[7, :, 2], atol=2e-6)
        for count in range(1, t.shape[1] + 1):
            h = t[:, :count]
            values = np.empty_like(h, dtype=float)
            for i, name in enumerate(NAMES):
                ix = info[:, 1] == i
                for j in range(count):
                    b = x[ix].copy()
                    b[:, 19] += span[ix] * h[ix, j]
                    b[:, 20] = b[:, 19]
                    values[ix, j] = bench(name, b, 1)[:, 0]
            error = values.min(1) - ref
            for label, mask in [
                ("all", np.ones(n, bool)),
                ("unseen", info[:, 1] >= 6),
                ("ambiguous", a["tied"]),
                ("endpoint", (tt == 0) | (tt == 1)),
            ]:
                if not mask.any():
                    continue
                delta = np.abs(h - tt[:, None]).min(1)
                mrows.append(
                    dict(
                        model=key + str(count),
                        subset=label,
                        n=int(mask.sum()),
                        **dist(delta[mask] * span[mask] * 1000, "time_ms"),
                        **dist(error[mask] * 1000, "induced_mm"),
                        **dist(abs(d - ref)[mask] * 1000, "distance_mm"),
                        cov_d=np.mean(
                            (abs(d - ref) <= mult[0] * sd.clip(0.0001))[mask]
                        ),
                        cov_t=np.mean(
                            (abs(t[:, 0] - tt) <= mult[1] * st.clip(0.001))[mask]
                        )
                    )
                )
    save("models", mrows)
    rows = []
    for j in range(5):
        g = geom[:, j * 3 + 1 : j * 3 + 3]
        mag = np.linalg.norm(g, axis=1)
        angle = np.degrees(
            np.arccos(np.clip((g * geom[:, 13:15]).sum(1) / mag.clip(1e-8), -1, 1))
        )
        for label, mask in [
            ("all", np.ones(n, bool)),
            ("deep", ref < -0.05),
            ("outside", ref >= 0),
        ]:
            valid = mask & (mag > 1e-6) & ~a["tied"]
            rows.append(
                dict(
                    method="G" + str(j),
                    subset=label,
                    n=int(mask.sum()),
                    mae=abs(geom[mask, 3 * j] - ref[mask]).mean(),
                    cut=geom[mask, 15].mean() if j == 0 else 0,
                    angle=angle[valid].mean(),
                    flip=np.mean(angle[valid] > 90),
                )
            )
    save("geometry", rows)
    np.savez_compressed(R4 / "search.npz", z=z, geom=geom, coords=coords, **preds)


if __name__ == "__main__":
    run()
