"""Check the full chain through MINCO and measure paired objective costs."""

from study import *


def finite():
    a = dict(np.load(OUT / "data/split3.npz"))
    seeds = set()
    sz = []
    for i in range(4):
        with np.load(OUT / f"data/split{i}.npz") as f:
            ids = set(f["info"][:, 2])
            assert not seeds.intersection(ids)
            seeds.update(ids)
            sz.append(len(ids))
    y = a["y"]
    j = a["jac"]
    pred = np.load(OUT / "prediction.npz")["E"]
    rng = np.random.default_rng(9314)
    tests = []
    for i, name in enumerate(NAMES):
        idx = np.flatnonzero((a["info"][:, 1] == i) & a["valid"] & (y[:, 21] > 0))
        ix = rng.choice(idx, 48, replace=False)
        x = a["x"][ix]
        v = rng.normal(size=(len(ix), 9))
        v /= np.linalg.norm(v, axis=1)[:, None]
        h = np.zeros_like(x)
        h[:, 21:23] = v[:, :2]
        h[:, 2] = v[:, 2]
        h[:, :18] += (j[ix] @ v[:, 3:].reshape(-1, 2, 3)).reshape(-1, 18)
        d = []
        n = []
        for s in [-1, 1]:
            z = x + s * h * 2e-6
            D1, F = teach(name, z, 384)
            d.append(D1[:, 0])
            # Full neural output with original fp32 activation and double raster.
            import torch
            from train import Net

            net = Net(9, "E")
            net.load_state_dict(
                torch.load(
                    OUT / "data/E/best.pt", weights_only=True, map_location="cpu"
                )
            )
            n.append(net.double()(torch.tensor(F[:, :9]))[0].detach().numpy())
        g = np.c_[y[ix, 4:6], y[ix, 8], a["support"][ix].reshape(-1, 6)]
        for m, values, grad in [("teacher", d, g), ("E", n, pred[ix, 3:])]:
            err = abs((values[1] - values[0]) / 4e-6 - (v * grad).sum(1))
            tests.extend(
                dict(shape=name, index=int(k), model=m, error=e)
                for k, e in zip(ix, err)
            )
    write(OUT / "fd.csv", tests)
    for m in ["teacher", "E"]:
        errors = [r["error"] for r in tests if r["model"] == m]
        print(m, sz, np.percentile(errors, [50, 95, 99, 100]))
        assert np.percentile(errors, 95) < 1e-4


def timing():
    rng = np.random.default_rng(213)
    rows = []
    for id, suite, s in fixtures():
        if suite == "clear" and not id.endswith(("000", "001")):
            continue
        if suite == "new" and not id.endswith("_1"):
            continue
        name, q, t, o = s
        keys = "M2 M3 Grid Local M5 M7 M8 QGeom".split()
        op = {k: Oracle(name, t) for k in keys}
        for rep in range(-2, 13):
            z = q.copy()
            z[1:3] += rng.normal(0, 0.003, (2, 3))
            for k in rng.permutation(keys):
                opt, how, agg, _ = METHODS[k]
                start = perf_counter()
                val, g, c = smooth(s, z)
                mid = perf_counter()
                a, stats = op[k].call(c, t, o, opt)
                a = dedup(a, how)
                loss, f = aggregate(a, agg)
                total = val + loss
                grad = g + f @ a[:, 9:15]
                end = perf_counter()
                if rep >= 0:
                    rows.append(
                        dict(
                            id=id,
                            method=k,
                            shape=name,
                            rep=rep,
                            total_us=(end - start) * 1e6,
                            smooth_us=(mid - start) * 1e6,
                            **dict(zip(meters, stats)),
                        )
                    )
    write(OUT / "objective.csv", rows)


if __name__ == "__main__":
    finite()
    timing()
