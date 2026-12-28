"""Diagnostics for physical event correction, time adjoints and conditioning."""

from block import *
from stats4 import rows, vec, detail


def main():
    a = data(3)
    z = np.load(R4 / "search.npz")["z"]
    x = a["x"]
    target = a["d"]
    d = []
    for i, name in enumerate(NAMES):
        ix = a["info"][:, 1] == i
        b = x[ix]

        def exact(u):
            q = (
                basis(b[:, 19] + (b[:, 20] - b[:, 19]) * u)[:, None]
                @ b[:, :18].reshape(-1, 6, 3)
            )[:, 0]
            dx, dy = (b[:, 21:23] - q[:, :2]).T
            c, s = np.cos(q[:, 2]), np.sin(q[:, 2])
            coords = np.c_[c * dx + s * dy, c * dy - s * dx]
            out = np.empty((len(q), 17))
            core.geom4(world(name), len(q), coords, out)
            return (
                out[:, 12],
                np.c_[c * out[:, 13] - s * out[:, 14], s * out[:, 13] + c * out[:, 14]],
            )

        y, g = exact(a["u"][ix])
        pred, h = exact(z[8, ix, 1])
        assert abs(pred - z[8, ix, 0]).max() < 1e-7
        for label, mask in [
            ("all", np.ones(len(g), bool)),
            ("deep", y < -0.05),
            ("outside", y >= 0),
        ]:
            sel = mask & ~a["tied"][ix]
            angle = np.degrees(np.arccos(np.clip((g[sel] * h[sel]).sum(1), -1, 1)))
            d.append(
                dict(
                    shape=name,
                    label=label,
                    n=int(sum(mask)),
                    valid=int(sel.sum()),
                    mae=abs(pred[mask] - y[mask]).mean(),
                    angle=angle.mean(),
                    flip=np.mean(angle > 90),
                    method="G4_T8",
                )
            )
    save("physical4", d)
    # Same normalized time rule for moving endpoints, smooth cases and ties retained.
    rng = np.random.default_rng(44)
    rows_fd = []
    for file in inputs()[::4]:
        name, q, t, o = scene(file)
        x = rng.normal(size=3)
        x -= x.mean()
        x /= np.linalg.norm(x)

        def f(t):
            return evaluate(name, q, t, o, "all", "hard_min", "global", steps=96, sub=2)

        h = 1e-5
        v = f(t)
        left = (v.cost - f(t - h * x).cost) / h
        right = (f(t + h * x).cost - v.cost) / h
        rows_fd.append(
            dict(
                id=file.stem,
                adjoint=v.gt @ x,
                fd=(left + right) / 2,
                err=abs(v.gt @ x - (left + right) / 2),
                sided=abs(left - right),
            )
        )
    save("fd", rows_fd)
    print("time fd", np.percentile(vec(rows_fd, "err"), [50, 95, 100]))
    # Intervals from the raw, independently calibrated uncertainty model.
    out = []
    for k in [7, 8, 9]:
        b = z[k]
        wrong = abs(b[:, 3] - a["u"])
        sigma = b[:, 5]
        out.append(
            dict(
                k=k,
                coverage=np.mean(wrong <= sigma),
                width=np.mean(
                    np.minimum(b[:, 3] + sigma, 1) - np.maximum(b[:, 3] - sigma, 0)
                ),
                wide=np.mean(sigma >= 1),
                distance_coverage=np.mean(abs(b[:, 2] - target) <= b[:, 4]),
            )
        )
    save("intervals", out)
    for tag in ["length", "paired"]:
        records = rows(tag)
        for left, right in [("E10", "E11"), ("Geo10", "Geo11")]:
            pairs = [
                {r["id"]: r for r in records if r["key"] == k} for k in [left, right]
            ]
            err = max(
                abs(float(r["lower"]) - float(pairs[1][i]["lower"]))
                for i, r in pairs[0].items()
            )
            print("cache", tag, left, err)
            assert err < 1e-8
    # No unilateral test changes. 35 ms is measured from the launch of the planner call.
    print("failure and timeout", Counter(r["reason"] for r in rows("failures")))


if __name__ == "__main__":
    main()
