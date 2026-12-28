from block import *

lib4 = ct.CDLL(str(R4 / "threshold.so"))
lib4.threshold4.argtypes = [ptr, ptr, ct.c_int, arr, ct.c_int, arr]
lib4.threshold4.restype = None


def run():
    a = data(3)
    n = len(a["x"])
    z = np.empty((4, n, 9))
    rows = []
    d = a["d"]
    for i, name in enumerate(NAMES):
        mask = a["info"][:, 1] == i
        x = a["x"][mask]
        r = np.empty((len(x), 9))
        for j in np.random.default_rng(142 + i).permutation(4):
            lib4.threshold4(world(name), net4, len(x), x, [0, 10, 8, 3][j], r)
            z[j, mask] = r
    for name, r in zip(["bounds", "quadratic_brent", "neural_brent", "exact_brent"], z):
        assert (r[:, 2] <= d + 1e-7).all()
        rows.append(
            dict(
                method=name,
                n=n,
                calls=r[:, 3].mean(),
                us=r[:, 8].mean(),
                p95=np.percentile(r[:, 8], 95),
                unknown=int(sum(r[:, 4])),
                collision_miss=int(sum((d <= 0) & (r[:, 0] > 0))),
                danger_miss=int(sum((d <= 0.09) & (r[:, 0] > 0.09))),
                false_alarm=int(sum((d > 0.09) & (r[:, 0] <= 0.09))),
            )
        )
    save("threshold", rows)
    np.savez_compressed(R4 / "threshold.npz", z=z)
    print(rows)


if __name__ == "__main__":
    run()
