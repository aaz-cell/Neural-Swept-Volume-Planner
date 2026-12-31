"""Adversarial last-case diagnostic. Initialize from the optimistic corridor.
Allow the cubic trajectory to relax around that route. The polyline does not
certify collision avoidance and the nonlinear search is not a negative test.
"""

from spline11 import *
from scipy.spatial.distance import cdist


def initialize(g, sc, filename, revision="trace"):
    trace = np.loadtxt(filename, delimiter=",", skiprows=1)
    p = 0.5 * (trace[:, [0, 2]] + trace[:, [1, 3]])
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 0.02]]
    name, q, t0, _ = sc
    # Keep endpoint positions and continuous angle, including winding.
    p[0] = q[0, :2]
    p[-1] = q[-1, :2]
    s = Solid(partition(name)[0], g, gate=1)
    if revision == "hybrid":
        # Use the portal trace where it diverges markedly from a witnessed
        # longer route and smoothly rejoin the latter beyond this region.
        coarse = np.load(
            OUT / "span" / (filename.name.split("_96_16.csv")[0] + "_2.npz")
        )["path"]
        a, b = coarse[:-1, :2], coarse[1:, :2]
        e = b - a
        y = p[:, None, :] - a
        lam = (y * e).sum(2) / np.maximum((e * e).sum(1), 1.0e-10)
        dist = np.linalg.norm(
            y - np.clip(lam, 0, 1)[:, :, None] * e[None, :, :], axis=2
        )
        mid = dist.min(1).argmax()
        # Replace only the first new homotopy section at both close projections.
        ok = dist.min(1) < 0.30
        L = np.nonzero(ok & (np.arange(len(ok)) < mid))[0][-1]
        R = np.nonzero(ok & (np.arange(len(ok)) > mid))[0][0]
        i = dist[L].argmin()
        j = dist[R].argmin() + 1
        assert i < j
        p = np.vstack((coarse[: i + 1, :2], p[L : R + 1], coarse[j:, :2]))
    # Min-cost yaw on a fixed optimistic centreline. Penalize rotation rate
    # over the time allowed by the translation. This is only a starting guess.
    yaw = np.arange(-36, 37) * np.pi / 36
    yaws = np.broadcast_to(yaw, (len(p), len(yaw))).copy()
    yaws[0] = q[0, 2]
    yaws[-1] = q[-1, 2]
    poses = np.dstack((np.broadcast_to(p[:, None, :], (*yaws.shape, 2)), yaws))
    ds = s.query(poses, 0.13, 1)[:, 0].reshape(yaws.shape)
    penalties = 2.0e4 * np.maximum(0.094 - ds, 0) ** 2
    val = penalties[0]
    consecutive = []
    for i, d in enumerate(np.linalg.norm(np.diff(p, axis=0), axis=1), 1):
        change = abs(yaws[i - 1, :, None] - yaws[i, None, :])
        cost = val[:, None] + 0.60 * change + change**2 / (d + 0.1)
        cost += 6.0 * np.maximum(0, change / 2.1 - d / 1.25)
        consecutive.append(cost.argmin(0))
        val = cost.min(0) + penalties[i]
    j = val.argmin()
    alpha = [yaws[-1, j]]
    for i, par in reversed(list(enumerate(consecutive))):
        j = par[j]
        alpha.append(yaws[i, j])
    path = np.c_[p, alpha[::-1]]
    np.testing.assert_allclose(path[[0, -1]], q[[0, -1]])
    return path


def main(mode="trace", n=180, it=140):
    n, it = int(n), int(it)
    test()
    for task in read(OUT / "gates_48_256_16.csv"):
        if task["order"] != "0":
            continue
        uid = task["uid"]
        job = next(j for j in old.spec() if uid.startswith(f"{j[0]}.{j[1]}."))
        g, items = load(job)
        sc = next(s for m, s in items if key(m) == uid)
        path = initialize(g, sc, OUT / "fiber" / f"{uid}_96_16.csv", mode)
        stem = OUT / "cord" / f"{mode}_{uid}_{n}_{it}"
        write(str(stem) + "_seed.csv", [dict(x=x, y=y, yaw=d) for x, y, d in path])
        tic = now()
        rows, w = deform(g, sc, path, n, it)
        print(uid, n, it, w is not None, ms(tic), flush=True)
        write(str(stem) + ".csv", rows)
        if w:
            buf = io.BytesIO()
            np.savez_compressed(buf, c=w[0], t=w[1])
            atomic(str(stem) + ".npz", buf.getvalue())


if __name__ == "__main__":
    main(*sys.argv[1:])
