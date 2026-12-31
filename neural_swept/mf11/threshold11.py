"""Independent threshold-only GEOS proof. No reference to native solver geometry.
Return lower=threshold only on a full cover. No sampled distance becomes a
lower bound. The legacy third veto supplies a numerical upper and lower value.
"""

from math import comb
from protocol import *
import shapely as sh

T = np.array(
    [[comb(i, j) / comb(5, j) if j <= i else 0 for j in range(6)] for i in range(6)]
)
HALF = np.array([comb(5, i) / 32 for i in range(6)])
LEFT = np.array(
    [[comb(i, j) * 0.5**i if j <= i else 0 for j in range(6)] for i in range(6)]
)
HALVES = np.stack((LEFT, LEFT[::-1, ::-1]))


def near(g, points, buffer, hull=False, *, chords=False):
    # Local XY map coordinates. Walls are separate closed obstacles.
    unknown = np.any(
        np.minimum(points, g.size - points) <= buffer[:, None, None], axis=(1, 2)
    )
    if len(g.ij):
        # A finite point set and the chain joining it in any order have
        # exactly the same convex hull. Never use this for the exact polygon.
        if hull:
            shape = sh.linestrings(points) if chords else sh.multipoints(points)
            poly = sh.convex_hull(shape)
        else:
            poly = sh.polygons(points)
        ix, _ = g.tree.query(
            poly, predicate="dwithin", distance=buffer + (0.5 * g.r if g.discs else 0.0)
        )
        unknown[ix] = True
    return unknown


def offsets(body, theta):
    co, si = np.cos(theta), np.sin(theta)
    rot = np.stack((co, si, -si, co), axis=1).reshape(-1, 2, 2)
    return body @ rot


def interval(g, body, z, R, pad, method, *, chords=False):
    # Use an outer hull for wide, moving intervals. Switch to genuine nonconvex
    # footprints for the remaining subintervals to avoid convexification error.
    if method == "hull":
        angles = z[:, :, 2]
        low = angles.min(1)
        high = angles.max(1)
        m = (low + high) / 2.0
        v = offsets(body, m)
        pts = (
            z[:, :, None, :2]
            + v[:, None, :, :]
            + (angles - m[:, None])[:, :, None, None]
            * np.stack((-v[:, :, 1], v[:, :, 0]), axis=-1)[:, None, :, :]
        )
        shift = 0.125 * R * (high - low) ** 2
        return near(
            g, pts.reshape(len(z), -1, 2), SAFE + pad + shift, True, chords=chords
        )
    mid = HALF @ z
    hull = z - mid[:, None]
    shift = (np.linalg.norm(hull[:, :, :2], axis=2) + R * np.abs(hull[:, :, 2])).max(1)
    p = mid[:, None, :2] + offsets(body, mid[:, 2])
    return near(g, p, SAFE + pad + shift)


def threshold(g, body, c, t, kind="hybrid", depth=17, maxchecks=45000, *, chords=False):
    if kind not in ("hybrid", "hull", "ball"):
        raise ValueError(kind)
    if (
        c.shape != (len(t), 6, 3)
        or not len(t)
        or not np.isfinite(c).all()
        or not np.isfinite(t).all()
        or t.min() <= 0
    ):
        return "invalid", -np.inf, np.inf, 0, 0
    q = T @ (c * t[:, None, None] ** np.arange(6)[None, :, None])
    if not np.isfinite(q).all():
        return "invalid", -np.inf, np.inf, 0, 0
    q[:, :, :2] = g.local(q[:, :, :2])
    q[:, :, 2] -= g.origin[2]
    R = np.linalg.norm(body, axis=1).max()
    calls = 0
    for k in range(depth + 1):
        calls += len(q)
        if calls > maxchecks:
            break
        rule = kind if kind != "hybrid" else ("hull" if k < 4 else "ball")
        v = interval(g, body, q, R, 5e-8, rule, chords=chords)
        if not v.any():
            return "ok", SAFE, np.inf, calls, k
        # Recurse only in the unresolved set. When a contact is actually
        # inside, abandon once we have a strict geometric witness.
        if k in (2, 5, 9):
            m = HALF @ q[v]
            p = m[:, None, :2] + offsets(body, m[:, 2])
            calls += len(p)
            if near(g, p, np.full(len(p), SAFE - 1.0e-7)).any():
                return "witness", -np.inf, SAFE - 1.0e-7, calls, k
        q = (HALVES[:, None] @ q[None, v]).reshape(-1, 6, 3)
    return "unresolved", -np.inf, np.inf, calls, k


def test():
    from solid11 import Solid

    rng = np.random.default_rng(114100)
    cases = []
    for name in ("L", "U", "rect", "long", "circle", "hook", "jackal"):
        body = partition(name)[0]
        for discs in [False, True]:
            a = rng.random((23, 24)) < 0.061
            g = Grid(a, 0.45, [1.5, -1.7, 1.12], discs).setup()
            s = Solid(body, g)
            n = 384
            pts = rng.uniform([1.0, 1.0], [22.0, 21.0], (n, 2, 2))
            end = g.world(pts)
            angles = rng.uniform(-9, 9, (n, 2))
            p = np.concatenate((end, angles[:, :, None]), axis=2)
            p[: n // 2, 1] = p[: n // 2, 0] + 0.24 * (p[: n // 2, 1] - p[: n // 2, 0])
            c = np.zeros((n, 6, 3))
            c[:, 0] = p[:, 0]
            c[:, 3:] = (
                np.array([10, -15, 6])[None, :, None] * (p[:, 1] - p[:, 0])[:, None]
            )
            v = np.ones(n)
            code = s.check(c, v, depth=15, all_segments=True)[3]
            for method in ["hybrid", "ball"]:
                for w in [0, 1, -1]:
                    if not (code == w).any():
                        continue
                    x = c[code == w]
                    y = v[code == w]
                    k, lo, hi, h, z = threshold(g, body, x, y, method)
                    assert not (w == 0 and k == "ok" or w == 1 and k == "witness"), (
                        name,
                        discs,
                        w,
                        k,
                    )
                    if w == 1:
                        assert k == "ok", (name, discs, k)
                    cases.append(
                        dict(
                            name=name,
                            discs=discs,
                            mode=method,
                            state=w,
                            n=len(x),
                            why=k,
                            checks=h,
                            maxdepth=z,
                        )
                    )
            # Sampled centrelines for independent cross-validation of the safe arcs.
            x = c[code == 1]
            if len(x):
                d = g.distances(
                    body, (basis(np.linspace(0.0, 1.0, 67)) @ x).reshape(-1, 3)
                ).min()
                assert d >= SAFE
    print(
        sum(r["n"] for r in cases) // 2,
        sum(r["n"] for r in cases if r["state"] == 1) // 2,
    )
    b = partition("long")[0]
    g = Grid(np.zeros((16, 16), bool), 0.2).setup()
    g.a[8, 8] = True
    g.setup()
    c = np.zeros((1, 6, 3))
    c[0, 0] = [1.1, 1.7, -np.pi / 2]
    c[0, 1] = [0.0, 0.0, np.pi]
    assert min(g.distances(b, basis(np.array([0.0, 1.0])) @ c[0])) > 0.09
    assert threshold(g, b, c, np.ones(1))[0] == "witness"
    assert threshold(g, b, c, np.ones(1), depth=0)[0] == "unresolved"
    write(OUT / "threshold_tests.csv", cases)


def bench(tag, split):
    from hull11 import audit_hulls

    pin()
    v = read(OUT / "dual_full.csv")
    keep = {
        r["uid"] for r in read(OUT / "frozen.csv") if split == "all" or r["dev"] == "1"
    }
    samples = group(
        [r for r in v if r["uid"] in keep and r["success"] == "1"], "archive"
    )
    out = []
    rng = np.random.default_rng(114101)
    for idx, j in enumerate(old.spec()):
        path = f"accepted_{idx}.npz"
        if (path,) not in samples:
            continue
        if idx >= 300:
            print(idx, len(out), flush=True)
        g, rows = load(j)
        body = partition(j[2])[0]
        with np.load(OUT / "dual_full" / path, allow_pickle=False) as rec:
            for sample in samples[(path,)]:
                key0 = sample["record"]
                c, t = rec[key0 + "_c"], rec[key0 + "_t"]
                assert (
                    sample["coef_sha"]
                    == hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
                )
                for kind in rng.permutation(["hybrid", "ball", "previous"]):
                    tic = time.perf_counter()
                    e = (
                        threshold(g, body, c, t, kind)
                        if kind != "previous"
                        else audit_hulls(g, body, c, t)
                    )
                    took = 1000 * (time.perf_counter() - tic)
                    assert e[0] != "witness", (sample, e)
                    out.append(
                        dict(
                            uid=sample["uid"],
                            name=j[2],
                            map=j[1],
                            dataset=j[0],
                            mode=kind,
                            arm=sample["method"],
                            why=e[0],
                            checks=e[3],
                            extra=e[4],
                            ms=took,
                            cp=sample["coef_sha"],
                        )
                    )
    assert len(out) == 3 * sum(map(len, samples.values()))
    write(OUT / f"{tag}.csv", out)
    for (k,), x in group(out, "mode").items():
        print(
            k,
            len(x),
            collections.Counter(i["why"] for i in x),
            np.mean([i["ms"] for i in x]),
            np.percentile([i["ms"] for i in x], 95),
        )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test()
    else:
        bench(*sys.argv[1:])
