"""Shared dyadic descendants of the independent adaptive and uniform tests.

This validator receives no planner witnesses or previous proofs. The archived
MF10 sweeps still run with the original grid, plus directed-rounding and
hybrid GEOS sweeps. No retrospective label is read by the online functions.
"""

from predicate11 import *
import time


def shared(g, b, c, t):
    rec = collections.Counter()
    if (
        c.shape != (len(t), 6, 3)
        or len(t) == 0
        or not np.isfinite(c).all()
        or not np.isfinite(t).all()
        or t.min() <= 0
    ):
        return "invalid", rec
    z = T @ (c * t[:, None, None] ** np.arange(6)[None, :, None])
    z[:, :, :2] = g.local(z[:, :, :2])
    z[:, :, 2] -= g.origin[2]
    if not np.isfinite(z).all():
        return "invalid", rec
    radius = np.linalg.norm(b, axis=1).max()
    v = 5.0 * np.diff(z, axis=1)
    # One speed bound per *original* piece, multiplied by its duration.
    arc = np.max(
        np.linalg.norm(v[:, :, :2], axis=2) + radius * np.abs(v[:, :, 2]), axis=1
    )
    first = perf_counter()
    calls = 0
    for j in range(12):
        calls += len(z)
        mid = HALF @ z
        diff = z - mid[:, None]
        rad = np.max(
            np.linalg.norm(diff[:, :, :2], axis=2) + radius * np.abs(diff[:, :, 2]),
            axis=1,
        )
        # For N=16,64,256,1024 and 2**j<=N a descendant sample is at
        # most (1/2^(j+1) - 1/(2*N)) of a piece from this midpoint.
        # The certificate therefore implies the dense test on every
        # descendant. At j=11 any unresolved uniform stage instead has the
        # prescribed continuous fallback (adaptive depth <=14).
        if j < 11:
            rad = np.maximum(rad, arc / (2 << j))
        keep = needs(g, b, mid, SAFE + PAD + rad, rec)
        rec["level"] = j
        if not keep.any():
            rec.update(increment_ms=(perf_counter() - first) * 1.0e3)
            rec["leaves"] = (calls + len(t)) // 2
            return "ok", rec
        if calls > 30000 or j == 11:
            break
        z = (HALVES[:, None] @ z[None, keep]).reshape(-1, 6, 3)
        arc = np.tile(arc[keep], 2)
    # A failed stronger test is not a collision. Allow the full checked
    # implementation to take over inside the very same deadline.
    rec.update(increment_ms=(perf_counter() - first) * 1.0e3)
    status, other = check(g, b, c, t, "checked")
    others = other.copy()
    others.update(rec)
    others["fallback"] = 1
    return status, others


def equal(g, b, c, t):
    code, x = shared(g, b, c, t)
    ref = reference(g, b, c, t)
    assert not (code == "ok" and ref != "ok"), (code, ref, x)
    return dict(near=ref, shared=code, **x)


def test():
    pin()
    rng = np.random.default_rng(118201)
    rows = []
    for i in range(640):
        g = Grid(
            rng.random((17, 19)) < 0.052,
            (0.3, 0.8, 1.0, 1.5)[i % 4],
            rng.normal(size=3),
            i % 2 == 0,
        ).setup()
        b = partition(["rect", "circle", "L", "U", "jackal", "long", "hook"][i % 7])[0]
        # Uniformly timed near-parallel, stop-turn and high angular sweeps.
        t = rng.uniform(0.18, 4.8, 1 + i % 4)
        c = (
            rng.normal(size=(len(t), 6, 3))
            * 0.04
            / t[:, None, None] ** np.arange(6)[None, :, None]
        )
        c[:, 0, :2] += g.world(rng.uniform(1, 16, (len(t), 2)))
        c[:, 0, 2] += rng.normal(0, 4, len(t))
        if i % 3 == 0:
            c[:, 1, 2] += rng.normal(0, 13) / t
        if i % 5 == 0:
            c[:, 3:] = (
                np.array([10, -15, 6])[None, :, None]
                * rng.normal(0, 0.4, (len(t), 1, 3))
                / t[:, None, None] ** np.arange(3, 6)[None, :, None]
            )
        rows.append(dict(i=i, **equal(g, b, c, t)))
    # Sweep collides exactly halfway through, with two clear endpoints.
    b = partition("long")[0]
    a = np.zeros((16, 16), bool)
    a[8, 8] = True
    g = Grid(a, 0.2).setup()
    c = np.zeros((1, 6, 3))
    c[0, 0] = [1.1, 1.7, -np.pi / 2]
    c[0, 1] = [0.0, 0.0, np.pi]
    assert min(g.distances(b, basis(np.array([0.0, 1.0])) @ c[0])) > SAFE
    assert shared(g, b, c, np.ones(1))[0] != "ok"
    write(OUT / "nest_tests.csv", rows)
    print(collections.Counter((r["near"], r["shared"]) for r in rows))


def compare(g, b, c, t):
    z, u = shared(g, b, c, t)
    k, v = check(g, b, c, t, "checked")
    return z, k, u, v


def benchmark():
    from clock11 import dataset

    pin()
    tag = "batch_dev"
    accepted = group(
        [
            r
            for r in read(OUT / (tag + ".csv"))
            if int(r["success"]) and r["method"] == "gate"
        ],
        "archive",
    )
    rng = np.random.default_rng(118202)
    out = []
    for i, g, items in dataset("dev"):
        lab = f"accepted_{i}.npz"
        if (lab,) not in accepted:
            continue
        with np.load(OUT / tag / lab, allow_pickle=False) as s:
            for r in accepted[(lab,)]:
                k = r["record"]
                c, t = s[k + "_c"], s[k + "_t"]
                assert (
                    r["coef_sha"]
                    == hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
                )
                b = partition(r["name"])[0]
                for fn in rng.permutation(["checked", "shared"]):
                    tic = perf_counter()
                    status, v = (
                        shared(g, b, c, t)
                        if fn == "shared"
                        else check(g, b, c, t, "checked")
                    )
                    dt = 1.0e3 * (perf_counter() - tic)
                    out.append(
                        dict(
                            uid=r["uid"],
                            method=fn,
                            dataset=r["dataset"],
                            name=r["name"],
                            state=status,
                            ms=dt,
                            **v,
                        )
                    )
    write(OUT / "nest_dev.csv", out)
    for (m,), v in group(out, "method").items():
        print(
            m,
            len(v),
            collections.Counter((r["state"], r.get("fallback", 0)) for r in v),
            np.mean([r["ms"] for r in v]),
            np.percentile([r["ms"] for r in v], 95),
            np.mean([r["polygons"] for r in v]),
        )


if __name__ == "__main__":
    for op in sys.argv[1:]:
        if op == "test":
            test()
        elif op == "dev":
            benchmark()
        else:
            raise ValueError(op)
