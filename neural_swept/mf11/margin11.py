"""Relax only the optimizer's extra reserve on opposing half-spaces.
No value computed here can change the acceptance threshold.
"""

from exchange11 import *
from cross11 import inputs
from trial11 import check_lock
from run11 import summary
from scipy.optimize import linprog


def joint_upper(G, d, r):
    # For any convex combination of rows, min_i(d_i+G_i z) cannot
    # exceed the support of the combination on the trust box.
    l = np.linalg.norm(G, axis=1)
    v = G / l.clip(1.0e-12)[:, None]
    bound = d + abs(G) @ r
    if len(d) < 2:
        return bound
    corr = v @ v.T
    # Sparse pairs chosen by opposition. Discarding a pair can only weaken
    # the upper bound. Each retained pair bounds the worst of its two rows.
    i = np.arange(len(G))
    j = np.argmin(corr, axis=1)
    select = corr[i, j] < -0.4
    i = i[select]
    j = j[select]
    if len(i):
        a = l[j] / (l[i] + l[j])
        z = (
            a * d[i]
            + (1 - a) * d[j]
            + abs(a[:, None] * G[i] + (1 - a[:, None]) * G[j]) @ r
        )
        np.minimum.at(bound, i, z)
        np.minimum.at(bound, j, z)
    return bound


def model(mode, metrics):
    def corrected(c, t, J, s, h, local, j):
        if mode != "fixed" and j >= 2:
            if mode == "combined":
                from bundle11 import faces

                h = faces(s, c, h)
            if mode == "fixed94":
                target = 0.094
            elif mode in ("pair", "combined"):
                G = adjoint(h, J, s.radius)
                r = np.minimum(0.22, 0.075 * np.minimum(t[1:], t[:-1]) ** 2).repeat(3)
                u = joint_upper(G, h[:, DIST], r)
                target = np.clip(SAFE + 0.5 * (u - SAFE), SAFE + 0.003, local.target)
                metrics["adapted"] += int(np.sum(target < local.target))
                metrics["dual_warning"] += int(np.min(u) < SAFE)
            elif mode == "walls":
                # The two plane derivatives can be poorly aligned due to opposite
                # contact lever arms. Use normal closure as a weaker rule, not a proof.
                nx = h[:, NX : NY + 1]
                a = h[:, SEG] + h[:, TIME] / t[h[:, SEG].astype(int)]
                close = np.abs(a[:, None] - a[None, :]) < 1.5
                small = ((nx @ nx.T < -0.75) & close).any(1)
                target = np.where(small, 0.094, local.target)
                metrics["adapted"] += int(small.sum())
            else:
                raise ValueError(mode)
            assert np.min(target) >= SAFE + 0.003 - 1.0e-12
            local = replace(local, target=target)
        return step(c, t, J, s, h, local, j=j)

    return corrected


def run_one(g, sc, mode, k=8, cap=35.0, quota=np.inf, trace=None):
    a = collections.Counter()
    result, c = plan(
        g,
        sc,
        cfg("fast_bridge", cap=cap, steps=k, quota=quota),
        trace=trace,
        correction=model(mode, a),
    )
    result.update(adapted=a["adapted"], dual_warning=a["dual_warning"])
    return result, c


def run(tag, split, modes, k=8, cap=35.0, quota=np.inf):
    check_lock()
    cpu = pin()
    root = OUT / tag
    opts = dict(
        cpu=cpu,
        split=split,
        modes=modes,
        k=k,
        cap=cap,
        quota=quota if np.isfinite(quota) else "none",
    )
    path = root / "settings.json"
    if path.exists():
        assert json.loads(path.read_text()) == opts
    dump(path, opts)
    rows = []
    warm = False
    for i, g, cases in inputs(split):
        path = root / f"{i}.csv"
        if not path.exists():
            out = []
            for m, sc in cases:
                if sc is None:
                    continue
                if not warm:
                    for mode in modes:
                        run_one(g, sc, mode, k, cap, quota)
                    warm = True
                for z in np.random.default_rng(
                    111034 + i * 100 + int(m["id"])
                ).permutation(modes):
                    kind = str(z)
                    r, c = run_one(g, sc, kind, k, cap, quota)
                    if c is not None:
                        assert (
                            r["success"]
                            and r["lower"] >= SAFE
                            and r["area_lower"] >= SAFE
                        )
                    out.append(
                        dict(
                            method=kind,
                            dataset=m["dataset"],
                            map=m["map"],
                            name=m["name"],
                            uid=m["uid"],
                            **r,
                        )
                    )
            write(path, out)
        rows.extend(read(path))
        if i % 25 == 0:
            print(i, len(rows), flush=True)
    assert (
        len(rows) == len(modes) * {"dev": 327, "original": 3050, "unseen": 833}[split]
    )
    write(OUT / (tag + ".csv"), rows)
    summary(rows)
    for (name,), p in group(rows, "method").items():
        print(
            name,
            len(p),
            sum(int(x["success"]) for x in p),
            *[
                round(np.mean([float(y[k]) for y in p]), 4)
                for k in ("ms", "queries", "steps", "adapted", "dual_warning")
            ],
        )


def check():
    rng = np.random.default_rng(111034)
    rows = []
    for i in range(140):
        n, m = rng.integers(1, 25, size=2)
        G = rng.normal(size=(m, n))
        if i % 2 == 1 and m > 1:
            G[0] = -G[1]
        if i % 5 == 0:
            G[-1] = 0.0
        d = rng.uniform(-0.3, 0.2, size=m)
        r = rng.uniform(0.05, 0.22, size=n)
        res = linprog(
            np.r_[np.zeros(n), -1.0],
            A_ub=np.column_stack((-G, np.ones(m))),
            b_ub=d,
            bounds=list(zip(-r, r)) + [(None, None)],
            method="highs",
        )
        x = -res.fun
        one = np.min(d + np.abs(G) @ r)
        estimate = joint_upper(G, d, r).min()
        assert x <= estimate + 1.0e-7 and estimate <= one + 1.0e-7
        rows.append(dict(i=i, lp=x, pair=estimate, row=one))
    write(OUT / "margin_tests.csv", rows)
    print("140 LP checks", sum(r["pair"] + 1.0e-7 < r["row"] for r in rows), "tighter")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        check()
    else:
        run(sys.argv[1], sys.argv[2], sys.argv[4:], int(sys.argv[3]))
