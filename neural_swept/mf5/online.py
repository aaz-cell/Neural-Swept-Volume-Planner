"""Shared backend, plus unmodified historical optimizers with threshold-aware gates."""

from learn import *
import types


def old(scene, k):
    method = {
        "B0": "E2",
        "B1": "Screen",
        "B2": "FullFast",
        "B3": "Fast",
        "B4": "FullSafe",
        "B5": "Safe",
        "B6": "Geo10",
    }[k]
    fn = strict if "Safe" in method else refine if "Fast" in method else plan4
    f = types.FunctionType(
        fn.__code__, dict(fn.__globals__, gate=gate5), argdefs=fn.__defaults__
    )
    tic = clock()
    r, z = f(scene, method)
    m = {
        h: r[h]
        for h in "clearance lower length duration jerk speed acc omega alpha dynamic lateral join".split()
    }
    why = reason(m)
    r.update(ms=1000 * (clock() - tic), reason=why, success=int(why == "ok"))
    if r["ms"] > 3000:
        r.update(reason="timeout", success=0)
    return r, z["coeff"], z["trace"]


def init_models():
    global models, tree, T
    models = {
        k: load5(k) for k in "rank one two three graph blind cut near imit".split()
    }
    tree = np.load(M5 / "tree.npy")
    T = float((M5 / "temperature.txt").read_text())


def ranges5(scene, c, a, ctx, mode, s):
    name, q, t, o = scene
    if mode == "R2":
        return windows(a, t, 3 if a[:, 8].min(initial=0.1) < 0 else 1)
    if mode in ("B8", "LP", "CapQP"):
        for w in (0, 1, 3, 9):
            l = Lift(t, windows(a, t, w))
            G, b, r, _ = linear(
                a, l, t, max(0.2, np.linalg.norm(partition(name)[0], axis=1).max()), s
            )
            if not len(b):
                break
            if np.any(abs(G) @ r < b):
                continue
            if mode == "LP":
                A = np.c_[-G, -np.eye(len(b))]
                res = linprog(
                    np.r_[np.zeros(len(r)), np.ones(len(b))],
                    A_ub=A,
                    b_ub=-b,
                    bounds=list(zip(-r, r)) + [(0, None)] * len(b),
                    options={"presolve": True},
                )
                if not res.success or res.fun > 1e-5:
                    continue
            if mode == "CapQP" and (b - G @ correct(G, b, r, s)).max() > 0.005:
                continue
            break
        return l.ranges
    if mode in ["L1", "L4", "L8", "L9", "R4", "R6"]:
        tic = clock()
        ll = [Lift(t, windows(a, t, i)) for i in range(10)]
        x = np.stack([encode(scene, c, a, l, ctx, False) for l in ll])
        s["features5_ms"] += 1000 * (clock() - tic)
        tic = clock()
        if mode == "R4":
            j, v, l, r = tree.T
            score = np.where(x[:, j.astype(int)] > v, r, l).sum(1)
        else:
            y = models["rank"](tensor(x)).numpy()
            score = (
                y[:, 5]
                if mode == "R6"
                else -np.expm1(y[:, 1])
                - 18 / (1 + np.exp(y[:, 0] / T))
                - 0.03 * y[:, 2]
            )
        s["network_ms"] += 1000 * (clock() - tic)
        return ll[int(np.argmax(score))].ranges
    return windows(a, t, 9 if mode == "Global" else 1)


def proposal(key, scene, c, a, l, ctx, s):
    tic = clock()
    g = encode(scene, c, a, l, ctx)
    args = stack([g], key)
    s["graph_ms"] += 1000 * (clock() - tic)
    tic = clock()
    z, p, v = models[key](*args)
    x = localize(z.transpose(0, 1).numpy(), scene, g, True)
    s["network_ms"] += 1000 * (clock() - tic)
    return x, p.sigmoid().numpy(), v[0].numpy(), g


def choose(z, scene, c, a, l, s):
    name, q, t, o = scene

    def cost(x):
        trial = l.add(c, x)
        d = events(name, trial, t, o, 10, s)
        return np.linalg.norm((0.09 - d[:, 8]).clip(0)) + max(
            0, stats4(trial, t, np.ones((len(t), 5)))["dynamic"] - 1
        )

    return min(z, key=cost)


@torch.no_grad()
def online(scene, k, limit=3000):
    if k in ["B" + str(i) for i in range(7)]:
        return old(scene, k)
    tic = clock()
    name, q, t, o = scene
    s = Counter()
    c, a = initial(scene, s)
    n = len(t)
    key = {
        "L2": "one",
        "L3": "three",
        "H2": "two",
        "H5": "three",
        "L4": "one",
        "L5": "graph",
        "L6": "graph",
        "L7": "graph",
        "L9": "three",
        "Blind": "blind",
        "Cut": "cut",
        "Near": "near",
        "Imit": "imit",
    }.get(k)
    start = clock()
    ctx = context(scene, c, a) if key or k in ("R4", "R6", "L1", "L8") else None
    s["features5_ms"] += 1000 * (clock() - start)
    start = clock()
    ranges = ranges5(scene, c, a, ctx, k, s)
    lift = Lift(t, ranges, k == "Dense")
    s["selection_ms"] = 1000 * (clock() - start)
    x = None
    if key:
        zs, p, v, g = proposal(key, scene, c, a, lift, ctx, s)
        if k in ("L5", "L7"):
            ids = lift.ids[p >= 0.5]
            if len(ids):
                lift = Lift(t, spans([(int(i - 1), int(i + 1)) for i in ids]))
                if k == "L7":
                    zs, p, v, g = proposal(key, scene, c, a, lift, ctx, s)
        if k != "L5":
            x = (
                zs[np.argmax(v[2:])]
                if k == "H5"
                else choose(zs, scene, c, a, lift, s) if len(zs) > 1 else zs[0]
            )
    seed = {"B7": "qp", "Row": "row", "Norm": "norm", "RowRecover": "row"}.get(
        k, "zero"
    )
    m, z, dx, tr = project(scene, c, a, lift, s, seed, x, guard=x is not None)
    active = set(lift.ids)
    fallback = 0
    if (
        k in ("L8", "L9", "RowRecover", "Recover")
        and reason(m) != "ok"
        and (clock() - tic) * 1e3 < limit
    ):
        start = clock()
        fallback = 1
        active.update(range(1, n))
        m1, z1, _, extra = project(scene, c, a, Lift(t, [[0, n]]), s, "norm")
        if reason(m1) == "ok" or m1["lower"] > m["lower"]:
            m, z = m1, z1
        tr += extra
        s["repair_ms"] += 1000 * (clock() - start)
    r = metrics(m, s, tic)
    if r["ms"] > limit:
        r.update(success=0, reason="timeout")
    return (
        dict(
            **r,
            active=len(active) * 3,
            global_used=int(len(active) == n - 1),
            repair=fallback,
            nominal=len(o) / n,
            actual=len(np.unique(a[a[:, 8] < 0.09, 22])) / n,
            first=len(a),
            conflict=1 - np.linalg.norm(a[:, 11:13].mean(0)) if len(a) else 0
        ),
        z,
        tr,
    )


def test5():
    init_models()
    for i in range(10):
        scene, _ = make5("val", i)
        for k in ["R0", "L1", "L2", "L3", "L5", "L7", "L9", "B5", "B8", "LP", "B6"]:
            r, z, _ = online(scene, k)
            a, q, t, o = scene
            v = gate5(a, z, t, o)
            assert not r["success"] or reason(stats4(z, t, v)) == "ok"
    print("smoke passed")


if __name__ == "__main__":
    test5()
