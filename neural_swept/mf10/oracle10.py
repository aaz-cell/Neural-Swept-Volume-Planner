from base10 import *
from scipy.stats import qmc
from scipy.optimize import linprog
from policy8 import step as continuous
from branch7 import at


def joint(st, u, mode="P3", j=0, trust=1.0):
    g, b, r, scale = st.lin
    r = r * trust
    alpha = {"P1": 0.0, "P2": 1.0, "P3": 0.4**j}[mode]
    init = u.clip(-r, r) if j == 0 and mode != "P2" else np.zeros_like(r)

    def fun(z):
        slack = (b - g @ z).clip(0)
        dx = z - alpha * u
        return 0.5 * dx @ dx + 100 * slack @ slack, dx - 200 * slack @ g

    z = minimize(
        fun,
        init,
        jac=True,
        method="L-BFGS-B",
        bounds=np.c_[-r, r],
        options={"maxiter": 20},
    ).x
    return st.l.add(st.c, (z / scale).reshape(-1, 3))


def metrics(st):
    g, b, r, _ = st.lin
    if not len(b):
        return dict(maxK=0, meanK=0, rank=0, slack=0, cancel=0, strong=0, lp=0)
    unit = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-10)
    K = (-unit @ unit.T).clip(0, 1)
    val = np.linalg.svd(g, compute_uv=False)
    h = b.clip(0)[:, None] * g
    z = correct(g, b, r, Counter())
    lp = linprog(
        np.r_[r * 0, 1],
        -np.c_[g, np.ones(len(g))],
        -b,
        bounds=list(zip(-r, r)) + [(0, None)],
        method="highs",
        options={"threads": 1},
    )
    assert lp.success
    return dict(
        maxK=K.max(),
        meanK=K.sum() / max(1, len(K) * (len(K) - 1)),
        strong=np.mean(K.max(1) > 0.5),
        cancel=1
        - np.linalg.norm(h.sum(0)) / max(np.linalg.norm(h, axis=1).sum(), 1e-10),
        rank=np.sum(val > val[0] * 1e-6),
        spectrum=val.tolist(),
        slack=np.linalg.norm((b - g @ z).clip(0)),
        lp=lp.fun,
    )


splits = ["ID", "hard", "hard", "Conflict", "Density", "Length", "Topology", "Combined"]


def sample(tag, k):
    offset = {
        "pilot": 40000000,
        "dev": 42000000,
        "train": 44000000,
        "val": 46000000,
        "test": 48000000,
    }[tag]
    sp = splits[k % 8]
    if tag in ["train", "val"] and sp == "Combined":
        sp = "ID"
    return scene(sp, k, offset)


def teacher(job):
    tag, k = job
    sc, m = sample(tag, k)
    s = Counter()
    st = begin(sc, s)
    diag = metrics(st)
    g, b, r, scale = st.lin
    ids = st.l.ids
    row = lambda d: np.ascontiguousarray(
        ((d - st.c)[ids, 0] * scale.reshape(-1, 3)).ravel()
    )
    results = []
    labels = []
    train = tag in ["train", "val"]
    n = 4 if train else 12
    points = qmc.Sobol(9, seed=m["seed"]).random_base2(4)
    noise = qmc.Sobol(len(r), seed=m["seed"] + 1).random_base2(4)
    long = pick(st, 7, Counter(), 801)[0]
    for h in range((4 if train else 12) + 2 * n if vio(st.a) else 1):
        s = Counter()
        tr = []
        tic = now()
        gate = Gate(st, s, 5)
        u = np.zeros_like(r)
        if h < (4 if train else 12):
            a = [0, 1, 3, long][h] if train else h
            branch = "A" + str(a)
            end, w, new = rollout(st, [a], gate, s, steps=8, trace=tr)
            if tr:
                u = row(tr[0][2].c)
        else:
            j = (h - (4 if train else 12)) % n
            if h < (4 if train else 12) + n:
                branch = "P" + str(j)
                x = points[j].copy()
                x[:3] = np.clip(
                    x[:3] * 0.6 + np.array([0.35, 0.35, 0.05]) if j % 2 else x[:3], 0, 1
                )
                c, l = continuous(st, x, s, "P9", 1 if j % 2 else 3)
                u = row(c)
            else:
                branch = "Z" + str(j)
                l = st.l
                anchor = row(st.move([0, 1, 3][j % 3], s)[0])
                u = (anchor + (2 * noise[j] - 1) * r * (0.5 if j < 6 else 1.5)).clip(
                    -r, r
                )
                c = joint(st, u)
            nxt = advance(st, c, l, s)
            tr = [(st, branch, nxt)]
            end, w, _ = rollout(nxt, [], gate, s, 7, trace=tr)
        cost = elapsed(tic)
        if w == "ok":
            replay(sc, end)
        m0 = stats4(end.c, sc[2], np.zeros((len(sc[2]), 5)))
        results.append(
            dict(
                id=k,
                seed=m["seed"],
                sp=m["split"],
                name=sc[0],
                status=m["status"],
                branch=branch,
                long=long,
                reason=w,
                ok=int(w == "ok"),
                steps=len(tr),
                ms=cost,
                queries=queries(s),
                jerk=m0["jerk"],
                residual=vio(end.a),
                new=len(danger(end.a) - danger(st.a)),
                **diag,
            )
        )
        if tr and w == "ok":
            labels.append((branch, u, row(tr[0][2].c), row(end.c), end.c))
    if not train and vio(st.a):
        for a in sorted(set([long, 3])):
            for h in [4, 12, 16]:
                s = Counter()
                tr = []
                t = now()
                end, w, _ = rollout(st, [a], Gate(st, s, 5), s, h, trace=tr)
                ms = elapsed(t)
                if w == "ok":
                    replay(sc, end)
                results.append(
                    dict(
                        id=k,
                        branch=f"K{h}A{a}",
                        ok=int(w == "ok"),
                        steps=len(tr),
                        ms=ms,
                        queries=queries(s),
                        reason=w,
                    )
                )
    return results, labels, sc, st.c, st.a


if __name__ == "__main__":
    tag = sys.argv[1]
    weights8(801)
    out = runbatch(tag, [(tag, k) for k in range(int(sys.argv[2]))], teacher)
    rows = [r for v, *_ in out for r in v]
    write(tag, rows)
    hits = Counter()
    for v, *_ in out:
        ok = [r["branch"] for r in v if r["ok"]]
        for b in ["A", "P", "Z", "APZ"]:
            hits[b] += int(any(x[0] in b for x in ok))
    print(tag, len(out), hits)
