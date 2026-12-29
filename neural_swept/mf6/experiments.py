from solve6 import *
import sys, repair, bench, base5, online, strict4
from bench import init_models, action_model, run5


def setup(neural=False):
    init_models()
    bench.policy_net = action_model()
    repair.SKIP_WITNESSED = True
    if neural:
        from train6 import loadall

        global predict
        predict = loadall()


def legacy(scene, key, limit):
    mode = "inc" if key.endswith("i") else "coarse" if key.endswith("c") else ""
    name, q, t, o = scene
    k = {
        "O1": "Row",
        "O2": "Greedy",
        "B0": "B5",
        "B1": "Row",
        "B2": "Greedy",
        "B3": "L2",
        "B4": "Blind",
        "B5": "Policy",
    }[key.rstrip("ic")]
    s = Counter()
    tic = now()
    fn = base5.gate5
    cache = (
        Cache(scene, spline(t, bc0(q), q[1:-1], False)[0], s, mode) if mode else None
    )

    def verify6(name, c, dt, obs, delta=0.09):
        if mode:
            return cache.verify(c)
        s["checks"] += 1
        s["segments"] += len(t)
        s["retest"] += len(t)
        return fn(name, c, dt, obs, delta)

    repair.gate5 = online.gate5 = verify6
    try:
        r, c, tr = run5(scene, k, limit)
    finally:
        repair.gate5 = online.gate5 = fn
    ms = elapsed(tic)
    if ms > limit:
        r.update(success=0, reason="timeout")
    r.update(
        key=key,
        ms=ms,
        free_ms=ms,
        queries=r["queries"] + s["extra"],
        checks=s["checks"],
        segments=s["segments"],
        retest=s["retest"],
        same=s["same"],
        transfer=s["transfer"],
        outer=r.get("steps", len(tr)),
        first=int(r["success"] and len(tr) == 1 and r.get("steps", len(tr)) <= 1),
    )
    return r, c, tr


def compare(scene, k, limit=3000, outer=3, inner=10):
    if k.startswith("B") or k in ["O1", "O2"]:
        r, c, _ = legacy(scene, k, limit)
    else:
        mode = "coarse" if k == "Coarse" else None
        r, c, _ = run6(
            scene, k, outer, inner, limit, globals().get("predict"), mode=mode
        )
    tic = now()
    audit = evaluate5(scene, c, Counter())
    r.update(
        audit_ms=elapsed(tic),
        audit_min=audit["clearance"],
        audit_lower=audit["lower"],
        wrong=int(r["success"] and reason(audit) != "ok"),
    )
    return r


def work(job):
    tag, split, i = job
    scene, meta, ref = make6(split, i)
    c, a = initial(scene, Counter())
    meta["opposed"] = int(len(a) > 1 and np.linalg.norm(a[:, 11:13].mean(0)) < 0.65)
    grid = [(3, 10)]
    limit = 3000
    if tag == "oracle":
        methods = "O0 O1 O2 O3 O4 O5 O6 O7 O8 PD0 PD1 PD2 PD3 PD4 PD5 PD6"
    elif tag == "grid":
        methods = "M0 M4"
        grid = [(u, v) for u in (1, 2, 3, 5) for v in (0, 1, 3, 5, 10, 20)]
    elif tag == "trigger":
        methods = "A0 A1 A2 A3 A4 A5 A6 N1 N2 N3 N4 Aug"
    elif tag == "loss":
        methods = "Dual Primal KKT Gap N2 Aug"
    elif tag == "clock":
        limit = 35
        methods = "B1 B2 B3 M0 M4 M6 M7 M8"
    elif tag == "gates":
        methods = "B2 B2c B2i M0 Coarse M6"
    elif tag == "serial":
        methods = "B1 B1c B2 B2c M0 Coarse M4 M6 Row4"
    elif tag == "confirm":
        methods = (
            "B1 B2 B3 B4 B5 B1i B2i M0 M1 M4 M6 M7 M8 Coarse Diag Guard RowPD Row4"
        )
    else:
        methods = (
            "B0 B1 B2 B3 B4 B5 B1i B2i M0 M1 M2 M3 M4 M5 M6 M7 M8 Coarse O5 O6 N4 Aug"
        )
    rows = []
    for rep in range(2 if tag in ["oracle", "confirm", "serial"] else 1):
        keys = [
            (k, 4 if k == "Row4" else x, y) for k in methods.split() for x, y in grid
        ]
        np.random.default_rng(meta["seed"] + rep * 21).shuffle(keys)
        for k, x, y in keys:
            r = compare(scene, k, limit, x, y)
            rows.append(
                dict(r, **meta, rep=rep, outer_cap=x, inner_cap=y, limit_ms=limit)
            )
    return rows


def experiment(tag, n, ood):
    setup(tag != "oracle")
    splits = [
        (
            (
                tag
                if tag in ("oracle", "confirm", "clock", "grid", "serial")
                else "test" if tag in ("main", "gates") else "grid"
            ),
            n,
        )
    ]
    if tag in ("main", "gates"):
        splits += [
            ("test-" + k, ood)
            for k in ["Shape", "Length", "Density", "Topology", "Combined"]
        ]
    if tag in ("clock", "confirm", "serial"):
        splits.append((tag + "-Combined", ood))
    jobs = [(tag, split, i) for split, count in splits for i in range(count)]
    np.random.default_rng(300).shuffle(jobs)
    rows = [r for group in batch6(tag, jobs, work) for r in group]
    save6(tag, rows)
    for key in sorted(set(r["key"] for r in rows)):
        a = [r for r in rows if r["key"] == key and "-" not in r["split"]]
        print(
            key,
            len(a),
            *(
                round(np.mean([r[h] for r in a]), 4)
                for h in ["success", "ms", "free_ms", "queries", "wrong"]
            )
        )


if __name__ == "__main__":
    experiment(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
