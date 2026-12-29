from actions import *

METHODS = "B0 B1 B2 B3 B4 B5 B6 B7 B8 R0 R2 R4 R6 LP CapQP Dense Row Norm Global Imit H2 H5 Blind Cut Near L1 L2 L3 L4 L5 L6 L7 L8 L9 Recover RowRecover Greedy GreedyPlus Policy PolicyPlus".split()


def run5(scene, k, limit=3000):
    return (
        runaction(scene, k, policy_net, limit)
        if k.startswith(("Policy", "Greedy"))
        else online(scene, k, limit)
    )


def testjob(job):
    id, split, i = job
    if split == "historical":
        file = hist[i]
        d = json.loads(file.read_text())
        scene = d["name"], np.asarray(d["q"]), np.asarray(d["t"]), np.asarray(d["o"])
        meta = dict(
            seed=i,
            kind=file.stem.split("_")[0],
            density=len(scene[3]) / len(scene[2]),
            reference=None,
        )
    else:
        scene, meta = make5(split, i)
    name, q, t, o = scene
    c, a = initial(scene, Counter())
    m0 = evaluate5(scene, c, Counter())
    # Endpoint violations are witnesses for fixed endpoints, not topology proofs.
    edge = sh.Polygon(partition(name)[0])
    end = min(
        sh.distance(edge, sh.points((o - p[:2]) @ rot(p[2]))).min() for p in q[[0, -1]]
    )
    methodlist = (
        METHODS
        if split != "historical"
        else ["B4", "B5", "R0", "L2", "L9", "Greedy", "Policy"]
    )
    rows = []
    traces = {}
    reps = 2 if split != "historical" else 1
    for j in range(reps):
        for k in np.random.default_rng(meta["seed"] + 507 * j).permutation(methodlist):
            k = str(k)
            r, z, tr = run5(scene, k)
            # Replay and diagnostic geometry are outside all methods' timed paths.
            v = gate5(name, z, t, o)
            m = stats4(z, t, v)
            assert not r["success"] or reason(m) == "ok"
            assert abs(m["lower"] - r["lower"]) < 1e-7
            xx = t[:, None] * np.linspace(0, 1, 65)
            u = basis(xx, 1) @ z
            p = basis(xx) @ z
            forward = (
                u[:, :, :2] * np.stack([np.cos(p[:, :, 2]), np.sin(p[:, :, 2])], -1)
            ).sum(-1)
            diff = int(r["success"] and m["lateral"] <= 1e-3)
            r.update(
                id=id,
                key=k,
                rep=j,
                n=len(t),
                name=str(name),
                kind=meta["kind"],
                density=meta["density"],
                known=int(meta["reference"] is not None),
                endpoint=int(end < 0.09),
                initial=m0["clearance"],
                lat0=m0["lateral"],
                dd_reverse=diff,
                dd_forward=int(diff and forward.min() >= -1e-3),
                danger=len(np.unique(a[a[:, 8] < 0.09, 22])) / len(t),
                contacts=len(a),
                opposed=int(len(a) > 1 and np.linalg.norm(a[:, 11:13].mean(0)) < 0.65),
            )
            rows.append(r)
            if j == 0 and (i < 12 or k in ("Policy", "L9", "L2", "Greedy", "R0", "L6")):
                traces[k] = dict(coeff=z, trace=tr)
    return id, dict(rows=rows, traces=traces)


def main():
    global policy_net, hist
    init_models()
    policy_net = action_model()
    warm = make5("val", 0)[0]
    for k in METHODS:
        run5(warm, k)
    hist = []
    for tag in ("paired", "length", "last", "strict"):
        files = sorted((R4 / tag).glob("*.json"))
        hist.extend(files[:: max(1, len(files) // 48)])
    jobs = dataset("test", 160) + dataset("ood", 64) + dataset("historical", len(hist))
    np.random.default_rng(441).shuffle(jobs)
    out = batch("bench", jobs, testjob)
    save5("bench", [r for d in out for r in d["rows"]])
    dump(O / "historical_ids.json", [str(p.relative_to(R4)) for p in hist])


if __name__ == "__main__":
    main()
