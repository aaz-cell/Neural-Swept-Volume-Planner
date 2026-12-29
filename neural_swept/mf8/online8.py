from scenes8 import *

fixed = {
    "B0": [0],
    "B1": [1],
    "B2": [8],
    "B4": [0, 8],
    "B5": [8, 1, 3],
    "B9": fixed8["pair"],
    "CP2": [8, 1],
    "M0": fixed8["grid"]["3"],
    "PD": [12],
    "M1": [(center, "P9")],
    "M2": [(x, "P9") for x in qmc.Sobol(9, seed=880).random(2)],
    "M3": [(center, "principal")],
    "M4": [(center, "smooth")],
    "M5": [(center, "svd")],
}
for key in ["minnorm", "poly", "implicit", "qr", "damped", "P3", "P5"]:
    fixed[key] = [(center, key)]
fixed.update(Geo=[0, 8], Wide=[8, 0], Same=[0, 0], Fixed=fixed8["pair"])


cp = np.array(
    [float(x["p"]) for x in table("conditional_success") if x["split"] == "train"]
).reshape(12, 12)
complement = cp.argmax(1)


def plan(st, key, s, seed, cap):
    if key in ("Old", "LegacyContinue"):
        order = np.argsort(-numpy_score(legacy, *compact(st)))
        seen = set()
        out = []
        for k in order:
            sig = st.move(k, s)[0].round(9).tobytes()
            if sig not in seen:
                out.append(k)
                seen.add(sig)
            if len(out) == 2:
                break
        return out
    if key in fixed:
        return fixed[key]
    if key == "B3":
        return [rule(st)]
    tic = now()
    x, h = compact(st)
    if key not in ("B6", "B7", "B8", "CP3", "CP4"):
        f = encode(x, h)
    s["features"] = elapsed(tic)
    tic = now()
    if key in ("B6", "B7", "B8", "CP3", "CP4"):
        order = np.argsort(-numpy_score(legacy, x, h))
        a = order[0]
        if key == "CP3":
            d = st.move(a, s)[0] - st.c
            return [
                a,
                min(
                    order[1:],
                    key=lambda b: np.sum(d[:, 0] * (st.move(b, s)[0] - st.c)[:, 0]),
                ),
            ]
        if key == "CP4":
            return [a, complement[a]]
        out = list(order[: int(key[1]) - 5])
    else:
        w = weights8(seed)
        if key in ("M6", "M7", "M10", "M11", "K3", "K4"):
            v = infer(w, f, "single" if key == "M6" else "multi").reshape(-1, 9)
            out = [(a, "P9") for a in v[: {"K3": 3, "K4": 4}.get(key, 2)]]
            if key in ("M10", "M11"):
                first = select(infer(w, f, head=1))[0]
                out = [first, (v[0], "svd" if key == "M11" else "P9")]
        else:
            out = select(
                infer(w, f, head=7 if key == "CP7" else 2 if key == "CP6" else 1),
                key,
                cap,
            )
    s["inference"] = elapsed(tic)
    return out


def solve8(sc, key, seed=801, cap=1e6, total=12, record=None, replays=None):
    tic = now()
    deadline = tic + cap * 0.001
    s = Counter()
    st = begin(sc, s)
    actions = plan(st, key, s, seed, cap) if vio(st.a) else [0]
    end = st
    why = "timeout"
    new = 0
    first = -1
    source = "original"
    label = []
    for k, action in enumerate(actions):
        if now() > deadline or total <= 0:
            break
        src = st
        if k and key in [
            "F2",
            "F3",
            "F5",
            "M9",
            "M11",
            "Geo",
            "Wide",
            "Same",
            "Fixed",
            "LegacyContinue",
        ]:
            if key == "F3":
                src = min([st] + [v for _, _, v in trace], key=lambda z: vio(z.a))
                source = "best"
            elif key in ("F2", "F5") or (
                vio(end.a) < 0.65 * vio(st.a)
                and not danger(end.a) - danger(st.a)
                and vio(end.a) > 0
            ):
                src = end
                source = "end"
            if src != st:
                src = State(sc, src.c, src.a)
            if key == "F5":
                action = 8
        trace = []
        label.append(
            str(action if isinstance(action, (int, np.integer)) else action[1])
        )
        end, why, add = attempt(src, action, s, deadline, min(4, total), trace)
        total -= len(trace)
        new += add
        s["steps"] += len(trace)
        if record is not None:
            record.append((src, trace, end, why))
        if k == 0:
            first = int(why == "ok" and now() <= deadline)
        if why == "ok":
            break
    ms = elapsed(tic)
    if ms > cap:
        why = "timeout"
    r = dict(
        method=key,
        model=seed,
        cap=cap,
        success=int(why == "ok"),
        first=first,
        reason=why,
        ms=ms,
        actions="/".join(label),
        tries=len(label),
        source=source,
        new=new,
        queries=s["sdf"] + s["extra"] + s["calls"],
        **{
            h: s[h]
            for h in "features inference events generate verify steps leak shift".split()
        }
    )
    token = end.c.tobytes()
    if replays is not None and not r["success"] and token in replays:
        r.update(replays[token], audit_ms=0, wrong=0)
    else:
        original = set(r)
        audit(sc, r, end.c)
        if replays is not None:
            replays[token] = {
                k: v
                for k, v in r.items()
                if k not in original and k not in ("audit_ms", "wrong")
            }
    return r, end.c if r["success"] else None


core = "B0 B1 B2 B3 B4 B5 B6 B7 B8 B9 M0 M1 M2 M3 M4 M5 M6 M7 M8 M9 M10 M11".split()
extra8 = "F2 F3 F5 CP2 CP3 CP4 CP6 CP7 K3 K4 minnorm poly implicit qr damped P3 P5 PD".split()
primary = "B0 B2 B4 B5 B6 B7 B9 M5 M6 M8 M9 M11".split()


def bench(job):
    sp, k, tag = job
    sc, m, _ = scene8(sp, k)
    methods = {
        "main": primary,
        "clock": primary,
        "full": core,
        "extra": extra8,
        "seed": ["M6", "M8"],
        "confirm": primary,
        "smoke": core + extra8,
    }[tag]
    tasks = list(
        it.product(
            methods,
            seeds if tag == "seed" else [801],
            (
                [10, 20, 35, 50, 100]
                if tag == "clock"
                else [35] if tag in ("main", "confirm") else [1000000]
            ),
        )
    )
    np.random.default_rng(m["seed"]).shuffle(tasks)
    replays = {}
    return [
        dict(**m, **solve8(sc, key, seed, cap, replays=replays)[0])
        for key, seed, cap in tasks
    ]


if __name__ == "__main__":
    tag = sys.argv[1]
    for seed in seeds:
        weights8(seed)
    jobs = [
        (sp, k, tag)
        for sp, n in sizes.items()
        if (sp == "Repeat") == (tag == "confirm")
        for k in range(min(n, int(sys.argv[2])))
    ]
    np.random.default_rng(808).shuffle(jobs)
    rows = [r for group in runbatch(tag, jobs, bench) for r in group]
    write(tag, rows)
    print(len(rows), sum(x["wrong"] for x in rows))
