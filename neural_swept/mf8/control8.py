from online8 import *


def job(job):
    sp, k, version = job
    sc, m, _ = scene8(sp, version + k)
    rows = []
    methods = [
        "Geo",
        "Same",
        "B7",
        "LegacyContinue",
        "Long",
        "Reopen",
        "Restart",
        "G8",
        "A8long",
        "Row8",
        "L8",
        "M9",
        "M9b",
        "M9c",
        "M8",
    ]
    np.random.default_rng(k).shuffle(methods)
    for key in methods:
        if key in ["Long", "Reopen", "Restart", "G8", "A8long", "Row8", "L8"]:
            tic = now()
            s = Counter()
            st = begin(sc, s)
            if key in ("G8", "A8long", "Row8", "L8"):
                a = (
                    plan(st, "B6", s, 801, 35)[0]
                    if key == "L8" and vio(st.a)
                    else {"G8": 0, "A8long": 8, "Row8": 1}.get(key, 0)
                )
            else:
                a, b = plan(st, "M8", s, 801, 35) if vio(st.a) else [0, 0]
            deadline = tic + 0.035
            end, w, _ = attempt(
                st, a, s, deadline, 4 if key in ("Reopen", "Restart") else 8
            )
            if key in ("Reopen", "Restart") and w != "ok" and now() < deadline:
                if key == "Reopen":
                    end = State(sc, end.c, end.a)
                end, w, _ = attempt(end, b, s, deadline)
            ms = elapsed(tic)
            r = dict(
                method=key,
                success=int(w == "ok" and ms <= 35),
                ms=ms,
                queries=s["sdf"] + s["calls"] + s["extra"],
            )
            audit(sc, r, end.c)
        else:
            r, _ = solve8(
                sc,
                "M9" if key.startswith("M9") else key,
                {"M9b": 802, "M9c": 803}.get(key, 801),
                35,
                8,
            )
        rows.append(
            dict(
                **m,
                **{
                    a: r[a]
                    for a in ["success", "ms", "queries", "wrong", "jerk", "lateral"]
                },
                method=key
            )
        )
    return rows


if __name__ == "__main__":
    for seed in seeds:
        weights8(seed)
    tag = sys.argv[1]
    version = {"control": 20000, "longtest": 30000, "final": 40000}[tag]
    jobs = list(it.product(["hard", "Combined", "Topology"], range(200), [version]))
    write(tag, [r for group in runbatch(tag, jobs, job) for r in group])
