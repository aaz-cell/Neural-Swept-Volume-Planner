from online8 import *


def sweep(job):
    sp, k = job
    sc, m, _ = scene7(sp, k)
    st = begin(sc, Counter())
    grid = qmc.Sobol(9, seed=m["seed"]).random_base2(4)
    rows = []
    for mode in ["menu", "P3", "P5", "P9", "poly", "block"]:
        for h, x in enumerate(grid[:12]):
            if mode == "block":
                x = np.roll(grid, h, axis=0)[: len(windows(st.a, sc[2], 3))]
            action = h if mode == "menu" else (x, mode)
            s = Counter()
            start = now()
            z, w, add = attempt(st, action, s)
            ms = elapsed(start)
            if w == "ok":
                assert reason(evaluate5(sc, z.c, Counter())) == "ok"
            rows.append(
                dict(
                    split=sp,
                    id=k,
                    mode=mode,
                    h=h,
                    success=int(w == "ok"),
                    new=add,
                    ms=ms,
                    queries=s["calls"] + s["sdf"] + s["extra"],
                )
            )
    return rows


if __name__ == "__main__":
    jobs = list(it.product(["hard", "ID"], range(100)))
    rows = [r for group in runbatch("sweep", jobs, sweep) for r in group]
    write("sweep", rows)
    summary = []
    for sp in ("hard", "ID"):
        base = (
            np.array(
                [r["success"] for r in rows if r["split"] == sp and r["mode"] == "menu"]
            )
            .reshape(-1, 12)
            .any(1)
        )
        for mode in ["menu", "P3", "P5", "P9", "poly", "block"]:
            d = [r for r in rows if r["split"] == sp and r["mode"] == mode]
            get = lambda key: np.array([r[key] for r in d]).reshape(-1, 12)
            for h in [1, 2, 4, 8, 12]:
                y = get("success")[:, :h].astype(bool)
                ok = y.any(1)
                summary.append(
                    dict(
                        split=sp,
                        mode=mode,
                        k=h,
                        hits=ok.sum(),
                        rescue=(ok & ~base).sum(),
                        within35=(y & (get("ms").cumsum(1)[:, :h] <= 35)).any(1).sum(),
                        within2000=(y & (get("queries").cumsum(1)[:, :h] <= 2000))
                        .any(1)
                        .sum(),
                    )
                )
    write("sweep_summary", summary)
