from stats7 import *


def tables():
    # Explicit FK = split, scene seed, state; X/aux arrays remain in per-state files.
    targets = []
    for sp in ["train", "val", "hard", "ID", "feedback"]:
        for v in read(sp):
            cap = 30 if sp == "feedback" else 35
            targets.append(
                dict(
                    split=sp,
                    seed=v["seed"],
                    state=v["state"],
                    iteration=v["state"],
                    action=v["action"],
                    budget=cap,
                    success=v["success"],
                    within=int(int(v["success"]) and float(v["ms"]) <= cap),
                    ms=v["ms"],
                    reason=v["reason"],
                    violation=v["violation"],
                    jerk=v["jerk"],
                    length=v["length"],
                    clearance=v["clearance"],
                    new=v["new"],
                )
            )
    save("targets", targets)
    output = []
    for (sp, k), u in group(read("scores"), "split key").items():
        a = [x for x in u if x["action"] == "0"]
        vals = []
        for _, v in group(u, "id").items():
            y = col(v, "ok")
            p = col(v, "score")
            mask = y[:, None] > y
            if mask.any():
                vals.append(((p[:, None] > p)[mask]).mean())
        output.append(
            dict(
                split=sp,
                key=k,
                **means(a, "top1 top2 top3"),
                pair_accuracy=np.mean(vals),
                mixed=len(vals)
            )
        )
    save("ranking", output)
    rows = []
    for sp in ["ID", "hard"]:
        a = np.array(read(sp)).reshape(-1, A)
        y = np.array([[int(x["success"]) for x in v] for v in a])
        best = y.sum(0).argmax()
        for i, v in enumerate(a):
            u = np.array([float(x["ms"]) for x in v])
            g = np.where(y[i], u, np.inf).argmin()
            rows.append(
                dict(
                    split=sp,
                    id=i,
                    seed=v[0]["seed"],
                    greedy=y[i, 0],
                    fixed=y[i, best],
                    best=best,
                    uniform_expected=y[i].mean(),
                    oracle=y[i].max(),
                    free_action=int(g) if y[i].any() else -1,
                    oracle_ms=u[g],
                    menu_size=len(set(z["alias"] for z in v)),
                )
            )
    save("opportunity", rows)
    rows = []
    for tag in ["main", "fast", "fair", "blind"]:
        for (sp, limit), v in group(read(tag), "split budget").items():
            methods = group(v, "method")
            for k in ["M3", "M10", "M12", "Top3"]:
                if (k,) not in methods:
                    continue
                key = "F0" if tag == "fair" else "M1"
                a, b = [
                    sorted(methods[z,], key=lambda r: int(r["id"])) for z in [k, key]
                ]
                same = col(a, "eval") == col(b, "eval")
                for cap in [500, 1000, 2000, 5000]:
                    ra = col(a, "success") * (col(a, "queries") <= cap)
                    rb = col(b, "success") * (col(b, "queries") <= cap)
                    rows.append(
                        dict(
                            tag=tag,
                            split=sp,
                            limit=limit,
                            method=k,
                            base=key,
                            n=len(a),
                            query_limit=cap,
                            ok=ra.sum(),
                            base_ok=rb.sum(),
                            equal_eval_count=same.sum(),
                            equal_ok=ra[same].sum(),
                            equal_base_ok=rb[same].sum(),
                        )
                    )
    save("query_budget", rows)
    a = read("native")
    save(
        "baseline",
        [
            dict(
                method=k,
                **means(v, "success ms queries audit_ms verify_ms"),
                p95=np.percentile(col(v, "ms"), 95)
            )
            for (k,), v in group(a, "baseline").items()
        ],
    )


if __name__ == "__main__":
    tables()
