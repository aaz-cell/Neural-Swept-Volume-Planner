from base5 import *
from scipy.stats import binomtest


def v5(a, k):
    return np.array([float(r.get(k) or 0) for r in a])


def summary():
    rows = read5("bench")
    sets = defaultdict(lambda: defaultdict(list))
    for r in rows:
        tag = r["id"].split("_")[0]
        sets[tag][r["key"]].append(r)
        if tag != "historical":
            if int(r["opposed"]):
                sets["opposed"][r["key"]].append(r)
            if int(r["known"]):
                sets["witness"][r["key"]].append(r)
            if float(r["initial"]) <= 0:
                sets["collision"][r["key"]].append(r)
    results = []
    effects = []
    for tag, methods in sets.items():
        mat = {}
        for key, rr in methods.items():
            rr.sort(key=lambda r: (r["id"], r["rep"]))
            n = len(set(r["id"] for r in rr))
            y = v5(rr, "success")
            t = v5(rr, "ms")
            assert not ((v5(rr, "lower") < 0.09) & (y > 0)).any()
            mat[key] = (
                np.stack([y, t, v5(rr, "queries"), v5(rr, "evals")], 1)
                .reshape(n, -1, 4)
                .mean(1)
            )
            m = dict(
                split=tag,
                key=key,
                n=n,
                attempts=len(rr),
                won=y.sum() / len(y) * n,
                success=y.mean(),
                ms=t.mean(),
                std=t.std(),
                max=t.max(),
                **dict(
                    zip(
                        ["median", "p90", "p95", "p99"],
                        np.percentile(t, [50, 90, 95, 99]),
                    )
                )
            )
            for limit in [20, 35, 50, 100]:
                m["post" + str(limit)] = np.mean((t <= limit) & (y > 0))
            for (
                col
            ) in "lower clearance jerk length dynamic queries evals steps lines iters active repair global_used verify_ms solve_ms jac_ms network_ms graph_ms guard_ms features5_ms selection_ms search_ms screen_ms repair_ms dd_reverse dd_forward rejected".split():
                if any(r.get(col) for r in rr):
                    m[col] = v5(rr, col).mean()
            results.append(m)
            if tag in ("test", "ood"):
                print(
                    tag,
                    key,
                    round(m["won"], 1),
                    *(
                        round(m.get(j, 0), 2)
                        for j in ["ms", "p95", "evals", "verify_ms", "repair", "post35"]
                    )
                )
        for key, x in mat.items():
            for base in [
                "R0",
                "B4",
                "B5",
                "Norm",
                "Row",
                "Greedy",
                "L2",
                "L6",
                "L3",
                "Recover",
                "GreedyPlus",
                "Policy",
                "L1",
            ]:
                if base not in mat or key == base:
                    continue
                delta = x - mat[base]
                rng = np.random.default_rng(119)
                boot = delta[rng.integers(0, n, (1500, n))].mean(1)
                wins = sum(delta[:, 0] > 0)
                losses = sum(delta[:, 0] < 0)
                m = dict(
                    split=tag,
                    key=key,
                    base=base,
                    wins=wins,
                    losses=losses,
                    p=binomtest(wins, wins + losses).pvalue if wins + losses else 1,
                    saved=1 - x[:, 1].mean() / mat[base][:, 1].mean(),
                )
                for j, k in enumerate(["success", "ms", "queries", "evals"]):
                    m[k] = delta[:, j].mean()
                    m[k + "_lo"], m[k + "_hi"] = np.percentile(boot[:, j], [2.5, 97.5])
                effects.append(m)
    save5("summary", results)
    dump(O / "summary.json", results)
    save5("effects", effects)
    save5("failures", [r for r in rows if not int(r["success"])])


if __name__ == "__main__":
    summary()
