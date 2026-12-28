"""Paired effects, branch-fixed gradients, time and point finite differences."""

from run import *
from solver import verify
from scipy.stats import binomtest
import ctypes as ct
from engine import ROOT, MODES, arr


def descent(folder):
    lib = ct.CDLL(
        str(ROOT / os.environ.get("MF2_BUILD", "results/mf2-build") / "labels.so")
    )
    lib.annotate.argtypes = [
        arr,
        ct.c_int,
        arr,
        ct.c_double,
        ct.c_double,
        arr,
        ct.c_int,
        ct.c_int,
        arr,
    ]
    lib.annotate.restype = None
    from regions2 import partition

    poly = partition("L")[0]
    dat = np.load(ROOT / "results/minco-data/minco.npz")
    meta = list(
        map(
            json.loads,
            (ROOT / "results/minco-data/windows.jsonl").read_text().splitlines(),
        )
    )
    h = dict(
        np.load(
            (folder if (folder / "holdout.npz").exists() else folder.parent / "formal")
            / "holdout.npz"
        )
    )
    ids = h["ids"]
    group = dat["group"][ids]
    y = dat["y"][ids, 0]
    safe = 0.09 + 0.05 / np.sqrt(2)
    o = dat["obstacle"][ids]
    table = []
    for mode, k in MODES.items():
        sel = h["lb"] <= safe + 0.018 if not k else np.argsort(h["order"]) < k
        win = np.where(sel, h["raw"][:, :, 0], np.inf).argmin(1)
        g = h["gradient"][np.arange(len(ids)), win]
        norm = np.linalg.norm(g, axis=1)
        evaluated = np.flatnonzero((y < safe) & sel.any(1) & (norm > 1e-7))
        moved = o + 0.001 * g / np.maximum(norm[:, None], 1e-9)
        change = np.empty(len(evaluated))
        for i in np.unique(group[evaluated]):
            z = np.flatnonzero(group[evaluated] == i)
            ind = evaluated[z]
            m = meta[i]
            labels = np.empty((len(ind), 4))
            lib.annotate(
                poly,
                len(poly),
                np.array(m["coeff"]),
                *m["seconds"],
                moved[ind],
                len(ind),
                256,
                labels
            )
            change[z] = np.maximum(0, safe - labels[:, 0]) ** 2 - (safe - y[ind]) ** 2
        table.append(
            dict(
                mode=mode,
                n=len(change),
                down=int((change < -1e-10).sum()),
                up=int((change > 1e-10).sum()),
                mean_change=change.mean(),
            )
        )
    write(folder / "raw_step.csv", table)
    return table


def checks(folder):
    q = np.array([[-0.3, 0, 0], [0, 0.03, 0.2], [0.4, 0, 0.3]])
    records = []
    for label, o in [
        ("smooth", [[0.08, 0.57], [0.2, -0.49]]),
        ("penetration", [[0.1, 0.51], [0.15, -0.44]]),
    ]:
        for mode, agg in [
            ("top1", "hard_min"),
            ("all", "hard_min"),
            ("all", "soft_min"),
            ("all", "multi_active"),
        ]:
            for total in [0, 1]:

                def calc(x):
                    z = q.copy()
                    z[1] += x[:3] + 0.001
                    return objective(
                        ("L", q, [1, 1] + x[3:], o),
                        z,
                        [mode, agg, "local"],
                        CFG
                        | dict(
                            steps=96,
                            jerk=0.00015 * total,
                            dynamic=0.1 * total,
                            reference=0.55 * total,
                        ),
                    )

                v = calc(np.zeros(5))
                g = np.r_[v.g[0], v.gt]
                fd = np.array(
                    [(calc(h).cost - calc(-h).cost) / 2e-5 for h in np.eye(5) * 1e-5]
                )
                for key, idx in [("support", slice(0, 3)), ("duration", slice(3, 5))]:
                    records.append(
                        dict(
                            label=label,
                            mode=mode,
                            agg=agg,
                            total=total,
                            variable=key,
                            analytic=g[idx].tolist(),
                            finite=fd[idx].tolist(),
                            absolute=np.linalg.norm(g[idx] - fd[idx]),
                            relative=np.linalg.norm(g[idx] - fd[idx])
                            / max(1e-8, np.linalg.norm(fd[idx])),
                        )
                    )
    write(folder / "finite_difference.csv", records)
    return max(a["relative"] for a in records)


def paired(d):
    rows = list(csv.DictReader((d / "runs.csv").open())) + (
        list(csv.DictReader((d / "matched.csv").open()))
        if (d / "matched.csv").exists()
        else []
    )

    def values(m, b, k):
        return {
            (a["case"], a["seed"]): float(a[k])
            for a in rows
            if a["method"] == m and a["budget"] == b
        }

    results = []
    for budget in ["fixed", "long"]:
        for m1, m2 in [("E8", "E9"), ("E8", "E6"), ("E5", "E2"), ("E8", "G5")]:
            if m2 == "G5" and not values(m2, budget, "success"):
                continue
            for metric in [
                "success",
                "line_failures",
                "total_ms",
                "rows",
                "reversals",
                "unsafe",
                "clearance",
                "converged",
            ]:
                a = values(m1, budget, metric)
                b = values(m2, budget, metric)
                assert a.keys() == b.keys()
                diff = np.array([v - b[k] for k, v in a.items()])
                more = int((diff > 0).sum())
                less = int((diff < 0).sum())
                results.append(
                    dict(
                        budget=budget,
                        first=m1,
                        second=m2,
                        metric=metric,
                        n=len(a),
                        first_mean=np.mean(list(a.values())),
                        second_mean=np.mean(list(b.values())),
                        delta=diff.mean(),
                        larger=more,
                        smaller=less,
                        tied=len(a) - more - less,
                        sign_p=(
                            binomtest(more, more + less).pvalue if more + less else 1
                        ),
                    )
                )
    write(d / "paired.csv", results)


def feasibility(d):
    data = []
    for f in sorted((d / "raw").glob("*.json")):
        z = json.loads(f.read_text())
        name = z["name"]
        q = np.array(z["q"])
        obs = np.array(z["obstacles"])
        dt = np.array(z["dt"])
        scene = (name, q, dt, obs)
        v = evaluate(*scene, "all", "hard_min", "verify", steps=128)
        from regions2 import partition

        p = partition(name)[0]

        def inside(q):
            x, y, t = q
            c, s = np.cos(t), np.sin(t)
            return sh.contains(
                sh.Polygon(p), sh.points((obs - [x, y]) @ np.array([[c, -s], [s, c]]))
            ).any()

        blocked = inside(q[0]) or inside(q[-1])
        data.append(
            dict(case=f.stem, blocked=int(blocked), initial=v.r[:, :, 8, F.d].min())
        )
    write(d / "initial.csv", data)
    return sum(x["blocked"] for x in data)


if __name__ == "__main__":
    import shapely as sh

    d = Path(sys.argv[1])
    paired(d)
    dump(
        d / "diagnostics.json",
        dict(raw_step=descent(d), max_relative=checks(d), blocked=feasibility(d)),
    )
