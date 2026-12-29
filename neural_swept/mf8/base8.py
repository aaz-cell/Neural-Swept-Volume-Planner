from fast7 import *
import itertools as it
import data7
from scipy.stats import qmc, binomtest
from scipy.optimize import minimize
from scipy.linalg import qr

O = Path(os.environ.get("MF8_OUT", "results/mf8"))
M = Path(os.environ.get("MF8_MODEL", "models/mf8"))
for path in (O, M):
    path.mkdir(exist_ok=True, parents=True)


def write(tag, rows):
    p = O / (tag + ".csv")
    with p.with_suffix(".tmp").open("w") as f:
        w = csv.DictWriter(f, sorted(set().union(*(r.keys() for r in rows))))
        w.writeheader()
        w.writerows(rows)
    p.with_suffix(".tmp").replace(p)


def runbatch(tag, jobs, fn):
    data7.OUT = O
    try:
        return batch(tag, jobs, fn)
    finally:
        data7.OUT = OUT


def table(tag):
    return list(csv.DictReader(open(O / (tag + ".csv"))))


def mat(sp, key):
    return np.array([float(x[key]) for x in read(sp)]).reshape(-1, 12)


pairs = np.array(list(it.permutations(range(12), 2)))
i, j = pairs.T


def freeze():
    groups = ["train", "val", "ID", "hard"]
    Y = {k: mat(k, "success").astype(bool) for k in groups}
    ts = mat("val", "ms")
    grid = {}
    for k in range(1, 13):
        sub = list(it.combinations(range(12), k))
        counts = {
            sp: np.array([v[:, a].any(1).sum() for a in sub]) for sp, v in Y.items()
        }
        grid[k] = sub[
            max(
                range(len(sub)),
                key=lambda t: (
                    counts["val"][t],
                    counts["train"][t],
                    -ts[:, sub[t]].sum(),
                ),
            )
        ]
    y = Y["val"]
    best = np.lexsort(
        ((ts[:, i] + (~y[:, i]) * ts[:, j]).mean(0), -(y[:, i] | y[:, j]).sum(0))
    )[0]
    fixed = pairs[best].tolist()
    (M / "fixed.json").write_text(json.dumps(dict(pair=fixed, grid=grid)))
    ab = []
    ov = []
    cs = []
    ac = []
    su = []
    strata = []
    for sp, y in Y.items():
        full = y.any(1)
        rows = read(sp)
        for k, a in grid.items():
            su.append(
                dict(
                    split=sp,
                    k=k,
                    actions=str(a),
                    n=len(y),
                    hits=y[:, a].any(1).sum(),
                    oracle=max(
                        y[:, b].any(1).sum() for b in it.combinations(range(12), k)
                    ),
                )
            )
        print(
            sp,
            len(y),
            full.sum(),
            [r["hits"] for r in su[-12:]],
            fixed,
            y[:, fixed].any(1).sum(),
        )
        for a in range(12):
            h = y[:, a]
            r = rows[a::12]
            for key in ["kind", "name", "status"]:
                for v in set(x[key] for x in r):
                    ix = [x[key] == v for x in r]
                    strata.append(
                        dict(
                            split=sp,
                            action=a,
                            key=key,
                            value=v,
                            n=sum(ix),
                            hits=h[ix].sum(),
                            miss_all=(~full[ix]).sum(),
                        )
                    )
            ac.append(
                dict(
                    split=sp,
                    action=a,
                    n=len(y),
                    success=h.sum(),
                    unique=(h & (y.sum(1) == 1)).sum(),
                    rescue0=(h & ~y[:, 0]).sum(),
                    rescue8=(h & ~y[:, 8]).sum(),
                    loss0=(~h & y[:, 0]).sum(),
                    loss8=(~h & y[:, 8]).sum(),
                    **{
                        key: np.mean([float(x[key]) for x in r])
                        for key in ["generation", "ms", "violation", "new", "jerk"]
                    },
                )
            )
            for b in range(12):
                g = y[:, b]
                ov.append(
                    dict(
                        split=sp,
                        a=a,
                        b=b,
                        success=(h & g).sum() / max(1, (h | g).sum()),
                        failure=(~h & ~g).sum() / max(1, (~h | ~g).sum()),
                        union=(h | g).sum(),
                    )
                )
                cs.append(
                    dict(
                        split=sp,
                        a=a,
                        b=b,
                        fail=(~h).sum(),
                        rescue=(~h & g).sum(),
                        p=g[~h].mean(),
                    )
                )
        for label, sel in [
            (f"drop{a}", np.delete(np.arange(12), a)) for a in range(12)
        ] + [
            ("basic", [0, 1, 8]),
            ("direction", range(2, 8)),
            ("pair", fixed),
            ("all", range(12)),
        ]:
            ab.append(
                dict(split=sp, label=label, hits=y[:, sel].any(1).sum(), n=len(y))
            )
    for tag, r in zip(
        "action_coverage action_overlap conditional_success subset_coverage action_ablation strata".split(),
        [ac, ov, cs, su, ab, strata],
    ):
        write(tag, r)


if __name__ == "__main__":
    freeze()
