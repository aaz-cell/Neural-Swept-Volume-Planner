from online import *
import online
from scipy.stats import rankdata


def classes(y, p):
    y = np.array(y, int)
    p = np.array(p)
    n = sum(y)
    h = p >= 0.5
    precision = y[h].sum() / max(1, h.sum())
    recall = y[h].sum() / max(1, n)
    auc = (rankdata(p)[y > 0].sum() - n * (n + 1) / 2) / max(1, n * (len(y) - n))
    v = y[np.argsort(-p)]
    ap = (v.cumsum() / np.arange(1, len(v) + 1)) @ v / max(1, n)
    ece = sum(abs((p - y)[np.floor(p * 10) == i].sum()) for i in range(11)) / len(y)
    return dict(
        acc=np.mean(h == y),
        precision=precision,
        recall=recall,
        f1=2 * precision * recall / max(precision + recall, 1e-8),
        auc=auc,
        ap=ap,
        ece=ece,
    )


@torch.no_grad()
def assess():
    init_models()
    scores = []
    raw = []
    rankrows = []
    for split in ["test", "ood"]:
        gs = samples(split)
        X = tensor(np.stack([g["X"] for g in gs]))
        Y = np.stack([g["Y"] for g in gs])
        v = online.models["rank"](X).numpy()
        target = np.where(Y[:, :, 0] > 0, Y[:, :, 1], 100 + Y[:, :, 1])
        ok = Y[:, :, 0].max(1) > 0
        prob = 1 / (1 + np.exp(-v[:, :, 0] / online.T))
        for key, score in [
            ("L1", -np.expm1(v[:, :, 1]) - 18 * (1 - prob) - 0.03 * v[:, :, 2]),
            ("R6", v[:, :, 5]),
        ]:
            ranks = np.argsort(-score, axis=1)
            best = target.argmin(1)
            scores.append(
                dict(
                    split=split,
                    key=key,
                    **classes(Y[:, :, 0].ravel(), prob.ravel()),
                    mae_ms=abs(np.expm1(v[:, :, 1]) - np.expm1(Y[:, :, 1])).mean(),
                    solvable=int(ok.sum()),
                    top1=(best == ranks[:, 0])[ok].mean(),
                    top3=np.any(best[:, None] == ranks[:, :3], axis=1)[ok].mean()
                )
            )
        for path, g, pr in zip(sorted((O / split).glob("*.json")), gs, prob):
            d = json.loads(path.read_text())
            scene = name, q, t, o = (
                d["name"],
                np.array(d["q"]),
                np.array(d["t"]),
                np.array(d["o"]),
            )
            c, a = initial(scene, Counter())
            l = Lift(t, windows(a, t, 1))
            v0 = gate5(name, c, t, o)
            m0 = stats4(c, t, v0)
            rankrows.append(dict(id=path.stem, p=pr, y=g["Y"][:, 0]))
            for key in ["one", "two", "three", "graph", "blind", "cut", "near", "imit"]:
                z, p, sc, _ = proposal(
                    key,
                    scene,
                    c,
                    a,
                    l,
                    g["ctx"] if "ctx" in g else context(scene, c, a),
                    Counter(),
                )
                x = choose(z, scene, c, a, l, Counter()) if len(z) > 1 else z[0]
                cf = l.add(c, x)
                v1 = gate5(name, cf, t, o)
                m1 = stats4(cf, t, v1)
                cost0 = np.linalg.norm((0.09 - v0[:, 0]).clip(0))
                cost1 = np.linalg.norm((0.09 - v1[:, 0]).clip(0))
                row = dict(
                    id=path.stem,
                    split=split,
                    key=key,
                    pre=m0["clearance"],
                    post=m1["clearance"],
                    before=cost0,
                    after=cost1,
                    drop=int(cost1 < cost0),
                    direct=int(reason(m1) == "ok"),
                    new=int(sum((v1[:, 0] <= 0) & (v0[:, 0] > 0))),
                    delta_jerk=m1["jerk"] - m0["jerk"],
                    dynamic=m1["dynamic"],
                    lat=m1["lateral"],
                    prob=1 / (1 + np.exp(-sc[0])),
                    success=g["Y"][1, 0],
                )
                if g["labels"]:
                    y = np.stack(g["labels"])
                    xx = localize(x, scene, g)
                    err = abs(xx - y).mean((1, 2))
                    yy = y[err.argmin()]
                    pos = np.linalg.norm(y, axis=2).max(0) > 0.012
                    row.update(mae=err.min(), tp=sum(pos & (p > 0.5)), pos=sum(pos))
                    if np.linalg.norm(yy) * np.linalg.norm(xx) > 1e-9:
                        row["angle"] = np.degrees(
                            np.arccos(
                                np.clip(
                                    (xx * yy).sum()
                                    / np.linalg.norm(yy)
                                    / np.linalg.norm(xx),
                                    -1,
                                    1,
                                )
                            )
                        )
                raw.append(row)
        for key in sorted(set(r["key"] for r in raw)):
            a = [r for r in raw if r["split"] == split and r["key"] == key]
            scores.append(
                dict(
                    split=split,
                    key=key,
                    **classes([r["success"] for r in a], [r["prob"] for r in a]),
                    support=sum(r.get("tp", 0) for r in a)
                    / max(1, sum(r.get("pos", 0) for r in a)),
                    **{
                        k: np.mean([r[k] for r in a if k in r])
                        for k in [
                            "direct",
                            "drop",
                            "angle",
                            "mae",
                            "new",
                            "delta_jerk",
                            "lat",
                        ]
                    }
                )
            )
    save5("predictions", raw)
    save5("network", scores)
    dump(O / "probabilities.json", rankrows)


if __name__ == "__main__":
    assess()
