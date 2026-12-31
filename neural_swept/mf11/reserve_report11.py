"""Paired clearance reserve, preserving nominal rejections and clustering by map."""

import json, sys
from pathlib import Path
import numpy as np
from protocol import OUT, read, write
from inference11 import exact_sign

S = json.loads(Path(__file__).with_name("reserve11.json").read_text())
B = json.loads(Path(__file__).with_name("reserve_qp11.json").read_text())
levels = S["levels"]


def audit(tag):
    archive = tag == S["tag"]
    study = OUT / "portable" / ("reserve" if archive else tag)
    root = OUT / "tables" / ("reserve_history" if archive else tag)
    methods = S["arms"] if archive else B["methods"]
    pairs = [("gate_joint", r) for r in S["paired"]] if archive else B["contrasts"]
    contacts = read(study / "checks.csv")
    certificates = {(r["uid"], a): r for r in contacts for a in r["arms"].split(",")}
    assert len(certificates) == sum(len(r["arms"].split(",")) for r in contacts)
    tasks = read(OUT / (tag + ".csv"))
    rows = {}
    samples = {}
    for r in tasks:
        uid, m = r["uid"], r["method"]
        if m not in methods:
            continue
        y = int(r["success"])
        assert m not in rows.setdefault(uid, {})
        key = r["dataset"] + "/" + r["map"]
        assert samples.setdefault(uid, (r["dataset"], key, r["name"])) == (
            r["dataset"],
            key,
            r["name"],
        )
        lo = hi = -1
        if y:
            row = certificates.pop((uid, m))
            assert (
                row["sha"] == r["coef_sha"]
                and row["name"] == r["name"]
                and row["grid"] == key
            )
            lo = int(row["lower_um"])
            hi = (
                levels[levels.index(int(row["upper_um"])) - 1]
                if row["upper_um"]
                else levels[-1]
            )
            assert lo <= hi and levels.index(hi) - levels.index(lo) == int(
                row["undecided"]
            )
        rows[uid][m] = (lo, hi)
    assert not certificates and all(set(v) == set(methods) for v in rows.values())
    data = sorted(rows)
    keep = np.arange(len(data))
    bymap = sorted({a[1] for a in samples.values()})
    group_id = np.array([bymap.index(samples[u][1]) for u in data])
    dim = len(bymap)
    rng = np.random.default_rng(S["seed"])
    w = rng.multinomial(dim, np.full(dim, 1.0 / dim), size=S["replicates"]).astype(
        float
    )
    cnt = np.bincount(group_id, minlength=dim)
    norm = w @ cnt
    table, comp = [], []
    scope = [("all", "all", keep)]
    for kind, k in [("dataset", 0), ("map", 1), ("body", 2)]:
        for key in sorted({s[k] for s in samples.values()}):
            scope.append(
                (
                    kind,
                    key,
                    np.array([i for i, u in enumerate(data) if samples[u][k] == key]),
                )
            )
    states = {m: np.asarray([rows[u][m] for u in data]) for m in methods}
    for threshold in levels:
        for m, raw in states.items():
            for what, value, index in scope:
                nominal = (raw[index, 0] >= 0).sum()
                lower, upper = (raw[index] >= threshold).sum(axis=0)
                table.append(
                    dict(
                        method=m,
                        split=what,
                        category=value,
                        n=len(index),
                        extra_um=threshold,
                        nominal=nominal,
                        proven=lower,
                        adverse=nominal - upper,
                        uncertain=upper - lower,
                        fraction=lower / len(index),
                        nominal_rejections=len(index) - nominal,
                    )
                )
        for a, b in pairs:
            x, y = states[a], states[b]
            common = (x[:, 0] >= 0) & (y[:, 0] >= 0)
            xa, xb = x[:, 0] >= threshold, y[:, 0] >= threshold
            change = xa.astype(int) - xb

            def sums(vals):
                return np.bincount(group_id, weights=vals, minlength=dim)

            gain = sums(change)
            noise = w @ gain / norm
            left, right = np.quantile(noise, [0.025, 0.975])
            # Extreme assignments of every truly undecided *extra* level. No
            # failures are allowed to earn any clearance in either calculation.
            adverse = sums(xa.astype(int) - (y[:, 1] >= threshold))
            favorable = sums((x[:, 1] >= threshold).astype(int) - xb)
            record = dict(
                method=a,
                ref=b,
                n=len(data),
                maps=dim,
                extra_um=threshold,
                candidate=xa.sum(),
                reference=xb.sum(),
                win=(change > 0).sum(),
                loss=(change < 0).sum(),
                ties=(change == 0).sum(),
                gain=change.mean(),
                gain_lo=left,
                gain_hi=right,
                map_sign=exact_sign(gain),
                worst=adverse.sum() / len(data),
                best=favorable.sum() / len(data),
                conservative_ci_lo=np.quantile(w @ adverse / norm, 0.025),
                conservative_ci_hi=np.quantile(w @ favorable / norm, 0.975),
                common=common.sum(),
                common_win=(change[common] > 0).sum(),
                common_loss=(change[common] < 0).sum(),
                common_a=xa[common].sum(),
                common_b=xb[common].sum(),
            )
            comp.append(record)
    # Single family per cohort across all cutoffs and comparisons.
    holm = 0.0
    for i, r in enumerate(sorted(comp, key=lambda v: v["map_sign"])):
        holm = max(holm, min(1.0, r["map_sign"] * (len(comp) - i)))
        r["holm_all"] = holm
    write(root / "margin_counts.csv", table)
    write(root / "margin_pairs.csv", comp)
    for row in table:
        if row["split"] == "all" and row["extra_um"] in (0, 5000, 20000):
            print(
                tag,
                row["method"],
                row["extra_um"],
                row["proven"],
                row["uncertain"],
                row["n"],
            )
    for k in ("adverse", "uncertain", "proven"):
        assert sum(
            int(r[k]) for r in table if r["split"] == "all" and r["extra_um"] == 0
        ) == (
            0
            if k != "proven"
            else sum(int(x["success"]) for x in tasks if x["method"] in methods)
        )


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        audit(tag)
