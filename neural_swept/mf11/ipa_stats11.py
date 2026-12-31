"""Inference for paired variants. Unit of randomization is a layout cluster."""

import sys
import numpy as np
from collections import Counter
from protocol import OUT, read, write, group
from ipa11 import ROOT, S, frozen
from stats11 import paired, holm, arr
from inference11 import exact_sign

DST = OUT / "tables/ipa"


def clusters(a, b):
    by_uid = {r["uid"]: r for r in b}
    assert len(by_uid) == len(b) == len(a)
    d = {}
    for r in a:
        ref = by_uid[r["uid"]]
        assert r["map"] == ref["map"]
        key = (r["dataset"], r["map"])
        d[key] = d.get(key, 0) + int(r["success"]) - int(ref["success"])
    v = np.array(list(d.values()), int)
    r = paired(a, b)
    assert v.sum() == r["win"] - r["loss"]
    return dict(
        **r, cluster_wins=sum(v > 0), cluster_losses=sum(v < 0), cluster_p=exact_sign(v)
    )


def correct(batch):
    p = 0.0
    for i, r in enumerate(sorted(holm(batch), key=lambda r: r["cluster_p"])):
        p = max(p, min(1.0, (len(batch) - i) * r["cluster_p"]))
        r["cluster_holm"] = p
    return batch


def describe():
    frozen()
    data = read(ROOT / "tasks.csv")
    totals = []
    shares = []
    for cohort in ("all", "ipa_office", "ipa_other"):
        batch = [x for x in data if cohort == "all" or x["dataset"] == cohort]
        paired_view = group(batch, "layout", "id", "name")
        counts = Counter()
        for k, v in paired_view.items():
            both = {r["view"]: r["front"] for r in v}
            assert set(both) == set(S["views"]) and len(v) == 2
            counts[both["plain"], both["furnished"]] += 1
        for (a, b), n in sorted(counts.items()):
            shares.append(dict(cohort=cohort, plain=a, furnished=b, n=n))
        totals.append(
            dict(
                cohort=cohort,
                n=len(batch),
                layouts=len(group(batch, "layout")),
                clusters=len(group(batch, "map")),
                common_valid=sum(
                    n for (a, b), n in counts.items() if "endpoint" not in (a, b)
                ),
                common_repair=counts["repair", "repair"],
                **Counter(r["front"] for r in batch)
            )
        )
    write(DST / "input_summary.csv", totals)
    write(DST / "eligibility.csv", shares)
    print(totals)


def report(part):
    inputs = {r["uid"]: r for r in read(ROOT / "tasks.csv")}
    tag = "ipa_" + part
    data = read(OUT / (tag + ".csv"))
    source = S["routes"] if part == "route" else S["methods"]
    comparisons = S["route_contrasts"] if part == "route" else S["contrasts"]
    for r in data:
        m = inputs[r["uid"]]
        assert all(r[k] == m[k] for k in ["map", "dataset", "front", "name"])
        assert r["method"] in source
        r.update(layout=m["layout"], view=m["view"], id=m["id"])
    assert len(group(data, "uid", "method")) == len(data)
    data = [r for r in data if r["front"] != "endpoint"]
    expect = [
        r
        for r in inputs.values()
        if (r["front"] != "endpoint" if part == "route" else r["front"] == "repair")
    ]
    assert len(data) == len(source) * len(expect)
    summary = []
    variants = []
    contrasts = []
    paired_views = []
    identity = []
    for cohort in ("all", "ipa_office", "ipa_other"):
        group_rows = [r for r in data if cohort == "all" or r["dataset"] == cohort]
        for (meth,), batch in sorted(group(group_rows, "method").items()):
            for axes in [
                (),
                ("view",),
                ("name",),
                ("layout",),
                ("layout", "view"),
                ("view", "name"),
            ]:
                for fields, rows in sorted(group(batch, *axes).items()):
                    rate = arr(rows, "success").mean()
                    macro = np.mean(
                        [arr(v, "success").mean() for v in group(rows, "map").values()]
                    )
                    summary.append(
                        dict(
                            cohort=cohort,
                            method=meth,
                            n=len(rows),
                            level="+".join(axes) or "all",
                            **dict(zip(axes, fields)),
                            ok=int(arr(rows, "success").sum()),
                            rate=rate,
                            macro=macro,
                            ms=arr(rows, "ms").mean(),
                            p95=np.percentile(arr(rows, "ms"), 95),
                            timeout=sum(r["reason"] == "timeout" for r in rows),
                            wrong=int(arr(rows, "wrong", 0).sum()),
                            audit_ms=arr(rows, "audit_ms", 0).mean()
                        )
                    )
            paired_input = group(batch, "layout", "id", "name")
            sets = {v: [] for v in S["views"]}
            for key, items in paired_input.items():
                if len(items) == 1:
                    continue
                assert len(items) == len(group(items, "view")) == 2
                for item in items:
                    sets[item["view"]].append(dict(item, uid=str(key)))
            cmp = clusters(sets["furnished"], sets["plain"])
            variants.append(
                dict(cohort=cohort, performance="furnished_minus_plain", **cmp)
            )
        for view in ("both", "plain", "furnished"):
            g = group(
                [r for r in group_rows if view == "both" or r["view"] == view], "method"
            )
            tests = []
            for m, b in comparisons:
                tests.append(dict(cohort=cohort, view=view, **clusters(g[m,], g[b,])))
            contrasts += correct(tests)
        correct([r for r in variants if r["cohort"] == cohort])
        if cohort == "all":
            for key, block in group(
                group_rows, "layout", "id", "name", "method"
            ).items():
                by = {a["view"]: a for a in block}
                if len(by) != 2:
                    continue
                x, y = by["furnished"], by["plain"]
                paired_views.append(
                    dict(
                        layout=key[0],
                        id=key[1],
                        name=key[2],
                        method=key[3],
                        furnished=x["uid"],
                        plain=y["uid"],
                        furnished_ok=x["success"],
                        plain_ok=y["success"],
                        delta_ms=float(x["ms"]) - float(y["ms"]),
                    )
                )
    for k, v in [
        ("arms", summary),
        ("compare", contrasts),
        ("paired_views", paired_views),
        ("furniture", variants),
    ]:
        write(DST / (part + "_" + k + ".csv"), v)
    if part == "route":
        for (uid,), batch in group(data, "uid").items():
            arms = {r["method"]: r for r in batch}
            for m, r in comparisons[:2]:
                a, b = arms[m], arms[r]
                late = any(x["reason"] in ("timeout", "limit") for x in (a, b))
                agree = a["reason"] == b["reason"] and a["coef_sha"] == b["coef_sha"]
                if not late and not agree:
                    raise ValueError((uid, m, r, a["reason"], b["reason"]))
                identity.append(
                    dict(
                        uid=uid,
                        method=m,
                        ref=r,
                        resource=int(late),
                        same=int(agree),
                        a=a["reason"],
                        b=b["reason"],
                    )
                )
        write(DST / "route_identity.csv", identity)
    for x in contrasts:
        if x["cohort"] == "ipa_office" and x["view"] == "both":
            print(
                "office",
                part,
                x["method"],
                x["ref"],
                x["n"],
                x["win"],
                x["loss"],
                round(x["cluster_holm"], 4),
                flush=True,
            )


if __name__ == "__main__":
    for mode in sys.argv[1:]:
        if mode == "count":
            describe()
        elif mode in ("window", "route"):
            report(mode)
        else:
            raise ValueError(mode)
