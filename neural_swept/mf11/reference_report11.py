"""Reconcile all supplemental trajectories and measure paired shape/scale effects."""

from collections import Counter
from pathlib import Path
import hashlib, json, sys
import numpy as np
from protocol import OUT, read, write, dump, sha, group
from verify_book11 import audit_tag
from inference11 import exact_sign

TAGS = ["uniform_chords"] + [
    f"{a}_{s}"
    for a in ["reference", "controlled"]
    for s in ("dev", "original", "even4")
]


def constant(setup):
    if len(set(setup)) != 1:
        raise ValueError("inconsistent metadata")
    return setup[0]


def interval(mask, values, seed):
    # Pairwise differences within each endpoint pair, whole bitmap clusters.
    keys, idx = np.unique(mask, return_inverse=True)
    sizes = np.bincount(idx)
    totals = np.bincount(idx, weights=values)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(keys), size=(10000, len(keys)))
    relative = totals[draw].sum(1) / sizes[draw].sum(1)
    lo, hi = np.percentile(relative, [2.5, 97.5])
    return dict(
        clusters=len(keys),
        gain=values.mean(),
        gain_lo=lo,
        gain_hi=hi,
        cluster_p=exact_sign(totals),
        win=int(np.sum(values > 0)),
        loss=int(np.sum(values < 0)),
        n=len(values),
    )


def manifest():
    from even4 import asset, root

    assert asset() == json.loads((root / "lock.json").read_text())
    tasks = read(root / "tasks.csv")
    fields = []
    for (size, name), rows in sorted(group(tasks, "resolution", "name").items()):
        part = Counter(x["front"] for x in rows)
        fields.append(dict(resolution=size, name=name, n=len(rows), **part))
    write(OUT / "tables" / "even4_front.csv", fields)
    return tasks


def paired(tag, tasks):
    eligible = [x for x in tasks if x["front"] == "repair"]
    states = group(tasks, "map", "src", "dst")
    comparisons = []
    status = []
    bytask = []
    for (method,), rows in sorted(group(read(OUT / (tag + ".csv")), "method").items()):
        index = {x["uid"]: x for x in rows}
        assert len(index) == len(rows) == len(eligible) and set(index) == {
            q["uid"] for q in eligible
        }
        for (size, name), vals in sorted(group(eligible, "resolution", "name").items()):
            d = [index[v["uid"]] for v in vals]
            x = [float(v["ms"]) for v in d]
            status.append(
                dict(
                    method=method,
                    resolution=size,
                    name=name,
                    n=len(d),
                    ok=sum(int(v["success"]) for v in d),
                    ms=np.mean(x),
                    p95=np.percentile(x, 95),
                    late=sum(v["reason"] == "timeout" for v in d),
                )
            )
        effects = group_effects(states, index)
        for effect, values in effects.items():
            if not values:
                continue
            u = np.array([v["diff"] for v in values])
            fr = interval([v["map"] for v in values], u, 120100)
            comparisons.append(dict(method=method, effect=effect, **fr))
            bytask.extend(dict(method=method, effect=effect, **v) for v in values)
    prior = 0.0
    for i, v in enumerate(sorted(comparisons, key=lambda r: r["cluster_p"])):
        prior = max(prior, v["cluster_p"] * (len(comparisons) - i))
        v["cluster_holm"] = min(1.0, prior)
    root = OUT / "tables" / tag
    write(root / "by_design.csv", status)
    write(root / "matched_inputs.csv", bytask)
    write(root / "scale_shape.csv", comparisons)


def group_effects(states, index):
    from collections import defaultdict

    effects = defaultdict(list)
    for (map_name, src, dst), cases in states.items():
        pack = {(v["resolution"], v["name"]): v for v in cases}
        assert len(cases) == len(pack) == 4

        def row(k, a, b):
            if a["uid"] not in index or b["uid"] not in index:
                return
            x, y = index[a["uid"]], index[b["uid"]]
            diff = int(x["success"]) - int(y["success"])
            same_block = all(
                a[key] == b[key] for key in ("block", "changed", "segments")
            )
            w = dict(
                map=map_name,
                candidate=a["uid"],
                ref=b["uid"],
                diff=diff,
                same_block=int(same_block),
            )
            effects[k].append(w)
            if same_block:
                effects[k + "_block"].append(w)

        for scale in ("1.0", "0.8"):
            row("bay_minus_rect_" + scale, pack[scale, "bay11"], pack[scale, "rect"])
        for name in ("rect", "bay11"):
            row("small_minus_large_" + name, pack["0.8", name], pack["1.0", name])
    return effects


def verify():
    tasks = manifest()
    for tag in ("reference_even4", "controlled_even4"):
        paired(tag, tasks)
    keys = set()
    values = []
    for tag in TAGS:
        value = audit_tag(tag, keys, sha(OUT / "axial11.so"))
        print(
            tag,
            value["rows"],
            value["archived"],
            value["rejections_flagged"],
            flush=True,
        )
        values.append(value)
    summary = dict(
        rows=sum(x["rows"] for x in values),
        accepted=sum(x["archived"] for x in values),
        flagged_rejections=sum(x["rejections_flagged"] for x in values),
        distinct=len(keys),
        commands=(
            sha(OUT / "logs" / "commands.txt")
            if (OUT / "logs" / "commands.txt").is_file()
            else None
        ),
    )
    write(OUT / "tables" / "reference_checks.csv", values)
    dump(OUT / "tables" / "reference_checks.json", summary)
    print(summary)


if __name__ == "__main__":
    verify()
