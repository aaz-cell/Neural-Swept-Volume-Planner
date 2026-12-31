"""Comparing like with like, including screening work in addition to exact pair queries."""

import json, sys
from pathlib import Path
import numpy as np
from protocol import OUT, group, write, read

PLAN = json.loads(Path(__file__).with_suffix(".json").read_text())


def report(name, comparisons):
    from late_report11 import record
    import inference11

    record(name, comparisons)
    rows = inference11.compute(name, comparisons)
    p = 0.0
    for i, w in enumerate(sorted(rows, key=lambda v: v["cluster_p"])):
        p = max(p, w["cluster_p"] * (len(rows) - i))
        w["cluster_holm"] = min(1.0, p)
    write(OUT / "tables" / name / "map_signs.csv", rows)


def accounting(name):
    details = read(OUT / (name + ".csv"))
    totals = []
    keys = [
        "queries",
        "review_pairs",
        "integer_pairs",
        "portal_pairs",
        "review_cells",
        "review_poses",
        "broad_cells",
        "broad_occupied",
        "tested",
        "skipped",
        "direction_pairs",
        "veto_hull_calls",
        "ms",
        "audit_ms",
        "area_ms",
        "active",
        "constraints",
        "steps",
        "area_checks",
        "veto_ms",
    ]
    for (method,), part in sorted(group(details, "method").items()):
        for (dataset,), items in list(sorted(group(part, "dataset").items())) + [
            (("all",), part)
        ]:
            work = {k: np.array([float(z.get(k) or 0) for z in items]) for k in keys}
            # Different per-pair operations. Present components separately.
            work["pairs_three"] = (
                work["queries"] + work["review_pairs"] + work["integer_pairs"]
            )
            work["inclusive"] = work["ms"] + work["audit_ms"]
            totals.append(
                dict(
                    method=method,
                    dataset=dataset,
                    n=len(items),
                    **{k: a.mean() for k, a in work.items()}
                )
            )
    write(OUT / "tables" / name / "counters.csv", totals)
    for r in read(OUT / "tables" / name / "identity.csv"):
        if int(r["same"]) != int(r["common"]) or int(r.get("unexpected") or 0) > 0:
            print("PRESERVE NON-CLOCK DIFFERENCE", r)


def measured(split):
    from subcover11 import compare, PARAM

    tag = "subcover_" + split
    config = dict(pilot=PARAM, specification=PLAN, cap=PLAN["cap"])
    if split == "even4":
        from even4 import design

        config["design"] = design
    compare(
        tag,
        split,
        PLAN["arms"],
        PLAN["contrasts"],
        PLAN["seed"],
        PLAN["sizes"][split],
        config,
    )
    accounting(tag)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        if key == "dev":
            accounting("subcover_dev")
        else:
            measured(key)
