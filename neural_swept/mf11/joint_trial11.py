"""One per-trajectory GEOS cover vs separate pass on a matched CPU clock."""

import json, sys
from pathlib import Path
from collections import Counter
import numpy as np
from protocol import OUT, group, write, read
from oneclock11 import startup, execute, control, paired11
from subcover_trial11 import report

P = json.loads(Path(__file__).with_name("jointcover11.json").read_text())


def attempt(g, sc, name, k, cap):
    method = k.removesuffix("_joint")
    if method.endswith("_joint"):
        raise ValueError(k)
    review = "joint" if k != method else "chords"
    if method == "refine_wide":
        from controlled11 import backend

        return execute(g, sc, name, method, cap, verification=review, backend=backend)
    return execute(g, sc, name, method, cap, verification=review)


def compare(tag, split, config, n, *, run=attempt):
    methods = config["methods"]
    contrasts = config["contrasts"]
    startup([m.removesuffix("_joint") for m in methods])
    spec = dict(experiment=config, pilot=P)
    if "refine_wide" in methods:
        from controlled11 import DESIGN, SPEC

        spec.update(control=DESIGN, reference=SPEC)
    if split == "even4":
        from even4 import design

        spec.update(even4=design)
    paired11.compare(
        tag,
        split,
        False,
        methods,
        config["cap"],
        config["seed"],
        run,
        control,
        stamp=spec,
        population=n,
    )
    report(tag, contrasts)
    agreement = []
    counters = []
    changes = []
    rows = read(OUT / (tag + ".csv"))
    for (arm,), records in sorted(group(rows, "method").items()):
        keys = "veto_hull_calls veto_polygons veto_level veto_joint_fallback veto_leaves veto_ms veto_joint_ms veto_near_ms veto_hull_ms veto_dynamic_ms ms audit_ms queries area_ms review_pairs integer_pairs".split()
        totals = {k: np.mean([float(r.get(k) or 0) for r in records]) for k in keys}
        selected = [r for r in records if r.get("veto_code")]
        totals.update(
            veto_count=len(selected),
            denied=sum(r["veto_code"] != "ok" for r in selected),
        )
        counters.append(dict(method=arm, n=len(records), **totals))
    for method, ref in contrasts:
        summary = Counter()
        for (uid,), states in sorted(group(rows, "uid").items()):
            v = {k["method"]: k for k in states}
            x, y = v[method], v[ref]
            a, b = int(x["success"]), int(y["success"])
            summary["common"] += a * b
            summary["win"] += a > b
            summary["loss"] += a < b
            same = x["coef_sha"] == y["coef_sha"]
            summary["same"] += a * b and same
            summary["unexpected"] += a != b and "timeout" not in (
                x["reason"],
                y["reason"],
            )
            if a != b or a * b and not same:
                changes.append(
                    dict(
                        method=method,
                        ref=ref,
                        uid=uid,
                        reason=x["reason"],
                        reason_ref=y["reason"],
                        diff=a - b,
                        ms=x["ms"],
                        ref_ms=y["ms"],
                        coef=x["coef_sha"],
                        coef_ref=y["coef_sha"],
                    )
                )
        print(tag, method, summary, flush=True)
        agreement.append(dict(method=method, ref=ref, **summary))
    root = OUT / "tables" / tag
    write(root / "identity.csv", agreement)
    write(root / "changes.csv", changes)
    write(root / "counters.csv", counters)
    # Additional replay with the prior pair of separate GEOS vetoes.
    from test_jointcover11 import replay

    replay(split, tag, {name for name in methods if name.endswith("_joint")})


if __name__ == "__main__":
    for op in sys.argv[1:]:
        if op == "dev":
            compare("jointcover_dev", "dev", P, P["n"])
        else:
            test = json.loads(Path(__file__).with_suffix(".json").read_text())
            params = test["cohorts"][op]
            compare("jointcover_" + op, op, {**test, **params}, params["n"])
