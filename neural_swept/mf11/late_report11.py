"""Extend the evidence table without replacing the first frozen analysis."""

from postmath11 import *
from pathlib import Path
import itertools

SPECS = json.loads((DEFAULT / "common11.json").read_text())
TRANSFER = json.loads((DEFAULT / "transfer11.json").read_text())
CLOCK = json.loads((DEFAULT / "oneclock11.json").read_text())
K.extend(
    v
    for v in "veto_ms provisional_ms before_veto_ms veto_near_ms veto_hull_ms veto_dense_ms veto_interval_ms veto_dynamic_ms veto_polygons veto_scheduled veto_fallback veto_hull_calls veto_doubt veto_dense_exact veto_interval veto_leaves veto_level".split()
    if v not in K
)
K.extend(
    v
    for v in "slice_ms pre_ms searches pricing mask_words corner_fails flat_path portal_runs stencil_transitions diagonal_tests hypothesis_ms".split()
    if v not in K
)


def suites():
    a = {}

    def register(prefix, splits, pairs):
        for field in splits.split():
            a[prefix + "_" + field] = pairs

    register(
        "angle",
        "dev",
        [("bucket", "axial"), ("lift", "bucket"), ("union", "lift"), ("full", "union")],
    )
    register(
        "wave",
        "dev original unseen sealed ros2",
        [
            ("bucket", "heap"),
            ("bucket", "axial"),
            ("lift", "bucket"),
            ("hybrid", "axial"),
            ("hybrid", "bucket"),
        ],
    )
    register("door", "dev original unseen sealed", [("cut", "axial")])
    register("batch", "dev", [("batch", "axial"), ("gate", "batch")])
    register("common", "dev original unseen sealed ros2 city", SPECS["primary"])
    register("stripe", "dev ros2", [("packed", "dense")])
    register("bi", "dev ros2", [("twin", "dense"), ("shift", "twin")])
    for prefix in ("cell", "cell_diag"):
        register(
            prefix,
            "fine ros2",
            [
                ("phase1", "phase2"),
                ("raster", "phase1"),
                ("corners", "raster"),
                ("hybrid", "raster"),
                ("hybrid", "phase2"),
            ],
        )
    register(
        "traverse",
        "ros2",
        [("hybrid", "raster"), ("symmetry", "raster"), ("corners", "raster")],
    )
    register(
        "runs",
        "fine ros2",
        [
            ("row", "regular"),
            ("light", "corners"),
            ("retry", "light"),
            ("retry", "regular"),
        ],
    )
    for prefix in ("range", "range_diag"):
        register(prefix, "fine ros2", [("more", "retry"), ("twice", "more")])
    register(
        "shadow",
        "fine ros2",
        [
            ("sweep", "full"),
            ("sweep", "none"),
            ("sweep", "once"),
            ("four", "sweep"),
            ("turn", "sweep"),
        ],
    )
    for prefix, sets in [("flat", "fine ros2"), ("flat_diag", "ros2")]:
        register(
            prefix,
            sets,
            [
                ("detour", "original"),
                ("compress", "original"),
                ("expand", "compress"),
                ("fixed", "compress"),
                ("detour", "fixed"),
            ],
        )
    for x in ["window", "route"]:
        a["transfer_" + x] = TRANSFER[x + "_comparisons"]
    checks = "dev original sealed unseen ros2 city"
    register("veto", checks, [("checked", "nearest")])
    register("together", checks, [("shared", "checked")])
    register(
        "oneclock",
        "dev original sealed city ros2 rosplus",
        CLOCK["contrasts"] + [["detour", "gate"], ["detour", "B2"]],
    )
    return a


def record(tag, pairs):
    data = load([tag])
    methods = {r["method"] for r in data}
    pairs = [(x, y) for x, y in pairs if x in methods and y in methods]
    assert pairs, tag
    evidence(tag, [tag], pairs)
    costs = []
    for (m,), v in sorted(group(data, "method").items()):
        assert not any(int(w.get("wrong") or 0) for w in v if int(w["success"]))
        for label, subset in [
            ("all", v),
            ("approved", [r for r in v if int(r["success"])]),
            ("rejected", [r for r in v if not int(r["success"])]),
        ]:
            if not subset:
                continue
            metrics = metrics11(subset)
            # Counts are NOT equivalent FLOPs: preserve them as separate units.
            keys = "queries review_pairs integer_pairs area_checks portal_pairs graph_edges attempts steps constraints".split()
            metrics.update({k: arr(subset, k, 0).mean() for k in keys})
            metrics["summed_pairs"] = sum(
                metrics[k] for k in ("queries", "review_pairs", "integer_pairs")
            )
            t = arr(subset, "ms")
            ext = t + arr(subset, "audit_ms", 0)
            count = arr(subset, "over", 0)
            metrics.update(
                through_p99=np.percentile(ext, 99),
                max_over=count.max(),
                over_count=int(np.sum(count > 0)),
                over_given_timeout=(
                    float(count[count > 0].mean()) if (count > 0).any() else 0.0
                ),
            )
            costs.append(dict(tag=tag, method=m, cohort=label, **metrics))
    write(TABLES / tag / "costs.csv", costs)
    return [r for r in costs if r["cohort"] == "all"]


def main():
    tags = suites()
    selected = sys.argv[1:] or list(tags)
    allrows = []
    for t in selected:
        allrows.extend(record(t, tags[t]))
    if len(selected) != len(tags):
        return
    write(TABLES / "extension_costs.csv", allrows)
    leaderboard = []
    for directory in sorted(TABLES.glob("*/summary.csv")):
        family = directory.parent.name
        f = directory.with_name("frontier.json")
        if not f.exists():
            continue
        for r in read(directory):
            if r.get("dataset") != "all":
                continue
            criteria = json.loads(f.read_text())
            r.update(protocol=family)
            for metric, choice in criteria.items():
                if not isinstance(choice, list):
                    continue
                if len(choice) and isinstance(choice[0], dict):
                    choice = [x.get("method") for x in choice]
                r["pareto_" + metric] = int(r["method"] in choice)
            leaderboard.append(r)
    write(TABLES / "extended_leaderboard.csv", leaderboard)


if __name__ == "__main__":
    main()
