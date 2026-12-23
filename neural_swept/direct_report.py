"""仅统计模型特征构造阶段的真实 SDF 调用。外层检测和精查另计。"""

from pathlib import Path
import sys, json, statistics

d = Path(sys.argv[1])
keys = (
    "map_name",
    "random_seed",
    "executable",
    "t_total_ms",
    "smoothness_cost",
    "minimum_external_clearance_m",
    "full_svsdf_call_count",
)
maps = set()
variants = (
    ("direct", "regional") if (d / "regional").exists() else ("residual", "direct")
)
for variant in variants:
    (file,) = (d / variant / "batch").glob("*/runs.jsonl")
    rows = []
    for run in map(json.loads, file.read_text().splitlines()):
        r = {k: run[k] for k in keys}
        trace = file.parent / "runs" / run["run_id"] / "swept.trace"
        lines = [s.split() for s in trace.read_text().splitlines()]
        flags = [s for s in lines if s[0] == "feature_sdf"]
        stats = [s for s in lines if s[0] == "stats"]
        assert len(flags) == len(stats) > 0 and all(
            int(s[2]) == (variant != "residual") for s in flags
        )
        r["feature_sdf"] = sum(int(s[1]) for s in flags)
        if variant != "residual":
            assert r["feature_sdf"] == 0
        for col, k in enumerate(
            ("geo", "geo_ms", "queries", "net_ms", "fallback", "terms"), 1
        ):
            r[k] = sum(float(s[col]) for s in stats)
        if variant == "regional":
            counts = [s for s in lines if s[0] == "regional"]
            assert len(counts) == len(stats)
            r["checked"] = sum(int(s[1]) for s in counts)
            r["pruned"] = sum(int(s[2]) for s in counts)
            assert r["checked"] - r["pruned"] == r["queries"] + r["fallback"]
            r["critical_logged"] = sum(s[0] == "critical" for s in lines)
        r["within"] = bool(
            r["executable"] and r["t_total_ms"] <= run["total_time_budget_sec"] * 1000
        )
        rows.append(r)
    current = {(r["map_name"], r["random_seed"]) for r in rows}
    assert len(current) == len(rows) == 5 and (not maps or maps == current)
    maps = current
    (d / variant / "metrics.json").write_text(json.dumps(rows, indent=2))
    print(
        variant,
        "median_ms",
        statistics.median(r["t_total_ms"] for r in rows),
        {
            k: sum(r[k] for r in rows)
            for k in (
                "executable",
                "within",
                "feature_sdf",
                "queries",
                "terms",
                "net_ms",
                "fallback",
                "full_svsdf_call_count",
            )
        },
    )
