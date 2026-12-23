"""按任务、方法、种子输出可审核记录。所有失败仍计入分母。"""

import argparse, json, re
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from report import gaps
from PIL import Image

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
parser.add_argument("--seed-one", action="store_true", help="仅检查种子 1 的五地图配对实验")
args = parser.parse_args()
d = args.directory
seeds = [1] if args.seed_one else [1, 7, 23]
folder = next((d / "batch").glob("*/runs.jsonl")).parent
runs = list(map(json.loads, (folder / "runs.jsonl").read_text().splitlines()))
results = []
for r in runs:
    f = folder / "runs" / r["run_id"]
    fields = "map_name robot_shape method_name random_seed executable failure_reason t_total_ms t_first_feasible_ms selected_candidate_index trajectory_duration_sec trajectory_length_m minimum_external_clearance_m smoothness_cost full_svsdf_call_count".split()
    m = {k: r[k] for k in fields}
    m["within"] = bool(
        r["executable"] and r["t_total_ms"] <= r["total_time_budget_sec"] * 1000
    )
    offsets = set(
        re.findall(
            "Topology Halton offset=(\\d+)",
            (folder / "logs" / (r["run_id"] + ".log")).read_text(errors="ignore"),
        )
    )
    if offsets:
        assert offsets == {str((r["random_seed"] - 1) * 997)}
    m["offset"] = int(next(iter(offsets))) if offsets else None
    trace = f / "swept.trace"
    if trace.exists():
        lines = [s.split() for s in trace.read_text().splitlines()]
        stats = [list(map(float, s[1:])) for s in lines if s[0] == "stats"]
        batches = [list(map(int, s[1:])) for s in lines if s[0] == "batch"]
        screens = [list(map(int, s[1:])) for s in lines if s[0] == "screen"]
        if screens:
            checks, evaluations, excluded = map(int, np.sum(screens, axis=0))
            m.update(screen_pairs=checks, screen_sdf=evaluations, box_skips=excluded)
        if stats:
            m.update(
                zip(
                    "geo geo_ms neural neural_ms fallback terms".split(),
                    np.sum(stats, axis=0)[:6].tolist(),
                )
            )
        if batches:
            m.update(
                zip(["batches", "skipped", "inside"], np.sum(batches, axis=0).tolist())
            )
        m["loaded"] = any(int(s[2]) for s in lines if s[0] == "candidate")
        m["strict_attempts"] = sum(s[0] == "strict_fallback" for s in lines)
        if m["map_name"] == "test" and m["executable"]:
            cells = np.ascontiguousarray(
                (
                    np.argwhere(
                        np.asarray(Image.open(d / "maps/test/map.pgm"))[::-1] < 100
                    )[:, ::-1]
                    + 0.5
                )
                * 0.05
            )
            tr = np.loadtxt(f / "trajectory.csv", delimiter=",", skiprows=1)
            m["gap_m"] = float(gaps(tr[:, 1:4], cells, 0.05).min())
            accepted = [s[1] for s in lines if s[0] == "accepted"]
            if accepted:
                coeff = np.array(
                    [
                        list(map(float, s[3:]))
                        for s in lines
                        if s[0] == "coeff" and s[1] == accepted[-1]
                    ]
                ).reshape(-1, 6, 3)
                m["min_knot_speed"] = float(
                    np.linalg.norm(coeff[1:, 1, :2], axis=1).min()
                )
                m["interior_stops"] = int(
                    (np.linalg.norm(coeff[1:, 1, :2], axis=1) < 1e-4).sum()
                )
    results.append(m)
(d / "metrics.jsonl").write_text("".join(json.dumps(m) + "\n" for m in results))
summary = {}
for name in sorted({r["method_name"] for r in results}):
    rs = [r for r in results if r["method_name"] == name]
    summary[name] = dict(
        count=len(rs),
        passed=sum(r["executable"] for r in rs),
        within=sum(r["within"] for r in rs),
        median_ms=float(np.median([r["t_total_ms"] for r in rs])),
        mean_ms=float(np.mean([r["t_total_ms"] for r in rs])),
        nn_used=sum(r.get("terms", 0) > 0 for r in rs),
        loaded=sum(r.get("loaded", False) for r in rs),
        strict=sum(r["full_svsdf_call_count"] for r in rs),
        inside=sum(r.get("inside", 0) for r in rs),
    )
print(summary)
(d / "summary.json").write_text(json.dumps(summary, indent=2))
expected = {
    (name, method, seed)
    for name in ("test", "bench_random_obstacles_seed1", "bench_dual_route",
                 "bench_narrow_door_180", "bench_l_corner_180")
    for method in ("geometric_selective", "neural_hybrid")
    for seed in seeds
}
actual = {(r["map_name"], r["method_name"], r["random_seed"]) for r in results}
if (actual != expected or len(results) != len(expected)
        or any(r["offset"] != (r["random_seed"] - 1) * 997 for r in results)):
    raise RuntimeError("Incomplete or unseeded experiment, see metrics.jsonl")
# 实际回放位置速度。使用第一版同一任务作为参考。
old = next(
    (Path(__file__).resolve().parents[1] / "results/smoke-javrk0sT/compare").glob(
        "*/runs.jsonl"
    ),
    None,
)
fig, ax = plt.subplots(2, 1, figsize=(10, 7), layout="constrained")
for file, label in [(old, "v1"), (folder / "runs.jsonl", "MINCO")]:
    if not file:
        continue
    r = next(
        a
        for a in map(json.loads, file.read_text().splitlines())
        if a["method_name"] == "neural_hybrid"
        and a["random_seed"] == 1
        and a["map_name"] == "test"
    )
    tr = np.loadtxt(
        file.parent / "runs" / r["run_id"] / "trajectory.csv", delimiter=",", skiprows=1
    )
    ax[0].plot(
        tr[:, 0],
        np.linalg.norm(tr[:, 4:6], axis=1),
        label=label + "   J = %.2f" % r["smoothness_cost"],
    )
ax[0].legend()
ax[0].set(
    xlabel="Time (s)",
    ylabel="Linear speed (m/s)",
    title="T shape   |   Same map and query",
)
maps = sorted({r["map_name"] for r in results})
for j, name in enumerate(summary):
    y = [
        np.median(
            [
                r["t_total_ms"]
                for r in results
                if r["map_name"] == m and r["method_name"] == name
            ]
        )
        for m in maps
    ]
    ax[1].bar(np.arange(len(maps)) + 0.35 * (j - 0.5), y, width=0.34, label=name)
ax[1].set_xticks(
    np.arange(len(maps)),
    [m.replace("bench_", "").replace("_180", "").replace("_seed1", "") for m in maps],
)
ax[1].set(
    yscale="log",
    ylabel="Median wall time (ms, log)",
    title="Paired trials   |   Halton offsets " + ", ".join(str((s - 1) * 997) for s in seeds),
)
ax[1].legend()
fig.savefig(d / "study.png", dpi=150)
