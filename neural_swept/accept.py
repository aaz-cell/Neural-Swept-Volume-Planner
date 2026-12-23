"""检查真实运行原始记录，失败即非零退出。"""

import json, sys
from pathlib import Path

root = Path(sys.argv[1])


def run(name):
    (path,) = list((root / name).glob("*/runs.jsonl"))
    (row,) = list(map(json.loads, path.read_text().splitlines()))
    print(
        name, row["planner_status"], row["failure_reason"], row["full_svsdf_call_count"]
    )
    return row


data = {
    r["method_name"]: r
    for r in map(json.loads, (root / "report/metrics.jsonl").read_text().splitlines())
}
assert len(data) == 5 and all(r["executable"] for r in data.values())
assert data["full_strict"]["full_svsdf_call_count"] > 0
for name in ["neural_hybrid", "neural_selective"]:
    r = data[name]
    assert (
        r["model_loaded"]
        and r["neural_used"]
        and r["recall"] == 1
        and 0 < r["variable_ratio"] < 1
    )
    assert r["sampled_polygon_cell_gap_m"] > 0
assert not data["geometric_selective"]["neural_used"]
assert run("channel")["executable"]
assert run("blocked")["planner_status"] == "NO_PATH"
assert run("missing")["executable"]
trace = next((root / "missing").glob("*/runs/*/swept.trace")).read_text()
stats = next(l.split() for l in trace.splitlines() if l.startswith("stats "))
assert int(stats[3]) == 0 and int(stats[5]) > 0 and int(stats[6]) == 0
assert run("fault")["full_svsdf_call_count"] > 0
assert (
    "strict_fallback" in next((root / "fault").glob("*/runs/*/swept.trace")).read_text()
)
print("PASS")
