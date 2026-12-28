import sys, csv, json
from pathlib import Path

d = Path(sys.argv[1])
pair = Path((d / "phase0.log").read_text().splitlines()[0])
rows = []
reference = None
for name, target in [
    ("current_full", d / "original"),
    ("Top2", pair / "direct/batch"),
    ("MF1", pair / "regional/batch"),
]:
    (f,) = target.glob("*/runs.jsonl")
    keys = set()
    for row in map(json.loads, f.read_text().splitlines()):
        keys.add(
            tuple(row[k] for k in ["map_hash", "task_id", "robot_shape", "random_seed"])
        )
        rows.append(
            dict(
                method=name,
                within=int(
                    row["executable"]
                    and row["t_total_ms"] <= row["total_time_budget_sec"] * 1000
                ),
                **{
                    k: row[k]
                    for k in [
                        "map_name",
                        "robot_shape",
                        "random_seed",
                        "executable",
                        "t_total_ms",
                        "minimum_external_clearance_m",
                        "full_svsdf_call_count",
                        "failure_reason",
                    ]
                }
            )
        )
    if reference is not None:
        assert reference == keys
    reference = keys
with (d / "ros.csv").open("w") as fp:
    w = csv.DictWriter(fp, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
