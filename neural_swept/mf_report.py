"""Check paired runs and count all network calls, including rejected predictions."""

import json, sys
from pathlib import Path
from collections import Counter
import statistics


def summarize(d, enabled):
    (batch,) = (d / "batch").glob("*/runs.jsonl")
    rows = {}
    for row in map(json.loads, batch.read_text().splitlines()):
        tr = batch.parent / "runs" / row["run_id"] / "swept.trace"
        key = (row["map_hash"], row["task_id"], row["random_seed"], row["robot_shape"])
        assert key not in rows
        c = Counter()
        for line in tr.read_text().splitlines():
            s = line.split()
            if not s:
                continue
            c[s[0]] += 1
            if s[0] == "mf1":
                assert int(s[6]) == (row["robot_shape"] == "l_shape")
                c.update(
                    dict(
                        zip(
                            ["reuse", "ambiguous", "available", "selected", "adjusted"],
                            map(int, s[1:6]),
                        )
                    )
                )
            elif s[0] == "stats":
                c["accepted_queries"] += int(s[3])
                c["fallback"] += int(s[5])
                c["geometry"] += int(s[1])
            elif s[0] == "top2":
                c["forward_rows"] += int(s[1])
            elif s[0] == "regional":
                c["checked_pairs"] += int(s[1])
                c["pruned_pairs"] += int(s[2])
        assert c["stats"] > 0 and c["mf1"] == int(enabled) * c["stats"]
        assert (
            c["forward_rows"]
            == 2 * (c["accepted_queries"] + c["fallback"])
            == 2 * (c["checked_pairs"] - c["pruned_pairs"])
        )
        assert c["selected"] <= c["available"] and c["ambiguous"] <= c["fallback"]
        rows[key] = (c, row["t_total_ms"])
    total = sum((v[0] for v in rows.values()), Counter())
    report = {
        k: total[k]
        for k in [
            "reuse",
            "ambiguous",
            "available",
            "selected",
            "adjusted",
            "accepted_queries",
            "fallback",
            "geometry",
            "forward_rows",
            "checked_pairs",
            "pruned_pairs",
        ]
    }
    report["median_ms"] = statistics.median(v[1] for v in rows.values())
    return rows.keys(), report


if __name__ == "__main__":
    d = Path(sys.argv[1])
    a, base = summarize(d / "direct", False)
    b, mf = summarize(d / "regional", True)
    assert a == b and len(a) == 5
    assert (d / "direct/inputs.sha256").read_bytes() == (
        d / "regional/inputs.sha256"
    ).read_bytes()
    report = dict(top2=base, mf1=mf)
    (d / "mf_report.json").write_text(json.dumps(report, indent=2))
    print(report)
