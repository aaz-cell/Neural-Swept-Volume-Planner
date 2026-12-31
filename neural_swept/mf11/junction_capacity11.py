"""Remove the online cutoff from the entire junction workload.

The same graph size bound remains in force. This follow-up diagnoses the
trajectory family and cannot retroactively change any 35 ms decision.
"""

from collections import Counter
from pathlib import Path
import sys

from junction11 import (
    design,
    config,
    stream,
    execute,
    startup,
    oneclock11,
    paired11,
    OUT,
    root,
    read,
    write,
    sha,
    group,
    tag,
)

key = "junction_capacity"
spec = dict(
    version="11.94",
    protocol=sha(config),
    methods=["gate", "centred", "swing"],
    contrasts=[["swing", "gate"], ["centred", "gate"], ["swing", "centred"]],
    guard_ms=120000,
    seed=119401,
    reason="post hoc, identical node budgets. Never restore timed failures.",
)


def run():
    startup(spec["methods"])
    n = sum(v["front"] == "repair" for v in read(root / "tasks.csv"))

    def measured(*args):
        r, p = execute(*args)
        if (
            r["reason"] == "timeout"
            or r.get("junction_code") == -1
            or r["ms"] > spec["guard_ms"]
        ):
            raise RuntimeError("diagnostic watchdog")
        return r, p

    paired11.compare(
        key,
        "junction",
        False,
        spec["methods"],
        spec["guard_ms"],
        spec["seed"],
        measured,
        oneclock11.control,
        stamp=spec,
        source=stream,
        population=n,
    )


def report():
    from late_report11 import record

    record(key, spec["contrasts"])
    attempts = [r for r in read(OUT / (tag + ".csv")) if r["method"] in spec["methods"]]
    original = {(r["uid"], r["method"]): r for r in attempts}
    reference = {r["uid"]: r for r in attempts if r["method"] == "gate"}
    rows = []
    for r in read(OUT / (key + ".csv")):
        uid, method = r["uid"], r["method"]
        same = original.pop((uid, method))
        assert all(same[k] == r[k] for k in ("dataset", "name", "map"))
        rows.append(
            dict(
                uid=uid,
                dataset=r["dataset"],
                name=r["name"],
                map=r["map"],
                method=method,
                default_35=reference[uid]["reason"],
                reason_35=same["reason"],
                success_35=int(same["success"]),
                attempt_35=int(bool(same.get("first_stop"))),
                result_35=int(same.get("junction_result") or 0),
                reason=r["reason"],
                success=int(r["success"]),
                attempt=int(bool(r.get("first_stop"))),
                result=int(r.get("junction_result") or 0),
                code=r.get("junction_code"),
                shifts=r.get("junction_shifts"),
                ms=r["ms"],
                queries=r["queries"],
            )
        )
    assert not original
    write(root / "additional_diagnosis.csv", rows)
    groups = group(rows, "uid")
    wins = Counter()
    for (u,), trial in groups.items():
        have = {v["method"] for v in trial if v["success"]}
        assert set(v["method"] for v in trial) == set(spec["methods"])
        wins[",".join(sorted(have)) or "none"] += 1
    for m in spec["methods"]:
        trial = [r for r in rows if r["method"] == m]
        summary = Counter(
            (r["reason_35"], r["reason"]) for r in trial if r["attempt_35"]
        )
        print(m, len(trial), sum(r["success"] for r in trial), summary)
    print("memberships", wins)
    write(
        root / "joint_memberships.csv",
        [dict(methods=k, n=v) for k, v in sorted(wins.items())],
    )


if __name__ == "__main__":
    for op in sys.argv[1:]:
        {"run": run, "report": report}[op]()
