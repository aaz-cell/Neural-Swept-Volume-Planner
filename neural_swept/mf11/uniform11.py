"""Supplementary shared-predicate timing. Do not replace the first timing table."""

from functools import partial
import json
from pathlib import Path
import sys
from oneclock11 import SPEC, execute, startup, paired11, control
from protocol import OUT, read, write, group

TEST = json.loads(Path(__file__).with_suffix(".json").read_text())
tag = TEST["tag"]


def run():
    methods = TEST["methods"]
    if methods != SPEC["methods"] or TEST["ms"] != SPEC["cap_ms"]:
        raise ValueError("changed original comparison")
    startup(methods)
    solve = partial(execute, verification="shared")
    paired11.compare(
        tag,
        "original",
        False,
        methods,
        TEST["ms"],
        TEST["start"],
        solve,
        control,
        stamp=TEST,
        population=TEST["n"],
    )


def report():
    from late_report11 import record
    import inference11

    record(tag, TEST["primary"])
    tests = inference11.compute(tag, TEST["primary"])
    largest = 0.0
    for i, r in enumerate(sorted(tests, key=lambda s: s["cluster_p"])):
        largest = max(largest, r["cluster_p"] * (len(tests) - i))
        r["cluster_holm"] = min(1.0, largest)
    root = OUT / "tables" / tag
    write(root / "map_signs.csv", tests)
    # This check links measurements, not costs. Do not interpret cross-run
    # differences as the isolated effect of a new predicate (see together11).
    origin = {(v["method"], v["uid"]): v for v in read(OUT / "oneclock_original.csv")}
    status = []
    for v in read(OUT / (tag + ".csv")):
        k = v["method"], v["uid"]
        w = origin.pop(k)
        if any(w[t] != v[t] for t in ("name", "map", "dataset", "front")):
            raise ValueError(k)
        a, b = bool(int(v["success"])), bool(int(w["success"]))
        status.append(
            dict(
                method=k[0],
                uid=k[1],
                accepted=int(a),
                both=int(a and b),
                same=int(a and b and w["coef_sha"] == v["coef_sha"]),
                rescued=int(a and not b),
                lost=int(b and not a),
                timed=int(a != b and "timeout" in (w["reason"], v["reason"])),
                former_reason=w["reason"],
                current_reason=v["reason"],
            )
        )
    if origin or len(status) != len(TEST["methods"]) * TEST["n"]:
        raise ValueError("not the same workload")
    write(root / "link.csv", status)
    counts = [
        dict(
            method=m,
            n=len(rows),
            **{
                key: sum(r[key] for r in rows)
                for key in ("accepted", "both", "same", "rescued", "lost", "timed")
            }
        )
        for (m,), rows in sorted(group(status, "method").items())
    ]
    write(root / "link_counts.csv", counts)
    print("uniform", [(v["method"], v["accepted"]) for v in counts], flush=True)


if __name__ == "__main__":
    for op in sys.argv[1:]:
        {"run": run, "report": report}[op]()
