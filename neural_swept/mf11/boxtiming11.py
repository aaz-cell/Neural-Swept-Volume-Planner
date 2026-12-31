"""Paired end-to-end cost of box exclusion. Secondary MF10 regression study."""

from pathlib import Path
import json, sys
from oneclock11 import startup, execute, paired11, control
from protocol import OUT, read, write, group
from sweepbox11 import boxes

test = json.loads(Path(__file__).with_suffix(".json").read_text())
tag = test["tag"]


def timed(g, sc, name, m, cap):
    return execute(
        g,
        sc,
        name,
        m.removesuffix("_shared"),
        cap,
        verification="shared" if m.endswith("_shared") else "boxes",
    )


def run():
    methods = test["methods"]
    startup([k.removesuffix("_shared") for k in methods])
    paired11.compare(
        tag,
        "original",
        False,
        methods,
        test["cap"],
        test["seed"],
        timed,
        control,
        stamp=test,
        population=test["population"],
    )


def report():
    from late_report11 import record
    import inference11

    record(tag, test["contrasts"])
    checks = inference11.compute(tag, test["contrasts"])
    largest = 0.0
    for i, r in enumerate(sorted(checks, key=lambda x: x["cluster_p"])):
        largest = max(largest, r["cluster_p"] * (len(checks) - i))
        r["cluster_holm"] = min(1.0, largest)
    write(OUT / "tables" / tag / "map_signs.csv", checks)
    data = read(OUT / (tag + ".csv"))
    records = []
    for (u,), part in group(data, "uid").items():
        ref = {v["method"]: v for v in part}
        for alt in test["methods"]:
            if not alt.endswith("_shared"):
                continue
            src = alt.removesuffix("_shared")
            a = ref[src]
            b = ref[alt]
            common = int(a["success"]) * int(b["success"])
            same = common * int(a["coef_sha"] == b["coef_sha"])
            records.append(
                dict(
                    uid=u,
                    dataset=a["dataset"],
                    map=a["map"],
                    method=src,
                    common=common,
                    same=same,
                    box_reason=a["reason"],
                    original_reason=b["reason"],
                    delta=int(a["success"]) - int(b["success"]),
                    delta_ms=float(a["ms"]) - float(b["ms"]),
                    polygons=a.get("veto_polygons"),
                    previous=b.get("veto_polygons"),
                    excluded=a.get("veto_box_excluded"),
                    checked=a.get("veto_box_count"),
                )
            )
    write(OUT / "tables" / tag / "pair_cost.csv", records)


if __name__ == "__main__":
    for op in sys.argv[1:]:
        {"run": run, "report": report}[op]()
