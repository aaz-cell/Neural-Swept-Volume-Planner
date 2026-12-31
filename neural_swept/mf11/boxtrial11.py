"""All methods share one cap and the full independent checks. No extra attempt."""

import sys
import junction11 as j
from sweepbox11 import boxes

SPEC = dict(
    version="11.95",
    protocol=j.sha(j.config),
    tag="junction_boxes",
    population=1137,
    methods=[
        "gate",
        "swing",
        "gate_box",
        "centred_box",
        "swing_box",
        "B2_box",
        "C6_box",
    ],
    contrasts=[
        ["swing_box", "swing"],
        ["gate_box", "gate"],
        ["swing_box", "gate_box"],
        ["swing_box", "centred_box"],
        ["centred_box", "gate_box"],
        ["swing_box", "B2_box"],
        ["swing_box", "C6_box"],
    ],
    cap=35,
    seed=119501,
    scope="Diagnostic even-2 repeated queries. Only the GEOS traversal changes for box suffix.",
)


def execute(g, sc, name, m, cap):
    key = m.removesuffix("_box")
    return j.oneclock11.execute(
        g,
        sc,
        name,
        key,
        cap,
        backend=j.backend,
        verification="shared" if m == key else "boxes",
    )


def run(s=SPEC, source=j.stream, split="junction"):
    j.startup([k.removesuffix("_box") for k in s["methods"]])
    j.paired11.compare(
        s["tag"],
        split,
        False,
        s["methods"],
        s["cap"],
        s["seed"],
        execute,
        j.oneclock11.control,
        stamp=s,
        source=source,
        population=s["population"],
    )


def report(s=SPEC):
    from late_report11 import record
    import inference11

    record(s["tag"], s["contrasts"])
    tests = inference11.compute(s["tag"], s["contrasts"])
    largest = 0.0
    for i, r in enumerate(sorted(tests, key=lambda s: s["cluster_p"])):
        largest = max(largest, r["cluster_p"] * (len(tests) - i))
        r["cluster_holm"] = min(1.0, largest)
    j.write(j.OUT / "tables" / s["tag"] / "map_signs.csv", tests)
    v = []
    for k, part in j.group(
        j.read(j.OUT / (s["tag"] + ".csv")), "method", "dataset", "name"
    ).items():
        m, d, n = k
        r = [x for x in part if x.get("junction_result")]
        ok = sum(int(x["success"]) for x in part)
        v.append(
            dict(
                method=m,
                dataset=d,
                name=n,
                n=len(part),
                ok=ok,
                eligible=len(r),
                added=sum(int(x["success"]) for x in r),
                accepted_shifts=sum(
                    int(x["success"])
                    for x in r
                    if int(x.get("junction_shifts") or 0) > 0
                ),
                deadline=sum(x["reason"] == "timeout" for x in part),
                intervals=sum(int(x.get("veto_box_count") or 0) for x in part),
                excluded=sum(int(x.get("veto_box_excluded") or 0) for x in part),
            )
        )
    j.write(j.OUT / s["tag"] / "subgroups.csv", v)


if __name__ == "__main__":
    for op in sys.argv[1:]:
        {"run": run, "report": report}[op]()
