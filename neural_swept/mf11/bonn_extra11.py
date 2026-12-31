"""Third resolution and separate uncapped local trial. Preserve the first two tables."""

from pathlib import Path
from collections import Counter
import os, json, sys
from protocol import OUT, read, write, parallel, group
from bonn_bounds11 import lock, level, ROOT, S, review

T = json.loads(Path(__file__).with_suffix(".json").read_text())


def outer():
    assert lock()["tasks"] == T["input"]
    jobs = [(k, b, *T["level"]) for k in S["maps"] for b in S["footprints"]]
    v = parallel(level, jobs, min(3, int(os.environ.get("WORKERS", 2))))
    items = [r for p in v for r in p]
    assert len(items) == len(group(items, "uid", "part")) == T["all"]
    write(ROOT / "bounds_high.csv", items)
    print(Counter((r["part"], r["reason"]) for r in items), flush=True)


def exercise():
    from joint_trial11 import compare

    assert lock()["tasks"] == T["input"]
    compare("bonn_extra_window", "bonn", T, lock()["cases"]["repair"])
    rows = read(OUT / "bonn_extra_window.csv")
    print("maximum measured ms", max(float(r["ms"]) for r in rows), flush=True)
    if any(r["reason"] == "timeout" for r in rows):
        raise ValueError("numerical watchdog exceeded")


def classify(tag, more):
    # Join the verified trajectory and the three exclusion levels. A positive
    # collision-free trajectory must not contradict any negative certificate.
    review(tag, more)
    labels = {(r["uid"], r["part"]): r for r in read(ROOT / "bounds_high.csv")}
    matrix = read(ROOT / (tag + ".csv"))
    for rec in matrix:
        b = labels.pop((rec["uid"], rec["part"]))
        for k in (
            "front",
            "map",
            "name",
            "first",
            "last",
            "start_witness",
            "end_witness",
        ):
            assert rec[k] == b[k]
        rec["high"] = b["reason"]
        if rec["high"] == "separated":
            if rec["outcome"] in ["constructed", "fixed"]:
                raise ValueError(("contradiction", rec))
            rec["outcome"] = "separated"
        if (rec["high"] == "fixed") != (rec["outcome"] == "fixed"):
            raise ValueError("boundary mismatch")
    if labels:
        raise ValueError("missing cases")
    write(ROOT / (tag + "_high.csv"), matrix)
    summary = []
    for k in ("window", "route"):
        rows = [r for r in matrix if r["part"] == k and r["front"] != "endpoint"]
        for dim in ("all", "name", "map"):
            for (id,), part in (
                group(rows, dim).items() if dim != "all" else [(("all",), rows)]
            ):
                z = Counter(x["outcome"] for x in part)
                out = dict(
                    part=k,
                    dimension=dim,
                    kind=id,
                    n=len(part),
                    upper=len(part) - z["fixed"] - z["separated"],
                    **{j: z[j] for j in ["constructed", "open", "fixed", "separated"]}
                )
                summary.append(out)
                if dim == "all":
                    print(out, flush=True)
    write(OUT / "tables" / "bonn" / (tag + "_high.csv"), summary)


def archives():
    tags = {p.stem for p in (OUT / "dyadic_axial").glob("*.csv")}
    core = ["bonn_route", "bonn_window", "bonn_extra_window"]
    if not set(core) <= tags:
        raise ValueError("execute all primary experiments first")
    return sorted(
        tag
        for tag in tags
        if tag == "bonn_extra_window"
        or tag.endswith("_bonn_route")
        or tag.endswith("_bonn_window")
    )


if __name__ == "__main__":
    for op in sys.argv[1:]:
        if op == "outer":
            outer()
        elif op == "window":
            exercise()
        elif op == "book":
            classify("combined", archives())
        else:
            raise ValueError(op)
