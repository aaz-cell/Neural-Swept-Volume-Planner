"""Shared-success quality, post-hoc budgets and actual missed continuation opportunities."""

from online9 import *


def compare():
    rows = table("main")
    data = {(r["seed"], r["sel"], r["key"]): r for r in rows if r["total"] == "8"}
    ref = {k: r for (k, a, b), r in data.items() if (a, b) == ("7", "Long")}
    out = []
    for a, b in primary:
        d = [(x, data[k, str(a), b]) for k, x in ref.items()]
        common = [(x, y) for x, y in d if x["success"] == y["success"] == "1"]
        redo = [(x, y) for x, y in d if y["decisions"] == "3"]
        rec = dict(
            sel=a,
            key=b,
            common=len(common),
            restart=len(redo),
            continued_would_pass=sum(x["success"] == "1" for x, y in redo),
        )
        for metric in [
            "jerk",
            "length",
            "lateral",
            "clearance",
            "lower",
            "queries",
            "ms",
        ]:
            rec[metric + "_delta"] = np.mean(
                [float(y[metric]) - float(x[metric]) for x, y in common]
            )
        for cap in [5, 10, 15, 20, 35]:
            rec["post_" + str(cap)] = sum(
                y["success"] == "1" and float(y["ms"]) <= cap for x, y in d
            )
        out.append(rec)
    write("same_success", out)
    trace = table("progress")
    prev = {}
    rows = []
    for x in trace:
        k = x["seed"], x["selector"]
        elapsed_ms = float(x["ms"]) - prev.get(k, 0.0)
        prev[k] = float(x["ms"])
        rows.append(
            dict(
                seed=k[0],
                selector=k[1],
                h=x["h"],
                ms=elapsed_ms,
                drop_per_ms=float(x["actual"]) / elapsed_ms if elapsed_ms > 0 else "",
            )
        )
    write("efficiency", rows)


if __name__ == "__main__":
    compare()
