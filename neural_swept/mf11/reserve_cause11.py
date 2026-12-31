"""Separate fixed-endpoint upper bounds from interior shortfalls.

Source coordinates, exact dyadic controls and the additional threshold
brackets are read only. No rejected trajectory can affect a pass count.
"""

from fractions import Fraction as Q
import math
from collections import Counter
from pathlib import Path
import sys
from protocol import OUT, read, write, partition
from clock11 import dataset
import reserve11 as R

require = R.require
# Allowed coordinate error epsilon, radial body displacement at most
# sqrt(2)*epsilon+R*epsilon. The independent verifier disallows R >= 1.
SHIFT = math.ceil(3 * R.U * R.P["EPS"])


def endpoint(grid, body, pts):
    record = {"ceiling_um": "", "restricting_side": "", "entity": ""}
    hi = len(R.levels)
    for which, v in enumerate(pts):
        v = tuple(map(Q, v))
        for marker, d, error in R.D["shape"](body, [v], grid, padding=R.ceiling):
            while hi and R.D["below"](marker, d, error + SHIFT, R.thresholds[hi - 1]):
                hi -= 1
                record = dict(
                    ceiling_um=R.levels[hi], restricting_side=which, entity=marker
                )
    return record


def tests():
    z = R.P["ZERO"]
    air = ([bytearray(12) for _ in range(12)], R.U, 12 * R.U, 12 * R.U, False, z)
    radius = max(Q(x) for x, y in R.P["LOCK"]["bodies"]["long"])

    def line(d):
        return radius + Q(d), Q(2), Q(0)

    cases = 0
    for i, k in enumerate(R.levels):
        exact = Q(90000 + k, 1000000)
        for offset in (-2, -1, 0, 1):
            picked = endpoint(
                air, "long", [line(1), line(exact + Q(2 * offset, 1000000))]
            )
            expected = k if offset < 0 else (R.levels + [""])[i + 1]
            require(picked["ceiling_um"] == expected, "wall margin")
            require(
                picked["restricting_side"] == (1 if expected != "" else ""), "endpoint"
            )
            cases += 1
        for delta in [0, -Q(1, 10**8)]:
            picked = endpoint(air, "long", [line(exact + delta)])
            require(picked["ceiling_um"] == (R.levels + [""])[i + 1], "PVA tolerance")
            cases += 1
    print("endpoint/tolerance checks", cases, flush=True)


def census(split):
    records = {}
    for _, g, items in dataset(split):
        pitch = round(R.U * Q(g.r))
        h, w = g.a.shape
        require(
            max(h, w) * abs(R.U * Q(g.r) - pitch) < 16 and not g.origin[2],
            "map precision",
        )
        grid = (
            tuple(row.tobytes() for row in g.a),
            pitch,
            w * pitch,
            h * pitch,
            g.discs,
            tuple(map(Q, g.origin)),
        )
        for info, task in items:
            if task is None:
                continue
            name, q, _, _ = task
            b = partition(name)[0].tolist()
            if name == "bay11":
                from even5 import plan

                require(plan.design[name] == b, "outline mismatch")
                R.P["LOCK"]["bodies"].setdefault(name, b)
            require(R.P["LOCK"]["bodies"][name] == b, "outline mismatch")
            uid = info["uid"]
            require(uid not in records, "duplicate")
            records[uid] = dict(
                uid=uid, body=name, **endpoint(grid, name, (q[0], q[-1]))
            )
    return records


def outcome(data, uid, method, level, cert):
    row = cert.get((uid, method))
    bound = data[uid]["ceiling_um"]
    limited = bound != "" and int(bound) <= level
    if row is None:
        return "not_released"
    if int(row["lower_um"]) >= level:
        require(not limited, "proof contradicted by endpoint")
        return "proved"
    if row["upper_um"] == "" or int(row["upper_um"]) > level:
        require(not limited, "uncertain despite endpoint upper bound")
        return "uncertain"
    if limited:
        return "fixed"
    if row["knots_upper_um"] != "" and int(row["knots_upper_um"]) <= level:
        return "breakpoint"
    return "interior_witness"


def analyse(split):
    tag = "reserve_" + split
    by_uid = census(split)
    root = OUT / "tables" / tag
    inp = read(OUT / (tag + ".csv"))
    arms = sorted({r["method"] for r in inp})
    require(len(arms) == 4 and set(by_uid) == {r["uid"] for r in inp}, "inputs")
    keys = {(r["uid"], r["method"]) for r in inp if int(r["success"])}
    records = read(OUT / "portable" / tag / "checks.csv")
    cert = {(r["uid"], method): r for r in records for method in r["arms"].split(",")}
    require(set(cert) == keys, "replay differs from nominal")
    write(root / "endpoint_bound.csv", [by_uid[u] for u in sorted(by_uid)])
    groups = {r["uid"]: r["dataset"] for r in inp}
    table = []
    delim = (
        lambda u, l: by_uid[u]["ceiling_um"] != "" and int(by_uid[u]["ceiling_um"]) <= l
    )
    for level in R.levels:
        for scene in ["all", *sorted(set(groups.values()))]:
            tasks = [u for u in by_uid if scene == "all" or groups[u] == scene]
            count = sum(delim(u, level) for u in tasks)
            for method in arms:
                reason = Counter(outcome(by_uid, u, method, level, cert) for u in tasks)
                table.append(
                    dict(
                        split=split,
                        dataset=scene,
                        extra_um=level,
                        total=len(tasks),
                        fixed_any=count,
                        upper_bound=len(tasks) - count,
                        method=method,
                        **{
                            k: reason[k]
                            for k in (
                                "not_released",
                                "proved",
                                "fixed",
                                "breakpoint",
                                "interior_witness",
                                "uncertain",
                            )
                        }
                    )
                )
    totals = {
        (r["category"], int(r["extra_um"]), r["method"]): int(r["proven"])
        for r in read(root / "margin_counts.csv")
        if r["split"] in ("all", "dataset")
    }
    require(
        totals
        == {(r["dataset"], r["extra_um"], r["method"]): r["proved"] for r in table},
        "marginal totals",
    )
    write(root / "reserve_cause.csv", table)
    for r in table:
        if r["dataset"] == "all" and r["extra_um"] == 20000:
            print(r, flush=True)


if __name__ == "__main__":
    tests()
    for split in sys.argv[1:]:
        analyse(split)
