"""Full historical repair population under K, work and cold wall-clock controls."""

from functools import partial
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from protocol import OUT, BASES, SAFE, group, write, read, sha
from common11 import common
from oneclock11 import execute, control
from paired11 import compare, dataset, check_lock
from trial11 import startup

SPEC = json.loads(Path(__file__).with_suffix(".json").read_text())
TAGS = tuple("resource_" + v for v in SPEC["arms"])


def restricted(grid, task, name, method, cap, *, k, allowance):
    if method.startswith("fast_"):
        return common(
            grid, task, name, "base", cap, k=k, quota=allowance, proposal=method
        )
    return common(grid, task, name, method, cap, k=k, quota=allowance)


def arm(which):
    k, quota, cap, cohort = SPEC["arms"][which]
    methods = SPEC["methods"][cohort]
    allowance = np.inf if quota is None else quota
    solve = partial(restricted, k=k, allowance=allowance)

    def run(grid, sc, name, m, deadline):
        r, plan = execute(grid, sc, name, m, deadline, backend=solve)
        # The cap includes the call to the original solver, diagnostics are logged
        # afterwards. A proposal rejected by the clock never becomes a plan.
        if m != "gate" and int(r.get("steps", 0)) > k:
            raise ValueError((which, m, "excess outer corrections"))
        n = int(r.get("queries", 0))
        r["quota_excess"] = max(0, n - allowance)
        r["unit"] = "sdf+extra+calls" if m in BASES else "entity"
        if r["quota_excess"] and (plan is not None or r["success"]):
            raise ValueError((which, m, "overspent plan"))
        if which != "timed" and (r["reason"] == "timeout" or r["ms"] > deadline):
            raise RuntimeError((which, m, "diagnostic watchdog changed result"))
        if plan is not None:
            if m != "gate" and not np.array_equal(plan.durations, sc[2]):
                raise ValueError("changed time basis")
            if not (r["lower"] >= SAFE and r["integer_code"] == 1 and r["success"]):
                raise ValueError("unverified output")
        return r, plan

    return methods, cap, run


def identity(sc):
    return hashlib.sha256(b"".join(x.tobytes() for x in sc[1:])).hexdigest()


def check():
    # Select the first raw development example from each family before solving.
    check_lock()
    cases = {}
    for _, g, items in dataset("dev"):
        for meta, sc in items:
            if sc is not None:
                cases.setdefault(meta["dataset"], (g, meta, sc))
        if len(cases) == 6:
            break
    if len(cases) != 6:
        raise ValueError(cases.keys())
    records = []
    startup(SPEC["methods"]["full"] + SPEC["methods"]["placements"])
    for d, (g, meta, sc) in cases.items():
        initial = identity(sc)
        name = meta["name"]
        for test in SPEC["arms"]:
            methods, cap, run = arm(test)
            for m in methods:
                r, p = run(g, sc, name, m, cap)
                if p is not None:
                    control(g, sc, name, m, r, p)
                assert initial == identity(sc)
                if test == "k8" and m in BASES + ("base", "gate"):
                    old, traj = execute(g, sc, name, m, cap)
                    if traj is not None:
                        control(g, sc, name, m, old, traj)
                    assert (
                        r["reason"] == old["reason"] and r["success"] == old["success"]
                    )
                    if r["success"]:
                        assert np.array_equal(traj.coefficients, p.coefficients)
                        assert np.array_equal(traj.durations, p.durations)
                records.append(
                    dict(
                        uid=meta["uid"],
                        dataset=d,
                        method=m,
                        arm=test,
                        seed=SPEC["seed"],
                        **{
                            k: r.get(k)
                            for k in [
                                "success",
                                "ms",
                                "reason",
                                "lower",
                                "steps",
                                "queries",
                                "quota_excess",
                            ]
                        }
                    )
                )
        try:
            common(g, sc, name, "gate", 35, k=4)
        except ValueError:
            pass
        else:
            raise AssertionError("variable support included in matched K")
    write(OUT / "resource_checks.csv", records)
    print(
        "checks",
        len(records),
        "families",
        len(cases),
        "passed",
        sum(v["success"] for v in records),
    )


def full(keys):
    for test in keys:
        methods, cap, run = arm(test)
        startup(methods)
        compare(
            "resource_" + test,
            "original",
            False,
            methods,
            cap,
            SPEC["seed"],
            run,
            control,
            stamp=SPEC,
        )


def report():
    from late_report11 import record

    rows = []
    for tag in TAGS:
        records = read(OUT / (tag + ".csv"))
        methods = {v["method"] for v in records}
        test = tag.split("_")[1]
        k, quota, cap, cohort = SPEC["arms"][test]
        if methods != set(SPEC["methods"][cohort]):
            raise ValueError((tag, methods))
        costs = record(tag, SPEC["comparisons"])
        indexed = {a["method"]: a for a in costs}
        for (m,), data in sorted(group(records, "method").items()):
            assert len(data) == len({r["uid"] for r in data}) == 3050
            excess = np.array([int(r["quota_excess"]) for r in data])
            good = np.array([int(r["success"]) for r in data], bool)
            assert not excess[good].any()
            assert all(r["reason"] == "query" for r, x in zip(data, excess) if x)
            r = indexed[m]
            rows.append(
                dict(
                    arm=test,
                    method=m,
                    denominator=len(data),
                    k=k if m != "gate" else None,
                    cap=cap if test == "timed" else None,
                    quota=quota,
                    unit=data[0]["unit"],
                    steps=r["steps"],
                    success=int(good.sum()),
                    p95=r["p95"],
                    ms=r["ms"],
                    spent=r["queries"],
                    over=int(np.sum(excess > 0)),
                    average_over=excess[excess > 0].mean() if excess.any() else 0.0,
                    worst_over=excess.max(),
                    archive_ms=r["audit"],
                    digest=sha(OUT / (tag + ".csv")),
                )
            )
        print(
            test,
            {r["method"]: r["success"] for r in rows if r["arm"] == test},
            flush=True,
        )
    write(OUT / "tables/resource.csv", rows)


if __name__ == "__main__":
    for op in sys.argv[1:]:
        if op == "check":
            check()
        elif op == "full":
            full(SPEC["arms"])
        elif op == "report":
            report()
        elif op in SPEC["arms"]:
            full([op])
        else:
            raise ValueError(op)
