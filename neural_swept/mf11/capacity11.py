"""No-censor repeat of each controlled optimizer. Release criteria are unchanged."""

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from controlled11 import DESIGN, SPEC, measure, paired11, recheck, report, startup
from protocol import OUT, group, read, write

PLATE = json.loads(Path(__file__).with_suffix(".json").read_text())
TAGS = ["capacity_" + a for a in PLATE["population"]]


def measured(g, sc, name, method, cap):
    r, plan = measure(g, sc, name, method, cap)
    if r["reason"] == "timeout" or r.get("initial") == "timeout" or r["ms"] >= cap:
        raise RuntimeError((method, "measurement censored by diagnostic watchdog"))
    if plan is not None:
        if method in PLATE["fixed"] and not np.array_equal(plan.durations, sc[2]):
            raise ValueError((method, "support time changed"))
        if not (r["integer_code"] == 1 and r["veto_code"] == "ok"):
            raise ValueError((method, "independent gate"))
    return r, plan


def study(split):
    n = PLATE["population"][split]
    tag = "capacity_" + split
    spec = dict(setup=PLATE, controls=DESIGN, solver=SPEC)
    if split == "even4":
        from even4 import design

        spec["scale_design"] = design
    startup(PLATE["arms"])
    paired11.compare(
        tag,
        split,
        False,
        PLATE["arms"],
        PLATE["watchdog_ms"],
        PLATE["trial_seed"],
        measured,
        recheck,
        stamp=spec,
        population=n,
    )
    report(tag, PLATE["contrasts"])


def analyse(split):
    name = "capacity_" + split
    runs = read(OUT / (name + ".csv"))
    summary, details = [], []
    for control in ("controlled_", "reference_"):
        saved = {
            (v["uid"], v["method"]): v for v in read(OUT / (control + split + ".csv"))
        }
        for (kind,), rows in sorted(group(runs, "method").items()):
            if (rows[0]["uid"], kind) not in saved:
                continue
            counts = Counter()
            for x in rows:
                uid = x["uid"]
                y = saved[uid, kind]
                assert all(x[k] == y[k] for k in ("uid", "map", "dataset", "name"))
                a, b = int(x["success"]), int(y["success"])
                if x["reason"] == "timeout":
                    raise ValueError((name, uid, kind))
                if a * b and x["coef_sha"] != y["coef_sha"]:
                    counts["different"] += 1
                counts["joint"] += a * b
                counts["uncapped"] += a
                counts["online"] += b
                counts["gain"] += a > b
                counts["loss"] += a < b
                counts["timeout"] += y["reason"] == "timeout"
                counts["non_time"] += a != b and y["reason"] != "timeout"
                if a != b or a * b and x["coef_sha"] != y["coef_sha"]:
                    details.append(
                        dict(
                            source=control + split,
                            method=kind,
                            uid=uid,
                            dataset=x["dataset"],
                            name=x["name"],
                            map=x["map"],
                            online=b,
                            uncapped=a,
                            online_reason=y["reason"],
                            reason=x["reason"],
                            online_ms=y["ms"],
                            diag_ms=x["ms"],
                            online_record=y["coef_sha"],
                            uncapped_record=x["coef_sha"],
                        )
                    )
            summary.append(
                dict(source=control + split, method=kind, n=len(rows), **counts)
            )
    write(OUT / "tables" / name / "clock_changes.csv", details)
    write(OUT / "tables" / name / "clock_counts.csv", summary)
    print(split, "clock comparison", len(summary), len(details), flush=True)


def test():
    from clock11 import dataset
    from resource11 import identity

    startup(PLATE["arms"])
    freq = Counter()
    for _, g, items in dataset("dev"):
        for meta, sc in items:
            if sc is None or freq[meta["dataset"]]:
                continue
            h = identity(sc)
            for m in PLATE["arms"]:
                r, p = measured(g, sc, meta["name"], m, PLATE["watchdog_ms"])
                assert identity(sc) == h and bool(r["success"]) == (p is not None)
                if p is not None:
                    recheck(g, sc, meta["name"], m, r, p)
                    assert r["success"]
                try:
                    measured(g, sc, meta["name"], m, 1.0e-10)
                except RuntimeError as exc:
                    if "watchdog" not in str(exc):
                        raise
                else:
                    raise ValueError("watchdog did not invalidate a censored decision")
                freq[meta["dataset"]] += 1
        if len(freq) == 6:
            break
    if len(freq) != 6 or min(freq.values()) != len(PLATE["arms"]):
        raise ValueError(freq)
    print("paired arms, immutable inputs, deliberately expired watchdog", freq)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "test":
            test()
        else:
            study(arg)
            analyse(arg)
