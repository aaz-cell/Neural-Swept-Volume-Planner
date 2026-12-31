"""Score the requested MF11 targets without selecting methods from outcomes.

Run after verify_book11.py.  The local ceiling uses fixed whole-window time
and boundary states.  The route protocol permits changing intermediate times.
The independent point simulation and training distributions stay separate.
"""

from collections import Counter
import json
from protocol import OUT, read, write, dump


def require(flag, key):
    if not flag:
        raise ValueError(key)


def summary(test, name, group="all"):
    records = read(OUT / "tables" / test / "summary.csv")
    [r] = [x for x in records if x["method"] == name and x["dataset"] == group]
    return r


def evaluate():
    root = OUT / "tables"
    book = json.loads((root / "book.json").read_text())
    require(
        book["checks"] > 0 and book["classification"]["local"]["feasible"] == 2645,
        "independent proof totals",
    )
    counts = Counter(
        x["dataset"] for x in read(OUT / "closure.csv") if x["outcome"] == "feasible"
    )
    counts["all"] = sum(counts.values())
    rows = []
    scope = {}

    def score(id, test, method, n, minimum, ideal=None, group="all"):
        measurement = summary(test, method, group)
        require(int(measurement["n"]) == n, (id, "population"))
        ok = int(measurement["ok"])
        limit = (
            counts[group]
            if test == "oneclock_original"
            else 3123 if test in ("route_total", "wave_original") else n
        )
        if test == "oneclock_original" or test in ("route_total", "wave_original"):
            require(ok <= limit, (id, "more successes than feasible", ok, limit))
        val = ok / n
        record = dict(
            target=id,
            test=test,
            method=method,
            dataset=group,
            metric="fraction",
            passed=ok,
            n=n,
            value=val,
            comparison=">=",
            threshold=minimum,
            achieved=int(val >= minimum),
            ideal=ideal,
            ideal_achieved=None if ideal is None else int(val >= ideal),
        )
        if limit < n:
            record.update(
                fixed_problem_ceiling=limit,
                unrecovered=limit - ok,
                max_remaining_pp=100 * (limit - ok) / n,
            )
        rows.append(record)

    score(1, "eval_independent", "fast_bandcoarse-2", 1600, 0.81, 0.85)
    for j, (group, n, threshold, ideal) in enumerate(
        [
            ("all", 3050, 0.45, 0.60),
            ("barn", 274, 0.75, 0.85),
            ("room", 844, 0.45, None),
            ("maze", 860, 0.40, None),
            ("random", 716, 0.30, None),
            ("street", 306, 0.50, None),
            ("nav", 50, 0.40, None),
        ]
    ):
        score(2 + j, "oneclock_original", "gate", n, threshold, ideal, group)
    score(9, "route_total", "expand", 3295, 0.30, 0.45)
    score("9-separate-front", "wave_original", "bucket", 3295, 0.30, 0.45)
    sample = summary("oneclock_original", "gate")
    for j, stat, threshold in [(10, "ms", 15), (11, "p95", 35)]:
        value = float(sample[stat])
        rows.append(
            dict(
                target=j,
                test="oneclock_original",
                method="gate",
                dataset="all",
                metric=stat,
                value=value,
                n=3050,
                comparison="<=",
                threshold=threshold,
                achieved=int(value <= threshold),
            )
        )
    point = summary("cross_original", "solid_cut")
    bad, n = [float(point[f]) for f in ("first_leak", "passed_points")]
    require(bad.is_integer() and n.is_integer(), "point event counts")
    bad, n = int(bad), int(n)
    require(0 <= bad <= n <= 3050 and n > 0, "point control")
    rows.append(
        dict(
            target=12,
            test="cross_original",
            method="solid_cut",
            dataset="all",
            metric="initial_witness_given_point",
            value=bad / n,
            violating=bad,
            n=n,
            comparison="<",
            threshold=0.15,
            achieved=int(bad / n < 0.15),
        )
    )
    scope["clock"] = (
        "oneclock_original/gate. Independent GEOS and interval checks in 35 ms. Archival replay separate and veto-only."
    )
    scope["safety"] = dict(
        goal=[13, 14],
        audited=book["checks"],
        distinct=book["distinct_grid_body_trajectory"],
        refused_flags=book["rejected_flags"],
        evidence="verify_book11.py requires archived set = strict successes = positive integer certificates",
    )
    learning = []
    for x in read(root / "cluster_sensitivity.csv"):
        if not x["tag"].startswith("risk_") or x["ref"] != "full":
            continue
        checks = ["gain_3pp_lower", "time_15_lower", "query_25_lower"]
        learning.append(
            dict(
                target=15,
                test=x["tag"],
                method=x["method"],
                ref=x["ref"],
                interval_condition_met=int(any(int(x[f]) for f in checks)),
                **{
                    f: x[f]
                    for f in checks
                    + [
                        "n",
                        "gain",
                        "gain_lo",
                        "gain_hi",
                        "time_reduction",
                        "time_reduction_lo",
                        "query_reduction",
                        "query_reduction_lo",
                        "ni_1pp",
                        "clusters",
                    ]
                }
            )
        )
    require(
        len(learning) == 12 and len({(r["test"], r["method"]) for r in learning}) == 12,
        "four groups, three seeds",
    )
    scope["learning"] = (
        "The reference is the same full eight-step solver. All three seeds are shown separately. The two synthetic groups do not certify performance on public maps. Intervals are marginal, not simultaneous."
    )
    write(root / "targets.csv", rows)
    write(root / "learning_targets.csv", learning)
    dump(root / "target_scope.json", scope)
    print(
        "Goals below numerical targets",
        [(r["target"], r["dataset"]) for r in rows if not r["achieved"]],
    )
    print(
        "Learning check by model and study",
        [(x["method"], x["test"]) for x in learning if x["interval_condition_met"]],
    )


if __name__ == "__main__":
    evaluate()
