"""Finite offline opportunity only. A method label chosen for a UID never runs online."""

from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from protocol import OUT, read, write

PLAN = json.loads(Path(__file__).with_suffix(".json").read_text())
ARMS = PLAN["arms"]
REF = ARMS.index(PLAN["incumbent"])


def solve(ok, cost, lower):
    """Minimize sum of one cost per row, with sum(success) >= lower.

    Start with the cheapest label without the constraint. Replace shortages
    at the smallest additional costs. A tied cost prefers a passing row.
    """
    ok = np.asarray(ok)
    cost = np.asarray(cost, float)
    if ok.shape != cost.shape or cost.ndim != 2 or not np.all(np.isin(ok, [0, 1])):
        raise ValueError("binary paired rows expected")
    if not np.all(np.isfinite(cost)) or np.any(cost < 0):
        raise ValueError("non-finite, missing or negative cost")
    if not 0 <= lower <= np.any(ok, axis=1).sum():
        raise ValueError("infeasible target")
    ix = np.arange(len(cost))
    failed = np.where(ok, np.inf, cost)
    passed = np.where(ok, cost, np.inf)
    a, b = failed.argmin(1), passed.argmin(1)
    extra = passed[ix, b] - failed[ix, a]
    good = extra <= 0
    if good.sum() < lower:
        good[np.argsort(extra, kind="stable")[:lower]] = True
    chosen = np.where(good, b, a)
    assert ok[ix, chosen].sum() >= lower
    return chosen


def sources(base, tag, count):
    data = {}
    for r in read(base / (tag + ".csv")):
        if r["method"] not in ARMS:
            continue
        key = (r["uid"], r["method"])
        if key in data or (int(r["success"]) and int(r.get("wrong") or 0)):
            raise ValueError(key)
        data[key] = r
    uids = sorted({uid for uid, k in data})
    if len(uids) != count or len(data) != len(ARMS) * count:
        raise ValueError("unpaired controls")

    def matrix(field, dtype=float):
        return np.array([[dtype(data[(uid, m)][field]) for m in ARMS] for uid in uids])

    return uids, dict(
        ok=matrix("success", int),
        ms=matrix("ms"),
        queries=matrix("queries"),
        map=matrix("map", str),
        name=matrix("name", str),
    )


def evaluate(r, choice, ix):
    ok = r["ok"][ix, choice]
    baseline = r["ok"][:, REF]
    result = dict(
        passed=ok.sum(),
        base=baseline.sum(),
        win=sum(ok > baseline),
        loss=sum(ok < baseline),
        net=(ok - baseline).mean(),
    )
    for price in PLAN["costs"]:
        data = r[price][ix, choice]
        same = r[price][:, REF]
        result[price] = data.mean()
        result["base_" + price] = same.mean()
        result["drop_" + price] = 1.0 - data.sum() / same.sum()
        result["allow_" + price] = (
            same.mean() * (1 - PLAN["thresholds"]["time" if price == "ms" else price])
            - data.mean()
        )
    return result


def report(replica=None, clocks=None):
    reports = []
    selections = []
    for clock, (split, count) in product(
        clocks or PLAN["clocks"], PLAN["splits"].items()
    ):
        tag = clock + "_" + split
        left, d = sources(OUT, tag, count)
        cases = {"oracle": d}
        if replica is not None:
            # Only the time-controlled arms occur in the external repeat.
            right, repeat = sources(replica, tag, count)
            if left != right or any(
                not np.array_equal(d[k], repeat[k]) for k in ("map", "name")
            ):
                raise ValueError("UID or support mismatch")
            cases["rescore"] = repeat
        ix = np.arange(count)
        ok = d["ok"]
        minimum = ok[:, REF].sum()
        total = ok.max(axis=1).sum()
        goals = dict(
            union=total,
            equal=minimum,
            ni=minimum - int(count * PLAN["thresholds"]["noninferiority"]),
        )
        for rule, cost in product(PLAN["rules"], PLAN["costs"]):
            goal = goals[rule]
            choice = solve(ok, d[cost], goal)
            for i, x in enumerate(choice):
                selections.append(
                    dict(tag=tag, uid=left[i], rule=rule, price=cost, selected=ARMS[x])
                )
            for mode, values in cases.items():
                metrics = evaluate(values, choice, ix)
                hist = Counter(ARMS[x] for x in choice)
                reports.append(
                    dict(
                        tag=tag,
                        n=count,
                        rule=rule,
                        price=cost,
                        mode=mode,
                        needed=goal,
                        **metrics,
                        **{"choice_" + m: hist[m] for m in ARMS}
                    )
                )
                print(
                    tag,
                    mode,
                    rule,
                    cost,
                    metrics["passed"],
                    metrics["base"],
                    round(metrics["drop_ms"], 4),
                    round(metrics["drop_queries"], 4),
                    flush=True,
                )
    if replica is None:
        folder = OUT / "tables"
    else:
        folder = OUT / "replication" / "references"
    write(folder / "solver_oracle.csv", reports)
    write(folder / "solver_oracle_labels.csv", selections)


def test():
    rng = np.random.default_rng(12103)
    trials = 0
    for n in range(1, 7):
        a = 3
        ix = np.arange(n)
        order = np.array(list(product(range(a), repeat=n)))
        for k in range(55):
            ok = rng.integers(0, 2, size=(n, a))
            if k == 0:
                ok[:] = 0
            if k == 1:
                ok[:] = 1
            cost = rng.integers(0, 5, size=ok.shape)
            if k % 2:
                cost = cost + rng.random(size=cost.shape)
            values = cost[ix, order].sum(1)
            passed = ok[ix, order].sum(1)
            for lower in range(1 + max(passed)):
                chosen = solve(ok, cost, lower)
                assert (
                    abs(cost[ix, chosen].sum() - min(values[passed >= lower])) < 1.0e-10
                )
                trials += 1
    for success, work, target in [
        ([[0]], [[0]], 1),
        ([[1]], [[np.inf]], 1),
        ([[1]], [[np.nan]], 0),
        ([[2]], [[0]], 0),
    ]:
        try:
            solve(success, work, target)
        except ValueError:
            pass
        else:
            raise ValueError("invalid test")
    print("exact agreement with exhaustive search", trials)


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        test()
    elif sys.argv[1:] == ["report"]:
        report()
    elif len(sys.argv) == 3 and sys.argv[1] == "rescore":
        report(Path(sys.argv[2]).resolve(strict=True), ["controlled"])
    else:
        raise SystemExit("test | report | rescore PATH")
