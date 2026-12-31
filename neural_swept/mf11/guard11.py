"""Protect shortened routes using full-horizon checks within a shared clock.

All arms run the same continuous checks even when no chord is proposed. The
online phase sees no status from paired11's additional archival veto.
"""

from pathlib import Path
import time, json, sys
import numpy as np
from protocol import OUT, Grid, SAFE, pin, partition, read, group, write
from confirm11 import shapes
from solid11 import Solid
from front11 import profile
from route11 import full_audit
from phase11 import strategy
from pull11 import dag, summary
from bands_route11 import measure, run

S = json.loads(Path(__file__).with_suffix(".json").read_text())


def safe_path(g, apply, s, p, cap, *, check=full_audit):
    start = time.perf_counter()
    ep = p[[0, -1]].copy()
    candidate, stats = dag(s, p, cap) if apply else (p, {})
    reduced = len(candidate) < len(p)
    stats.update(
        reduced=int(reduced),
        knots_in=len(p),
        checked_raw=0,
        checked_short=0,
        guard_ms=0.0,
        guard_checks=0,
        restored=0,
    )
    # At most one rollback. Each path must pass on its own coefficients.
    for curve, kind in (
        [(candidate, "short"), (p, "raw")] if reduced else [(p, "raw")]
    ):
        if (time.perf_counter() - start) * 1000 >= cap:
            break
        stats["checked_" + kind] = 1
        tick = time.perf_counter()
        c, t = profile(curve)
        reason, proof = check(g, s.body, c, t, ep)
        stats["guard_checks"] += 1
        stats["guard_ms"] += (time.perf_counter() - tick) * 1000.0
        stats["guard_" + kind] = reason
        if reason != "ok":
            continue
        if proof.get("lower", -1.0) < SAFE:
            raise ValueError("unchecked candidate")
        stats.update(
            restored=int(kind == "raw" and reduced),
            knots_out=len(curve),
            guard_code="ok",
            guard_lower=proof["lower"],
        )
        if (time.perf_counter() - start) * 1000 < cap:
            return curve, stats
    stats.update(knots_out=0, guard_code="refused")
    return None, stats


def solve(g, task, name, kind, cap, *, selector=strategy):
    shortened = kind.startswith("compact_")
    arm = kind.removeprefix("compact_")

    def process(s, p, remaining):
        return safe_path(g, shortened, s, p, remaining)

    r, plan = measure(g, task, name, arm, cap, strategy=selector, reducer=process)
    if plan is not None:
        assert (
            r["guard_code"] == "ok"
            and r["guard_lower"] >= SAFE
            and r["integer_code"] == 1
        )
    return r, plan


def tests():
    pin()
    shapes()
    g = Grid(np.zeros((32, 42), bool), 0.15).setup()
    b = partition("rect")[0]
    s = Solid(b, g, gate=2)
    p = np.array([[1.0, 1.0, 0.0], [1.2, 2.0, 0.0], [3.0, 3.0, 0.0]])

    def refuse(*unused):
        return "unresolved", None

    def only_raw(g, b, c, t, ep):
        if len(t) < 2:
            return refuse()
        return full_audit(g, b, c, t, ep)

    cases = []
    for f, expect in [(full_audit, 2), (only_raw, 3), (refuse, 0)]:
        q, r = safe_path(g, True, s, p, 500.0, check=f)
        assert (q is None and expect == 0) or (
            len(q) == expect and r["restored"] == int(expect == 3)
        )
        cases.append(r)
    assert safe_path(g, True, s, p, 0.0)[0] is None
    assert safe_path(g, False, s, p, 500.0, check=refuse)[0] is None
    task = (0, np.array([6, 7]), np.array([20, 20]), 3.0)
    for name in S["control"]:
        r, y = solve(g, task, "rect", name, 500.0)
        assert (
            y is not None
            and r["success"]
            and r["guard_ms"] > 0.0
            and r["integer_ms"] > 0
        )
        r, y = solve(g, task, "rect", name, 0.0001)
        assert y is None and not r["success"] and r["reason"] == "timeout"
    write(OUT / "guard_tests.csv", cases)
    print("Two paths, one clock: shortcut / rollback / unresolved / late tested")


def audit(tag):
    summary(tag)
    result = []
    for (method,), trials in group(
        [r for r in read(OUT / (tag + ".csv")) if r["front"] != "endpoint"], "method"
    ).items():
        good = [r for r in trials if r["success"] == "1"]
        assert all(
            r["guard_code"] == "ok"
            and float(r["guard_lower"]) >= SAFE
            and r["integer_code"] == "1"
            and float(r["audit_ms"]) > 0
            and not int(r["wrong"])
            for r in good
        )
        record = dict(method=method, n=len(trials), ok=len(good))
        for key in ["checked_short", "checked_raw", "guard_checks", "restored"]:
            record[key] = sum(int(r.get(key) or 0) for r in trials)
        record.update(
            guard_ms=np.mean([float(r.get("guard_ms") or 0) for r in trials]),
            after_rollback=sum(int(r.get("restored") or 0) for r in good),
            unresolved=sum(r.get("guard_short") == "unresolved" for r in trials),
        )
        result.append(record)
    write(OUT / "tables" / tag / "stages.csv", result)
    print("restored", [(x["method"], x["after_rollback"]) for x in result], flush=True)


if __name__ == "__main__":
    for split in sys.argv[1:]:
        if split == "test":
            tests()
        else:
            run(split, S, solve, "guard")
            audit("guard_" + split + "_route")
