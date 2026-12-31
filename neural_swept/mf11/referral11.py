"""Handoff experiment from an actual C6 point success after solid rejection.

The two continuation mechanisms share the same total count, clock and terminal
checks. No access to previous experimental outcomes inside the live solve.
"""

import sys, json
from dataclasses import replace
from pathlib import Path
from functools import partial
from collections import Counter
import numpy as np
from protocol import OUT, read, write, group, partition, legacy, old, key, load, coeff
from common11 import common, exchange, now, ms
from oneclock11 import execute, control, paired11, startup
from subcover_trial11 import report
from repair11 import cfg

T = json.loads(Path(__file__).with_suffix(".json").read_text())


def handoff(g, sc, conf, *, carry, repair=legacy.repair, solve=exchange):
    start = now()
    r, c = repair(sc, "C6", conf.cap, conf.steps, conf.quota)
    count = int(r["steps"])
    info = dict(
        legacy_ms=r["ms"],
        legacy_inside=r["audit_ms"],
        legacy_steps=count,
        point_ok=int(r["success"]),
        point_calls=int(r["queries"]),
        point_lower=r.get("lower"),
        point_clearance=r.get("clearance"),
        called=0,
        corrected=0,
        feedback_ms=0.0,
        feedback_steps=0,
        preceding="point_" + r["reason"],
    )
    r.update(area_ms=0.0, area_checks=0)
    if c is not None:
        assert r["success"] and 0 <= count <= conf.steps
        tic = now()
        status, lo, hi, n = g.review_trajectory(partition(sc[0])[0], c, sc[2])
        work = ms(tic)
        info["preceding"] = status
        r.update(
            grid_lower=lo,
            grid_upper=hi,
            lower=lo,
            clearance=hi,
            area_lower=lo,
            area_upper=hi,
            grid_calls=n,
            grid_reason=status,
            area_checks=1,
            area_ms=work,
        )
        if status != "ok":
            incoming = c
            c = None
            r.update(success=0, reason="grid_" + status)
            left = conf.cap - ms(start)
            if left > 0 and conf.steps > count:
                tic = now()
                local = replace(
                    conf,
                    steps=conf.steps - count,
                    cap=left,
                    quota=conf.quota - r["queries"],
                )
                u, c = solve(g, sc, local, initial=incoming if carry else None)
                info.update(
                    called=1,
                    carry=int(carry),
                    feedback_ms=ms(tic),
                    feedback_steps=u["steps"],
                    corrected=int(u["success"]),
                    handoff_inner=u["ms"],
                    handoff_review=u["audit_ms"],
                )
                r = {
                    **u,
                    **{
                        k: r.get(k, 0) + u.get(k, 0)
                        for k in [
                            "steps",
                            "queries",
                            "area_checks",
                            "area_ms",
                            "events",
                            "model_ms",
                            "qp_ms",
                            "audit_ms",
                            "features",
                            "inference",
                        ]
                    },
                    "grid_reason": status,
                    "grid_calls": n,
                    "grid_lower": lo,
                    "grid_upper": hi,
                }
    elapsed = ms(start)
    r.update(info, ms=elapsed, over=max(0.0, elapsed - conf.cap))
    assert r["steps"] == count + info["feedback_steps"] and r["steps"] <= conf.steps
    if elapsed > conf.cap:
        r.update(success=0, reason="timeout")
        c = None
    return r, c


def backend(g, sc, name, kind, cap):
    if kind in ("resume", "reset"):
        solver = partial(handoff, carry=kind == "resume")
        return common(g, sc, name, "base", cap, k=T["max_steps"], fixed_backend=solver)
    return common(g, sc, name, kind, cap, k=T["max_steps"])


def attempt(g, sc, name, kind, cap):
    return execute(g, sc, name, kind, cap, verification="joint", backend=backend)


def tests():
    from common11 import Fused
    from block import joints

    startup(["C6", "base", "gate"])
    job = next(u for u in old.spec() if u[0] == "barn" and int(u[1]) == 0)
    g, batch = load(job)
    m, sc = batch[0]
    name, q, t, _ = sc
    test = cfg("fast_base", steps=8, cap=1000.0)
    row, c = legacy.repair(sc, "C6", 1000)
    assert c is not None and np.max(abs(c - coeff(q, t))) > 1e-8
    for carry in (True, False):
        logs = []

        def observe(g, sc, conf, initial):
            trial = []
            r, w = exchange(g, sc, conf, trace=trial, initial=initial)
            logs.append((trial, conf.steps, conf.cap))
            return r, w

        r, p = handoff(Fused(g), sc, test, carry=carry, solve=observe)
        assert len(logs) == 1
        trial, n, allow = logs[0]
        assert r["point_ok"] and r["called"] and r["preceding"] == "witness"
        assert n == test.steps - row["steps"] and 0 < allow < test.cap
        assert np.array_equal(trial[0]["c"], c if carry else coeff(q, t))
        assert r["success"] and p is not None
        r, p = attempt(g, sc, name, "resume" if carry else "reset", 1000)
        assert r["steps"] <= 8 and r["success"] and p and r["lower"] >= 0.09
    r, p = handoff(Fused(g), sc, replace(test, steps=row["steps"]), carry=True)
    assert not r["success"] and not r["called"] and p is None
    for z in [c[:-1], c + 1, c * np.nan]:
        try:
            exchange(Fused(g), sc, test, initial=z)
        except ValueError:
            continue
        raise AssertionError("missing input check")
    for k in T["methods"]:
        r, p = attempt(g, sc, name, k, 1e-9)
        assert r["reason"] == "timeout" and not r["success"] and p is None
    print("handoff starts, splice, step, veto and deadline checks passed", flush=True)


def summaries(tag):
    report(tag, T["contrasts"])
    rows = read(OUT / (tag + ".csv"))
    sums = []
    for (method,), arms in group(rows, "method").items():
        if method != "gate":
            assert all(int(r["steps"]) <= T["max_steps"] for r in arms)
        for cause, z in [("all", arms)] + [
            (k[0], v) for k, v in group(arms, "preceding").items() if k[0]
        ]:
            rec = dict(method=method, entry=cause, n=len(z))
            for k in ("success", "called", "corrected", "point_ok", "wrong"):
                rec[k] = sum(int(r.get(k) or 0) for r in z)
            for k in (
                "steps",
                "feedback_steps",
                "legacy_steps",
                "ms",
                "feedback_ms",
                "legacy_inside",
                "audit_ms",
                "queries",
            ):
                rec[k] = np.mean([float(r.get(k) or 0) for r in z])
            rec["timeouts"] = sum(r["reason"] == "timeout" for r in z)
            sums.append(rec)
    write(OUT / "tables" / tag / "handoff.csv", sums)
    cond = []
    for (uid,), a in group(rows, "uid").items():
        x = {r["method"]: r for r in a}
        z = [x[t] for t in ("resume", "reset")]
        both = all(int(r["called"]) for r in z)
        if both:
            assert (
                len({(r["legacy_steps"], r["preceding"], r["point_calls"]) for r in z})
                == 1
            )
            cond.append(
                dict(
                    uid=uid,
                    map=a[0]["map"],
                    dataset=a[0]["dataset"],
                    entry=z[0]["preceding"],
                    spent=z[0]["legacy_steps"],
                    **{k: int(r["success"]) for k, r in x.items()}
                )
            )
    write(OUT / "tables" / tag / "shared.csv", cond)
    print(
        "common transfers", len(cond), Counter((x["resume"], x["reset"]) for x in cond)
    )


def run(split):
    startup(["C6", "base", "gate"])
    tag = "referral_" + split
    paired11.compare(
        tag,
        split,
        False,
        T["methods"],
        T["cap"],
        T["seed"],
        attempt,
        control,
        stamp=T,
        population=T["counts"][split],
    )
    summaries(tag)


if __name__ == "__main__":
    for split in sys.argv[1:]:
        if split == "test":
            tests()
        else:
            run(split)
