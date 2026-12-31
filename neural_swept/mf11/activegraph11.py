"""On-demand full planning in a single deadline with the same veto on all arms."""

from pathlib import Path
from collections import Counter
import sys, json, time, ctypes as ct
import numpy as np
from rowrequest11 import fast, selected, queries, invoke, small
from solid11 import ptr
from pages11 import cohort
from guard11 import solve, audit
from traverse11 import paired11, audit_route
from protocol import OUT, read, write, pin, group
from subcover_trial11 import report
from laserhold11 import stream

S = json.loads(Path(__file__).with_suffix(".json").read_text())


def policy(arm, usage, *, options=None):
    bindings = {"eager": fast, "demand": selected}
    if options:
        bindings.update(options)
    binding = bindings[arm[:-2]]
    target = int(arm[-2:])
    if target not in (16, 32, 48, 64):
        raise ValueError(arm)
    first = queries(usage, [1], test=6, binding=binding)
    fine = queries(usage, [3], test=6, binding=binding)

    def search(s, a, b, c, d, k, yaw, skip, p, n, cap, info):
        start = time.perf_counter()
        code = first(s, a, b, c, d, k, yaw, skip, p, n, cap, info)
        if k != 16 or code:
            return code
        usage["high"] = 1
        extra = np.zeros(5)
        remaining = cap - (time.perf_counter() - start)
        if remaining <= 0:
            return -1
        result = fine(s, a, b, c, d, target, yaw, skip, p, n, remaining, ptr(extra))
        base = np.ctypeslib.as_array(ct.cast(info, ct.POINTER(ct.c_double)), shape=(5,))
        base += extra
        return result

    return search


def test():
    pin()
    a = []
    for j, g, b, ep, k, f in small(S["seed"] + 1, 80):
        levels = (16, 32)[j % 2]
        kv = [{}, {}]
        sa, x, work = invoke(g, b, ep, 16, policy("eager" + str(levels), kv[0]))
        sb, y, cost = invoke(g, b, ep, 16, policy("demand" + str(levels), kv[1]))
        assert (
            sa >= 0
            and sb == sa
            and np.array_equal(x, y)
            and np.array_equal(work[:2], cost[:2])
        )
        assert (
            kv[0]["heading_count"] == kv[1]["heading_count"]
            and kv[0]["scale_used"] == kv[1]["scale_used"]
        )
        assert (
            invoke(g, b, ep, 16, policy("demand" + str(levels), {}), watch=0.0)[0] == -1
        )
        a.append(
            dict(
                j=j,
                code=sa,
                levels=levels,
                requested=kv[1]["heading_count"],
                stage=kv[1]["scale_used"],
            )
        )
    write(OUT / "activegraph_tests.csv", a)
    print(
        "combined",
        Counter((r["levels"], r["stage"], int(r["code"] > 0)) for r in a),
        flush=True,
    )


def attempt(g, task, name, method, cap):
    return solve(g, task, name, method, cap, selector=policy)


def inputs(op):
    if op == "ipa":
        from ipa11 import stream as floor_pairs

        return floor_pairs(True)
    return stream(True) if op == "laserhold" else cohort(op)


def run(op, tag_prefix, cfg, routine, *, same_pairs):
    name = tag_prefix + "_" + op + "_route"
    paired11.compare(
        name,
        op,
        True,
        cfg["control"],
        cfg["wall_ms"],
        cfg["seed"],
        routine,
        audit_route,
        stamp=cfg,
        population=cfg["case_counts"][op],
        source=lambda: inputs(op),
    )
    report(name, cfg["hypotheses"])
    audit(name)
    records = []
    rows = [r for r in read(OUT / (name + ".csv")) if r["front"] != "endpoint"]
    for (uid,), batch in group(rows, "uid").items():
        arms = {r["method"]: r for r in batch}
        assert len(arms) == len(cfg["control"])
        for m, ref in same_pairs:
            a, b = arms[m], arms[ref]
            budget = any(r["reason"] in ("timeout", "limit") for r in (a, b))
            eq = a["coef_sha"] == b["coef_sha"] and a["reason"] == b["reason"]
            if not budget and not eq:
                raise AssertionError((uid, m, ref, a["reason"], b["reason"]))
            records.append(
                dict(
                    method=m,
                    ref=ref,
                    uid=uid,
                    reason=a["reason"],
                    reason_ref=b["reason"],
                    budget=int(budget),
                    match=int(eq),
                    agree=int(a["success"] == b["success"]),
                )
            )
    dst = OUT / "tables" / name
    write(dst / "identity.csv", records)
    c = []
    for (m,), v in group(rows, "method").items():
        high = [r for r in v if r.get("high") == "1"]
        q = dict(
            method=m,
            n=len(v),
            high=len(high),
            passed_high=sum(int(r["success"]) for r in high),
        )
        for key in (
            "band_ops",
            "band_runs",
            "band_turns",
            "front_ms",
            "guard_ms",
            "ms",
            "queries",
            "audit_ms",
            "integer_ms",
        ):
            for label, lst in (("", v), ("high_", high)):
                q[label + key] = sum(float(r.get(key) or 0.0) for r in lst) / max(
                    1, len(lst)
                )
        c.append(q)
        print(
            name,
            m,
            len(v),
            len(high),
            q["passed_high"],
            round(q["ms"], 3),
            Counter(r["reason"] for r in v),
            flush=True,
        )
    write(dst / "cost.csv", c)


if __name__ == "__main__":
    for op in sys.argv[1:]:
        if op == "test":
            test()
        else:
            run(op, "activegraph", S, attempt, same_pairs=S["hypotheses"][:2])
