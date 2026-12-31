"""Try a shared disturbance reserve inside the proposal only, never in the gate."""

from pathlib import Path
from collections import Counter
from dataclasses import replace
import json, sys
import numpy as np
from protocol import OUT, read, write, sha, SAFE
from repair11 import adjoint, solve_qp, step, DIST, now, ms
from oneclock11 import execute, control, paired11, startup
from subcover_trial11 import report
from door11 import screen
from integer11 import window
from fused11 import Fused
import joint_trial11

SPEC = json.loads(Path(__file__).with_name("reference11.json").read_text())

S = json.loads(Path(__file__).with_suffix(".json").read_text())
BUFFER = S["buffer_m"]
FLOOR = S["floor_m"]
W = S["coupling"]
assert SAFE < FLOOR < BUFFER < 0.145 and 0 < W <= 1
assert SPEC["arms"]["wide"][2] == BUFFER


def high(c, t, J, s, h, conf, j):
    return step(c, t, J, s, h, replace(conf, target=BUFFER), j=j)


def elastic(G, r, m):
    # v can be allowed either sign in the box. Decreasing v below zero
    # increases the cost and can only tighten every row to which it contributes.
    a = np.empty((len(G), G.shape[1] + 1))
    a[:, :-1] = G
    a[:m, -1] = W
    a[m:, -1] = 0.0
    return a, np.append(r, (BUFFER - FLOOR) / W)


def allowance(c, t, J, s, h, conf, j):
    assert conf.yaw == 1 and not conf.smooth and conf.mask == "all"
    G = adjoint(h, J, s.radius)
    d = h[:, DIST]
    rhs = BUFFER - d
    r = np.minimum(conf.trust, 0.075 * np.minimum(t[1:], t[:-1]) ** 2).repeat(3)
    if conf.dynrow:
        from correct11 import dynamics

        lin, b = dynamics(c, t, J, s)
        if lin:
            G = np.vstack([G] + lin)
            rhs = np.concatenate([rhs] + b)
    a, limits = elastic(G, r, len(h))
    all_z, lam, n = solve_qp(a, rhs, limits, conf.reg, conf.sweeps)
    z = all_z[:-1]
    # Coordinatewise truncation of the shared buffer cannot affect the
    # trust region, boundary states or actual clearance acceptance level.
    assert -1e-9 <= all_z[-1] * W <= BUFFER - FLOOR + 1.0e-9
    dq = z.reshape(-1, 3) / [1.0, 1.0, s.radius]
    return c + J @ dq, dict(
        rows=len(G),
        active=int((lam > 1.0e-7).sum()),
        inner=n,
        step_norm=np.linalg.norm(z),
        pred=np.min(d + G[: len(d)] @ z, initial=conf.band),
        buffer=BUFFER - W * all_z[-1],
    )


class High(Fused):
    reserve_correction = staticmethod(high)


class Allow(Fused):
    reserve_correction = staticmethod(allowance)


PROVIDERS = {"high": High, "allow": Allow}


def backend(g, sc, name, k, cap):
    if k not in PROVIDERS:
        from controlled11 import backend as original

        return original(g, sc, name, k, cap)
    tic = now()
    bad = screen(g, sc)[0]
    pre = ms(tic)
    if bad or pre >= cap:
        r, plan = (
            dict(
                success=0,
                reason="gate_cut" if bad else "timeout",
                wrong=0,
                queries=0,
                steps=0,
                audit_ms=0.0,
            ),
            None,
        )
    else:
        r, plan = window(g, sc, name, "axial", cap - pre, review=PROVIDERS[k])
    dt = ms(tic)
    r.update(pre_ms=pre, ms=dt, over=max(0.0, dt - cap))
    if dt > cap:
        r.update(success=0, reason="timeout")
        plan = None
    return r, plan


def attempt(g, sc, name, arm, cap):
    assert arm in S["methods"]
    if arm in ("gate_joint", "refine_wide_joint"):
        return joint_trial11.attempt(g, sc, name, arm, cap)
    return execute(
        g,
        sc,
        name,
        arm.removesuffix("_joint"),
        cap,
        verification="joint",
        backend=backend,
    )


def tests():
    from reference11 import SPEC as loaded

    assert SPEC == loaded
    from subproblem11 import solve
    from clock11 import dataset
    from block import joints

    rng = np.random.default_rng(S["seed"])
    checks = []
    for j in range(100):
        m, n = 1 + j % 9, 2 + j % 11
        a = rng.normal(size=(m + 2, n)) * 0.5
        if j % 2 == 0 and m > 1:
            a[1] = -a[0]
        b = rng.uniform(-0.05, 0.25, m + 2)
        b[-2:] -= 0.25
        r = rng.uniform(0.04, 0.22, n)
        aa, rr = elastic(a, r, m)
        assert np.all(aa[m:, -1] == 0.0)
        x, y, count = solve_qp(aa, b, rr, 0.002, 50000)
        z, _, _, status = solve(aa, b, rr, 0.002, "osqp")
        assert status.startswith("solved")

        def value(w):
            return 0.5 * (0.002 * w @ w + np.square(np.maximum(0.0, b - aa @ w)).sum())

        err = np.max(abs(x - z))
        obj = abs(value(z) - value(x))
        assert x[-1] >= -1e-10 and np.all(abs(x) <= rr + 1e-10) and obj < 1e-8
        checks.append(
            dict(id=j, x_err=err, obj_err=obj, buffer=BUFFER - W * x[-1], sweeps=count)
        )
    write(OUT / "reserve_tests.csv", checks)
    print(
        "relaxation/osqp",
        len(checks),
        max(r["obj_err"] for r in checks),
        max(r["x_err"] for r in checks),
    )
    startup([])
    seen = Counter()
    for i, g, items in dataset("dev"):
        for meta, sc in items:
            if not sc:
                continue
            name, q, t, _ = sc
            for k in S["methods"]:
                row, p = attempt(g, sc, name, k, 3000.0)
                assert bool(row["success"]) == (p is not None)
                if p is not None:
                    s = p.coefficients
                    dt = p.durations
                    b = joints(s, dt)
                    assert (
                        abs(t.sum() - dt.sum()) < 1.0e-7
                        and np.max(abs(b[1, 0, 0] - q[0])) < 1e-7
                    )
                    assert np.max(abs(b[0, -1, 0] - q[-1])) < 1.0e-7
                    assert (
                        max(
                            np.max(abs(b[1, 0, 1:])),
                            np.max(abs(b[0, -1, 1:])),
                            np.max(abs(b[0, :-1] - b[1, 1:]), initial=0),
                        )
                        < 1e-7
                    )
                    assert row["integer_code"] == 1 and row["lower"] >= SAFE
                    control(g, sc, name, k, row, p)
                    assert row["success"] and not row["wrong"]
                seen[(k, row["reason"])] += 1
                r, p = attempt(g, sc, name, k, 1e-9)
                assert p is None and r["reason"] == "timeout"
            if sum(seen.values()) >= 96:
                break
        if sum(seen.values()) >= 96:
            break
    print("verification and refusal", seen, flush=True)


def trial(split):
    from reference11 import SPEC as loaded

    assert SPEC == loaded
    assert split in S["trial"]
    tag = "reserve_" + split
    startup([])
    extra = {}
    lock = dict(study=S, reference=SPEC)
    if split == "even5":
        from even5 import plan

        rows = read(plan.root / "tasks.csv")
        extra = dict(population=sum(r["front"] == "repair" for r in rows))
        lock["input"] = plan.design
    paired11.compare(
        tag,
        split,
        False,
        S["methods"],
        S["budget_ms"],
        S["seed"],
        attempt,
        control,
        stamp=lock,
        **extra
    )
    report(tag, S["contrasts"])
    from test_jointcover11 import replay

    replay(split, tag, set(S["methods"]))


if __name__ == "__main__":
    for split in sys.argv[1:]:
        if split == "test":
            tests()
        else:
            trial(split)
