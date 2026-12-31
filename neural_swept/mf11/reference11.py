"""Fixed times, identical eligible knots, different optimizer proposals.
Task-specific adapters for the unmodified ROS-Industrial STOMP solver
and this repository's L-BFGS. The task is not a whole ROS planner.
"""

import ctypes as ct
import hashlib, sys, json
from collections import Counter
from pathlib import Path
from functools import partial
import numpy as np
from protocol import OUT, read, write, dump, group, Grid, coeff, partition, pin, SAFE
from repair11 import audit, now, ms
from solid11 import P, I, D, arr, ptr, Solid, control
from common11 import common
from oneclock11 import startup, execute, paired11, control as recheck

CONFIG = Path(__file__).with_suffix(".json")
SPEC = json.loads(CONFIG.read_text())
fn = ct.CDLL(str(OUT / "reference11.so")).optref11
fn.argtypes = [P, I, I, I, P, P, P, D, D, D, D, ct.c_uint, D, I, I, D, P, P, P]
fn.restype = I


def invoke(s, c, t, j, method, seed, remaining, z=None):
    mode, k, buffer, noise, ref, bend, it, roll, heat = SPEC["arms"][method]
    if z is not None:
        mode = -2
        z = arr(z)
        if z.shape != (len(t) - 1, 3) or not np.isfinite(z).all():
            raise ValueError("invalid probe")
    if (
        t.ndim != 1
        or not 2 <= len(t) <= 256
        or c.shape != (len(t), 6, 3)
        or j.shape != (len(t), 6, len(t) - 1)
    ):
        raise ValueError("expected a fixed-boundary quintic spline")
    if (
        any(
            v.dtype != np.float64
            or not v.flags.c_contiguous
            or not np.isfinite(v).all()
            for v in (c, t, j)
        )
        or t.min() <= 0
    ):
        raise ValueError("bad native input")
    u = np.zeros_like(c)
    record = np.zeros(8)
    rc = fn(
        s.handle,
        mode,
        len(t),
        k,
        ptr(t),
        ptr(c),
        ptr(j),
        buffer,
        noise,
        ref,
        bend,
        seed,
        max(remaining, 1e-9),
        it,
        roll,
        heat,
        ptr(u),
        ptr(record),
        ptr(z) if z is not None else None,
    )
    if rc < 0:
        raise RuntimeError(("reference failure", method, rc))
    if mode == -2:
        return record[0], u.ravel()[: z.size].reshape(z.shape)
    return (u if rc else None), record


def search(g, sc, conf, *, method, seed):
    start = now()
    name, q, t, _ = sc
    body = partition(name)[0]
    scene = Solid(body, g, gate=conf.gate)
    t = arr(t)
    c = arr(coeff(q, t))
    r = dict(
        success=0,
        wrong=0,
        audit_ms=0.0,
        area_checks=0,
        steps=0,
        inner=0,
        area_ms=0.0,
        trial_ms=0.0,
    )
    out = None
    if scene.query(q[[0, -1]], 0.1)[:, 0].min() < SAFE:
        reason = "endpoint"
    else:
        jac = arr(control(t))
        begin = now()
        out, info = invoke(scene, c, t, jac, method, seed, conf.cap - ms(start))
        obj, evals, iteration, checks, verify_ms, geometry, exit_code, hit = info
        r.update(
            trial_ms=ms(begin),
            objective=obj,
            inner=int(evals),
            steps=int(iteration),
            area_checks=int(checks),
            area_ms=verify_ms,
            exit_code=int(exit_code),
            hit=int(hit),
            checked_geometry=int(geometry),
            solver=method,
            rng=seed,
        )
        reason = (
            "timeout"
            if exit_code == -10
            else (
                "invalid_trial"
                if exit_code == -1111
                else (
                    "dynamics"
                    if geometry
                    else "sampled_only" if checks else "no_solution"
                )
            )
        )
        if out is not None:
            tic = now()
            status, w, bounds, _ = scene.check(out, t)
            r.update(
                area_checks=r["area_checks"] + 1,
                area_ms=verify_ms + ms(tic),
                area_lower=bounds[0],
                area_upper=bounds[1],
            )
            if status != 1 or bounds[0] < SAFE:
                reason = "native_recheck"
            else:
                tic = now()
                reason, values = audit(g, sc, out)
                r.update(values, audit_ms=ms(tic))
                if reason != "ok":
                    reason = "audit_" + reason
    elapsed = ms(start)
    if elapsed > conf.cap:
        reason = "timeout"
    counts = scene.counts()
    r.update(
        reason=reason,
        ms=elapsed,
        over=max(0.0, elapsed - conf.cap),
        success=int(reason == "ok"),
        queries=counts["pairs"],
        **counts
    )
    return r, out if reason == "ok" else None


def reference_backend(g, sc, name, m, cap):
    if m in ("base", "gate"):
        return common(g, sc, name, m, cap)
    solver, _, rep = m.partition("_")
    seed = SPEC["draw_seeds"][int(rep or 0)]
    return common(
        g,
        sc,
        name,
        "base",
        cap,
        fixed_backend=partial(search, method=solver, seed=seed),
    )


def measure(g, sc, name, m, cap):
    return execute(
        g, sc, name, m, cap, backend=reference_backend, verification="chords"
    )


def run_dev():
    tag = "reference_dev"
    startup(SPEC["dev"])
    paired11.compare(
        tag,
        "dev",
        False,
        SPEC["dev"],
        SPEC["budget_ms"],
        SPEC["seed"],
        measure,
        recheck,
        stamp=SPEC,
    )
    scores = []
    for (key,), rows in group(read(OUT / (tag + ".csv")), "method").items():
        scores.append(
            dict(
                method=key,
                n=len(rows),
                ok=sum(int(v["success"]) for v in rows),
                mean=np.mean([float(v["ms"]) for v in rows]),
            )
        )

    def choose(pool):
        return min(
            (s for s in scores if s["method"] in pool),
            key=lambda v: (-v["ok"], v["mean"], v["method"]),
        )["method"]

    write(OUT / "tables" / tag / "choices.csv", scores)
    dump(
        OUT / "tables" / tag / "frozen.json",
        {
            "native": choose(("smooth", "tutorial")),
            "stochastic": choose(("draw", "smooth", "tutorial")),
            "gradient": choose(("dense", "fine", "wide")),
            "pilot_sha": hashlib.sha256(
                (OUT / (tag + ".csv")).read_bytes()
            ).hexdigest(),
        },
    )


def report(name, comparisons):
    from late_report11 import record
    import inference11

    record(name, comparisons)
    rows = inference11.compute(name, comparisons)
    running = 0.0
    for i, r in enumerate(sorted(rows, key=lambda a: a["cluster_p"])):
        running = max(running, r["cluster_p"] * (len(rows) - i))
        r["cluster_holm"] = min(1.0, running)
    write(OUT / "tables" / name / "map_signs.csv", rows)


def test():
    from entry11 import footprint
    import math

    pin()
    rng = np.random.default_rng(802141)
    rows = []
    b = partition("L")[0]
    # An unambiguous closest edge, then the same test with continuous spin.
    for discs in (False, True):
        mask = np.zeros((16, 16), bool)
        mask[8, 8] = True
        g = Grid(mask, 1.0, discs=discs).setup()
        s = Solid(b, g, gate=1)
        for n in (2, 4, 8):
            t = arr(rng.uniform(1.8, 3.0, n))
            j = arr(control(t))
            q = np.linspace([6.0, 7.65, 0.1], [11.0, 7.63, 0.35], n + 1)
            z = arr(rng.normal(0, 0.008, (n - 1, 3)))
            c = arr(coeff(q, t))
            for arm in ("fine", "dense"):

                def value(x):
                    return invoke(s, c, t, j, arm, 0, 1.0e4, z=x)

                loss, deriv = value(z)
                fd = np.empty_like(z)
                for d in range(z.size):
                    e = np.zeros_like(z)
                    e.flat[d] = 1.0e-6
                    fd.flat[d] = (value(z + e)[0] - value(z - e)[0]) / 2.0e-6
                err = np.max(abs(deriv - fd))
                rows.append(
                    dict(
                        discs=discs,
                        n=n,
                        method=arm,
                        objective=loss,
                        error=err,
                        gnorm=np.linalg.norm(deriv),
                    )
                )
                if err > 1.0e-5:
                    raise AssertionError(rows[-1])
        name = footprint([[-0.28, -0.22], [0.28, -0.22], [0.28, 0.22], [-0.28, 0.22]])
        q = np.linspace([4.5, 7.76, 0.0], [12.5, 7.76, 0.0], 9)
        t = np.full(8, 2.6)
        solve = []
        for method in SPEC["dev"]:
            samples = []
            for repeat in range(2):
                r, p = measure(g, (name, q, t, None), name, method, 500.0)
                if p is not None:
                    assert r["integer_code"] == 1 and r["veto_code"] == "ok"
                    recheck(g, (name, q, t, None), name, method, r, p)
                    assert r["replay_code"] == "ok"
                    samples.append(hashlib.sha256(p.coefficients.tobytes()).hexdigest())
                else:
                    samples.append(r["reason"])
                assert r["success"] == int(p is not None)
            assert samples[0] == samples[1], (method, samples)
            solve.append((method, r["reason"]))
            bad = q.copy()
            bad[0] = [8.5, 8.5, 0.0]
            a, p = measure(g, (name, bad, t, None), name, method, 500.0)
            assert p is None and not a["success"]
            a, p = measure(g, (name, q, t, None), name, method, 1.0e-8)
            assert p is None and a["reason"] == "timeout"
        print(discs, solve, flush=True)
    write(OUT / "reference_tests.csv", rows)
    print("maximum derivative discrepancy", max(r["error"] for r in rows), flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "test":
            test()
        elif arg == "dev":
            run_dev()
            report("reference_dev", [["base", k] for k in SPEC["dev"] if k != "base"])
        else:
            raise ValueError(arg)
