"""Read-only MF11 adapter for MF12. Source env.sh before importing this module."""

import hashlib
import os
import time
from pathlib import Path

if (Path(os.environ.get("MF11_OUT", ".")).resolve() !=
        Path("results/mf12/replay").resolve() or os.getenv("MF11_TUBE") != "axial"):
    raise RuntimeError("source neural_swept/mf12/replay/env.sh at repository root")

import numpy as np
from clock11 import dataset, check_lock
from common11 import Fused, Plan, bc0, check_map, exact, joints, limits
from joint_trial11 import attempt
from protocol import OUT, SAFE, coeff, partition, read
from veto11 import control, finish


def cases(split="original"):
    """Yield (batch, static full Grid, [(metadata, (name, q, t, witnesses))]).

    Only the first unsafe window per repair task is represented.  These
    windows cannot establish whole-route success. The historical input
    digest includes the legacy point witnesses, not only the support poses.
    """
    if split not in ("original", "dev"):
        raise ValueError(split)
    check_lock()
    expected = {
        x["uid"]: x for x in read(OUT / "frozen.csv")
        if x["front"] == "repair" and (split == "original" or x["dev"] == "1")
    }
    for index, grid, items in dataset(split):
        for meta, sc in items:
            rec = expected.pop(meta["uid"])
            n, q, t, o = sc
            stamp = hashlib.sha256(n.encode() + q.tobytes() + t.tobytes() + o.tobytes())
            if (rec["name"] != n or meta["name"] != n or meta["front"] != "repair"
                    or rec["init_sha"] != stamp.hexdigest()):
                raise ValueError(f"Frozen scene changed: {meta['uid']}")
        if items:
            yield index, grid, items
    if expected:
        raise ValueError(f"{len(expected)} missing windows")


def _audited(g, sc, strategy, r, plan):
    if plan is not None:
        control(g, sc, sc[0], strategy, r, plan)
        if not r["success"]:
            plan = None
    return r, plan


def baseline(g, sc, cap_ms=35.0, strategy="gate"):
    """MF11 joint_trial11.attempt, plus independent out-of-clock audit."""
    strategy = strategy.removesuffix("_joint") + "_joint"
    r, plan = attempt(g, sc, sc[0], strategy, cap_ms)
    return _audited(g, sc, strategy, r, plan)


def validate(g, sc, c, t, start, cap_ms=35.0):
    """MF11 chain for an external candidate under a single shared deadline.

    start = time.perf_counter() *before* all online solver preparation.
    c[segment, power, x/y/yaw] in physical seconds, powers 0..5.
    Changed knot counts are supported. Total duration and endpoint PVA
    remain fixed. No output coefficients on overrun or failed audit.
    """
    if not np.isfinite(cap_ms) or cap_ms <= 0 or not np.isfinite(start) or start > time.perf_counter():
        raise ValueError("invalid clock")
    name = sc[0]
    r = dict(success=0, wrong=0, audit_ms=0., provisional=0, reason="invalid")
    check_map(g)
    c, t = [np.array(x, dtype=np.float64, order="C", copy=True) for x in (c, t)]
    plan = None
    if (t.ndim == 1 and 0 < len(t) <= 100000 and c.shape == (len(t), 6, 3)
            and np.isfinite(c).all() and np.isfinite(t).all() and np.all(t > 0)):
        if abs(t.sum() - np.sum(sc[2])) > 1e-7:
            r.update(reason="duration")
        else:
            ends, fixed = joints(c, t), bc0(sc[1])
            if (not np.isfinite(ends).all()
                    or abs(ends[0, -1] - fixed[3:]).max() > 1e-7
                    or abs(ends[1, 0] - fixed[:3]).max() > 1e-7):
                r.update(reason="endpoints")
            elif 1000 * (time.perf_counter() - start) <= cap_ms:
                plan = _certify(g, sc, name, c, t, r)
    dt = 1000 * (time.perf_counter() - start)
    r.update(ms=dt, over=max(0., dt - cap_ms), before_deadline=r["reason"])
    if dt > cap_ms:
        r.update(reason="timeout", success=0)
        plan = None
    return _audited(g, sc, "external_joint", r, plan)


def _certify(g, sc, name, c, t, r):
    gate = Fused(g)
    body = partition(name)[0]
    tick = time.perf_counter()
    code, lo, hi, calls = gate.review_trajectory(body, c, t)
    r.update(lower=lo, clearance=hi, area_lower=lo, area_upper=hi,
             grid_calls=calls, grid_reason=code, area_checks=1,
             area_ms=1000 * (time.perf_counter() - tick),
             review_poses=gate.n, review_pairs=gate.pairs, review_cells=gate.cells)
    if code != "ok" or not np.isfinite(lo) or lo < SAFE:
        r.update(reason="grid_" + code)
        return None
    status, info = limits(c, t)
    if not (status == 1).all():
        r.update(reason="continuous_limits")
        return None
    tick = time.perf_counter()
    proof = exact.verify(g, body, c, t)
    r.update(integer_ms=1000 * (time.perf_counter() - tick),
             derivative_upper=info[:, 1].max(),
             **{"integer_" + k: v for k, v in proof.items()})
    if proof["code"] != 1:
        r.update(reason="integer_" + proof["status"])
        return None
    r.update(success=1, reason="ok", provisional=1)
    plan = finish(g, sc, name, r, Plan(c, t), "joint")
    if plan is not None:
        plan.coefficients.setflags(write=False)
        plan.durations.setflags(write=False)
    return plan
