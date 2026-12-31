"""Optional proposal in a registered map frame. Final gates only use original inputs."""

from __future__ import annotations

from math import comb
import time

import numpy as np

from protocol import partition, SAFE, Grid, bc0
from entry11 import World, Result, footprint, _cap, _inputs
from integer11 import Plan, exact, audit_window, limits, joints
from common11 import common
from fused11 import Fused
from repair11 import audit


def canonical_body(b):
    # This representation is used only to propose a path. Do not replace
    # the original polygon in any of the final world-frame checks.
    mid = (np.roll(b, 1, axis=0) + np.roll(b, -1, axis=0)) * 0.5
    same = (b == mid).all(1)
    if same.any() and (~same).sum() >= 3:
        b = b[~same]
    return np.roll(b, -int(np.lexsort((b[:, 1], b[:, 0]))[0]), axis=0)


def local_input(g, q, body, mode):
    u = np.array(q, copy=True)
    u[:, :2] = g.local(q[:, :2])
    offset = g.origin[2]
    if mode == "canonical":
        winding = np.floor((q[0, 2] - offset) / (2 * np.pi) + 0.5 + 1.0e-10)
        offset += winding * (2 * np.pi)
    elif mode != "map":
        raise ValueError("expected map or canonical")
    u[:, 2] -= offset
    if mode == "canonical":
        # Up to half a nanometre / nanoradian. Exact endpoints restored below.
        u = np.round(u, 9)
        body = canonical_body(body)
    return u, offset, body


def restore(c, t, g, q, yaw_offset):
    """Rigid transport followed by one global C2 endpoint correction."""
    a = g.origin[2]
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    y = np.array(c, copy=True)
    y[:, :, :2] = y[:, :, :2] @ rot.T
    y[:, 0, :2] += g.origin[:2]
    y[:, 0, 2] += yaw_offset
    x = joints(y, t)
    d0 = q[0] - x[1, 0, 0]
    d1 = q[-1] - x[0, -1, 0]
    total = t.sum()
    start = np.r_[0.0, np.cumsum(t[:-1])] / total
    # ψ(u)=10u³−15u⁴+6u⁵. Expand ψ((start_s + local_time)/T)
    # in the physical time basis of each segment without a second fit.
    y[:, 0] += d0
    for k in range(6):
        value = sum(
            a * comb(j, k) * start ** (j - k)
            for j, a in ((3, 10), (4, -15), (5, 6))
            if j >= k
        )
        y[:, k] += (value / total**k)[:, None] * (d1 - d0)
    return y, np.max(np.abs([d0, d1]))


def world_check(g, name, poses, duration, c, t):
    """No reuse of rounded clearance, derivative bound or cached geometry."""
    if not np.isfinite(c).all() or not np.isfinite(t).all() or not (t > 0).all():
        return "nonfinite", {}
    ep = joints(c, t)
    fixed = bc0(poses)
    if (
        abs(t.sum() - duration) > 1.0e-7
        or np.max(abs(ep[0, -1] - fixed[3:])) > 1.0e-7
        or np.max(abs(ep[1, 0] - fixed[:3])) > 1.0e-7
    ):
        return "endpoints", {}
    ok, info = limits(c, t)
    if not (ok == 1).all():
        return "continuous_limits", {}
    grid = Fused(g)
    decision, measured = audit(grid, (name, poses, t, None), c)
    if (
        decision != "ok"
        or not np.isfinite(measured.get("lower", np.nan))
        or measured["lower"] < SAFE
    ):
        return "world_" + (decision if decision != "ok" else "undecided"), {}
    tick = time.perf_counter()
    proof = exact.verify(g, partition(name)[0], c, t)
    if proof["code"] != 1:
        return "integer_" + proof["status"], {}
    return "ok", dict(
        **measured,
        area_lower=measured["lower"],
        world_cells=grid.cells,
        world_pairs=grid.pairs,
        world_poses=grid.n,
        derivative_upper=info[:, 1].max(),
        integer_ms=(time.perf_counter() - tick) * 1000,
        **{"integer_" + k: v for k, v in proof.items()},
    )


def repair_aligned(
    world: World, name, poses, durations, *, cap_ms=35.0, mode="canonical"
) -> Result:
    """Separate diagnostic. Same single cap, mandatory full audit veto after the cap."""
    start = time.perf_counter()
    cap = _cap(cap_ms)
    q, t = _inputs(poses, durations)
    g = world._grid
    b = partition(name)[0]
    local, yaw, small = local_input(g, q, b, mode)
    polygon = footprint(small)
    # Rebuild the auxiliary map at the origin; include this cost.
    aux = Grid(g.a, g.r, discs=g.discs).setup()
    begin = (time.perf_counter() - start) * 1000
    if begin >= cap:
        return Result(
            dict(
                reason="timeout",
                success=0,
                backend_with_adapter_ms=begin,
                through_return_ms=begin,
                adapter_overrun_ms=begin - cap,
            ),
            None,
        )
    psc = (polygon, local, t, np.empty((0, 2)))
    proposal, plan = common(aux, psc, polygon, "gate", cap - begin)
    # Record proposal telemetry separately. No proposal safety fields propagate.
    r = dict(
        success=0,
        wrong=0,
        mode=mode,
        audit_ms=0.0,
        reason=proposal["reason"],
        proposal_ms=proposal["ms"],
        prepare_ms=begin,
        queries=proposal.get("queries"),
        steps=proposal.get("steps"),
        proposed=int(plan is not None),
    )
    accepted = None
    if plan is not None:
        tick = time.perf_counter()
        times = plan.durations
        c, delta = restore(plan.coefficients, times, g, q, yaw)
        state, checks = world_check(g, name, q, t.sum(), c, times)
        r.update(checks)
        r.update(
            reason=state,
            correction_max=delta,
            world_ms=(time.perf_counter() - tick) * 1000,
        )
        if state == "ok":
            r.update(success=1)
            accepted = Plan(c, times)
    r["ms"] = (time.perf_counter() - start) * 1000
    task = (name, q, t, None)
    return world._release(
        r,
        accepted,
        cap,
        start,
        lambda row, p: audit_window(g, task, name, "axial", row, p),
    )
