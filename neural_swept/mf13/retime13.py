"""Separate MF13 diagnostic: redistribute slack among physical stop arcs only.

The original MF11 knot cuts are applied *after* allocation. A cut introduced
by restriction is not a rest pose, even when its duration happens to be tiny.
"""
from time import perf_counter
import numpy as np
from smooth13 import _copy
from protocol import partition
import fused11
import integer11
import quick11
import local11
import lift11

LIMIT = .15
RESERVE_MS = 2.
EPS = 1.e-10


def allocate(coeff, low, high, total):
    """Minimize sum(coeff / t**5) over a bounded simplex. Positive coeffs."""
    w = np.asarray(coeff)**(1./6)
    if (not np.isfinite(w).all() or np.any(w <= 0) or np.any(low <= 0)
            or np.any(high < low) or not low.sum() <= total <= high.sum()):
        raise ValueError("invalid time allocation problem")
    # Piecewise-linear sum of clipped t_i = a*w_i. Walk the sorted breakpoints
    # by cumulative slopes. The monotone inverse also supports saturated arcs.
    switches = np.r_[low / w, high / w]
    order = switches.argsort()
    times = switches[order]
    slopes = np.cumsum(np.r_[w, -w][order])
    sums = low.sum() + np.cumsum(slopes[:-1] * np.diff(times))
    i = int(np.searchsorted(np.maximum.accumulate(sums), total))
    if i == len(sums):
        return high.copy()
    start = low.sum() if i == 0 else sums[i-1]
    gap = max(0., total-start)
    a = times[i] + gap/slopes[i] if slopes[i] > 0. else times[i]
    return np.clip(a*w, low, high)


def select(p, base, shortest, radius, stats):
    """Preserve endpoints and spatial path, with a veto on either jerk increase."""
    delta = np.diff(p, axis=0)
    cost = np.column_stack(((delta[:, :2]**2).sum(1), delta[:, 2]**2))
    active = cost > 0.
    pattern = active[:, 0].astype(int) + active[:, 1].astype(int)*2
    # Keep intentional dwells. Require two moving arcs and strictly positive
    # slack above the original profile's minimum times.
    if np.count_nonzero(pattern) < 2 or np.any(base < shortest) or base.sum() <= shortest.sum() + EPS:
        stats["retime_reason"] = "no_slack_or_single_arc"
        return base
    low = np.maximum((1.-LIMIT)*base, shortest)
    high = (1.+LIMIT)*base
    weight = np.array([1., radius**2])
    coeff = cost @ weight
    old = 720. * (base**-5 @ cost)
    stats.update(retime_before_xy=float(old[0]), retime_before_yaw=float(old[1]))
    for label, groups in (("global", (pattern>0,)),
                          ("by_motion", (pattern==1, pattern==2, pattern==3))):
        trial = base.copy()
        for take in groups:
            if take.sum() > 1:
                trial[take] = allocate(coeff[take], low[take], high[take], base[take].sum())
        if abs(trial.sum()-base.sum()) > EPS or not np.isfinite(trial).all():
            stats["retime_reason"] = "numerical_guard"
            return base
        new = 720. * (trial**-5 @ cost)
        if np.all(new <= old + 1.e-12) and new@weight < old@weight * .995:
            stats.update(retime_changed=1, retime_reason=label,
                         retime_after_xy=float(new[0]), retime_after_yaw=float(new[1]),
                         retime_shift=float(np.max(np.abs(trial/base-1.))))
            return trial
    stats["retime_reason"] = "no_joint_gain"
    return base


def adapt(p, t0, radius, stats, deadline, retime=True):
    """Guarded proposal before B4's first complete validation of this path."""
    tic = perf_counter()
    stats["retime_called"] = 1
    try:
        if (deadline-tic)*1000. <= RESERVE_MS:
            stats["retime_reason"] = "reserve"
            return lift11.lift(p, t0, retime)
        c, shortest = lift11.profile(p)
        total = t0.sum()
        if shortest.sum() > total + EPS:
            stats["retime_reason"] = "duration"
            return None
        beta = shortest.sum() / total
        base = shortest / beta
        t = select(p, base, shortest, radius, stats)
        if t is base:
            # Same arithmetic as lift11.lift, including the power coefficients.
            c = c * beta**np.arange(6)[None, :, None]
        else:
            c = c * (shortest/t)[:, None, None]**np.arange(6)[None, :, None]
        return lift11.restrict(c, t, t0) if retime else (c, t)
    finally:
        stats["retime_ms"] += 1.e3*(perf_counter()-tic)


def provider(lift, quality=False):
    """Bind both coarse and finer reseeding paths in private namespaces."""
    rescue = _copy(lift11.rescue, lift=lift)
    pipeline = _copy(local11.pipeline, rescue=rescue)
    stacked = _copy(quick11.stacked, pipeline=pipeline, lift=lift)
    window = _copy(integer11.window, stacked=stacked)
    if quality:
        from smooth13 import b4
        class Adapt(fused11.Fused):
            reserve_correction = staticmethod(b4("high", .0003))
        return _copy(fused11.measure, window=window, Fused=Adapt)
    return _copy(fused11.measure, window=window)


def backend(g, sc, name, arm, cap, *, enabled=True, quality=False):
    start = perf_counter()
    deadline = start + .001*cap
    stats = dict(retime_called=0, retime_changed=0, retime_ms=0.,
                 retime_reason="not_reseeded" if enabled else "disabled")

    def candidate(p, t0, retime=True):
        radius = np.linalg.norm(partition(name)[0], axis=1).max()
        return adapt(p, t0, radius, stats, deadline, retime)

    gate = provider(candidate if enabled else lift11.lift, quality)
    left = 1.e3*(deadline-perf_counter())
    if left <= 0:
        r, plan = dict(success=0, wrong=0, audit_ms=0., reason="timeout"), None
    else:
        r, plan = gate(g, sc, name, "gate", left)
    dt = 1.e3*(perf_counter()-start)
    r.update(ms=dt, over=max(0., dt-cap), **stats)
    if dt > cap:
        r.update(success=0, reason="timeout")
        plan = None
    return r, plan
