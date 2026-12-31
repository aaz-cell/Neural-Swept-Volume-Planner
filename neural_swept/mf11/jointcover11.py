"""Sufficient GEOS cover for both motion bounds. Nothing is sampled for acceptance.

This code has no access to the exchange optimizer, swept-grid witnesses or
other replay. Its input is the submitted trajectory and the original map.
An inconclusive result repeats both previous tests in full.
"""

from __future__ import annotations
from collections import Counter
import numpy as np

from threshold11 import T, HALF, HALVES, offsets, threshold, near, interval, SAFE
from sweepbox11 import boxes

PADDING = 5.0e-8


def previous(g, b, c, t):
    status, rec = boxes(g, b, c, t)
    if status != "ok":
        return status, rec
    state, lo, _, calls, _ = threshold(g, b, c, t, chords=True)
    rec["hull_calls"] = calls
    if state != "ok" or lo < SAFE:
        return "threshold_" + state, rec
    return "ok", rec


def combined(g, b, c, t, *, budget=30000):
    """Hybrid lift, then actual non-convex polygons for unresolved intervals.

    In levels [0,3] use the first four levels of the original threshold
    test, strengthened by arc/2048 to support the independent sampling
    schedule. In levels [4,11] require both margins at the same midpoint.
    If an iteration cannot certify, all its unresolved children are tested.
    """
    rec = Counter()
    if (
        c.shape != (len(t), 6, 3)
        or not len(t)
        or t.ndim != 1
        or not np.isfinite(t).all()
        or not np.isfinite(c).all()
        or t.min() <= 0
        or not np.isfinite(b).all()
    ):
        return "invalid", rec
    z = T @ (c * t[:, None, None] ** np.arange(6)[None, :, None])
    z[:, :, :2] = g.local(z[:, :, :2])
    z[:, :, 2] -= g.origin[2]
    if not np.isfinite(z).all():
        return "invalid", rec
    R = np.linalg.norm(b, axis=1).max()
    dif = 5.0 * np.diff(z, axis=1)
    # Bound for the original full piece, not an estimate from samples.
    arc = np.max(
        np.linalg.norm(dif[:, :, :2], axis=2) + R * np.abs(dif[:, :, 2]), axis=1
    )
    if not (np.isfinite(arc).all() and np.isfinite(R)):
        return "invalid", rec
    for level in range(12):
        if rec["nodes"] + len(z) > budget:
            break
        rec["level"] = level
        rec["nodes"] += len(z)
        if level < 4:
            # On all descendants the control-point displacement from their
            # midpoint is bounded by arc / 2^(depth+1). At depth 11 this
            # needs <= arc/4096. The finest uniform bound is arc/2048.
            keep = interval(g, b, z, R, PADDING + arc / 2048.0, "hull", chords=True)
            rec["hull_calls"] += len(z)
        else:
            mid = HALF @ z
            delta = z - mid[:, None]
            reach = np.max(
                np.linalg.norm(delta[:, :, :2], axis=2) + R * np.abs(delta[:, :, 2]),
                axis=1,
            )
            if level < 11:
                reach = np.maximum(reach, arc / (2 << level))
            keep = near(
                g, mid[:, None, :2] + offsets(b, mid[:, 2]), SAFE + PADDING + reach
            )
            rec["polygons"] += len(z)
        if not keep.any():
            rec["leaves"] = (rec["nodes"] + len(t)) // 2
            return "ok", rec
        if level == 11:
            break
        if 2 * np.count_nonzero(keep) > budget - rec["nodes"]:
            break
        z = (HALVES[:, None] @ z[None, keep]).reshape(-1, 6, 3)
        arc = np.tile(arc[keep], 2)
    status, costs = previous(g, b, c, t)
    rec["joint_fallback"] = 1
    for key, val in costs.items():
        rec["repeated_" + key] = val
    return status, rec
