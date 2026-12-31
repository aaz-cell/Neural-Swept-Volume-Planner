"""Broad phase for the independent geometric veto, MF11.95.

These boxes enclose the entire moving polygon, not just the six poses.
A failed sufficient condition re-enters the previous subdivision routine.
The optimizing kernel, integer certificate, hybrid witness test and separate
archive checks do not consume these boxes or their answers.
"""

import collections
from time import perf_counter
import numpy as np
import shapely as sh
from predicate11 import T, HALF, HALVES, offsets, check, needs, SAFE, PAD, guard


def enclosure(b, z, radius):
    """Bernstein convex combination plus a uniform rotation remainder.

    Write theta=sum w_i theta_i. Expand R(theta_i) about theta; the
    sum of the linear terms vanishes, and the weighted quadratic remainder
    has norm <= radius/2 * Var(theta_i) <= radius*range**2/8.
    This applies also to each convex combination of vertices. Unwrapped
    headings are mandatory. No sampling or representative angle is used.
    """
    angles = z[:, :, 2]
    extent = np.ptp(angles, axis=1)
    err = radius * 0.125 * extent**2
    vertices = z[:, :, None, :2] + offsets(b, angles.ravel()).reshape(
        len(z), 6, len(b), 2
    )
    low = np.min(vertices, axis=(1, 2)) - err[:, None]
    high = np.max(vertices, axis=(1, 2)) + err[:, None]
    return low, high


def suspects(g, b, z, radius, arc):
    lo, hi = enclosure(b, z, radius)
    # Use the larger of the two margins at the final 1024 uniform
    # bins and 2048 adaptive bins with the original speed bound.
    margin = (SAFE + PAD + guard + arc / 2048.0)[:, None]
    lo -= margin
    hi += margin
    if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        raise ValueError("overflow in swept bounding box")
    visit = ((lo <= 0) | (hi >= g.size)).any(1)
    if len(g.ij):
        if g.discs:
            lo -= 0.5 * g.r
            hi += 0.5 * g.r
        rect = sh.box(lo[:, 0], lo[:, 1], hi[:, 0], hi[:, 1])
        visit[g.tree.query(rect)[0]] = True
    return visit


def boxes(g, b, c, t):
    rec = collections.Counter()
    if (
        c.shape != (len(t), 6, 3)
        or len(t) == 0
        or not np.isfinite(c).all()
        or not np.isfinite(t).all()
        or t.min() <= 0
    ):
        return "invalid", rec
    z = T @ (c * t[:, None, None] ** np.arange(6)[None, :, None])
    z[:, :, :2] = g.local(z[:, :, :2])
    z[:, :, 2] -= g.origin[2]
    if not np.isfinite(z).all():
        return "invalid", rec
    radius = np.linalg.norm(b, axis=1).max()
    v = 5.0 * np.diff(z, axis=1)
    arc = np.max(
        np.linalg.norm(v[:, :, :2], axis=2) + radius * np.abs(v[:, :, 2]), axis=1
    )
    first = perf_counter()
    calls = 0
    for j in range(12):
        calls += len(z)
        rec["level"] = j
        if j in (0, 3, 6):
            keep = suspects(g, b, z, radius, arc)
            rec["box_count"] += len(z)
            rec["box_excluded"] += int(np.count_nonzero(~keep))
            z = z[keep]
            arc = arc[keep]
            if not len(z):
                break
        mid = HALF @ z
        diff = z - mid[:, None]
        rad = np.max(
            np.linalg.norm(diff[:, :, :2], axis=2) + radius * np.abs(diff[:, :, 2]),
            axis=1,
        )
        if j < 11:
            rad = np.maximum(rad, arc / (2 << j))
        keep = needs(g, b, mid, SAFE + PAD + rad, rec)
        if not keep.any():
            break
        if calls > 30000 or j == 11:
            rec.update(increment_ms=(perf_counter() - first) * 1.0e3)
            status, other = check(g, b, c, t, "checked")
            other.update(rec)
            other["fallback"] = 1
            return status, other
        z = (HALVES[:, None] @ z[None, keep]).reshape(-1, 6, 3)
        arc = np.tile(arc[keep], 2)
    rec.update(increment_ms=(perf_counter() - first) * 1.0e3)
    rec["leaves"] = (calls + len(t)) // 2
    return "ok", rec
