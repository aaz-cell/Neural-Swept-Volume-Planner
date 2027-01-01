"""Additional *offline* review of returned polynomials. Never calls an optimizer.

Call after checking the input, body and coefficient hashes. Reuse results only
for the same input and the identical bytes of BOTH coefficients and durations.
The timed veto11.control audit still runs independently on every success.
"""
from time import perf_counter
from types import FunctionType

import numpy as np

import dyadic11
import threshold11
from block import basis, bc0, joints
from flow11 import limits
from protocol import coeff, partition, SAFE

LEVELS = (90, 95, 100, 110, 120, 140)
TOL = 1.e-7


def clearance(mm):
    """Bind just the threshold, matching audit12.clearance, without global writes."""
    if mm not in LEVELS:
        raise ValueError("unsupported clearance level")
    env = {**vars(threshold11), "SAFE": mm / 1000.0}
    for source in (threshold11.interval, threshold11.threshold):
        fn = FunctionType(source.__code__, env, source.__name__, source.__defaults__)
        fn.__kwdefaults__ = source.__kwdefaults__
        env[source.__name__] = fn
    return env["threshold"]


GATES = {d: clearance(d) for d in LEVELS}


def segment_jerk(c, t):
    """Columns [J_xy in m^2/s^5, J_yaw in rad^2/s^5], one row per segment."""
    # c coefficients are ascending powers in actual seconds, unwrapped heading.
    # A quadratic jerk squared has degree 4. Its Gram matrix in the power
    # basis has entries t**(i+j+1)/(i+j+1) for i,j in {0,1,2}.
    d = c[:, 3:] * np.array([6., 24., 60.])[None, :, None]
    w = 1 + np.add.outer(np.arange(3), np.arange(3))
    j = np.einsum("nia,nij,nja->na", d, t[:, None, None] ** w / w, d)
    return np.column_stack([j[:, 0] + j[:, 1], j[:, 2]])


def _path(c, t, v):
    k = np.minimum(np.searchsorted(t.cumsum(), v), len(t) - 1)
    local = v - np.r_[0., t.cumsum()][k]
    return np.einsum("ni,nij->nj", local[:, None] ** np.arange(6), c[k])


def _diagnostics(c, t, q, t0, start):
    # Reproduce MF12 RMS and the MF11 65-sample lateral diagnostic. Neither
    # sampling grid participates in the safety certificate.
    times = np.linspace(0, t.sum(), max(257, len(t) * 32 + 1))
    e = _path(c, t, times) - _path(coeff(q, t0), t0, times)
    v = t[:, None] * np.linspace(0, 1, 65)
    theta = (basis(v) @ c)[:, :, 2]
    vel = basis(v, 1) @ c
    lateral = np.cos(theta) * vel[:, :, 1] - np.sin(theta) * vel[:, :, 0]
    stops = abs(start[1:, 1:]).max(axis=(1, 2)) < TOL
    adjacent_stop = np.r_[False, stops] | np.r_[stops, False]
    j = segment_jerk(c, t)
    peaks = j.argmax(axis=0)
    rec = dict(
        rms_xy=float(np.sqrt(np.mean((e[:, :2] ** 2).sum(1)))),
        rms_yaw=float(np.sqrt(np.mean(e[:, 2] ** 2))),
        lateral=float(abs(lateral).max()),
        stops=int(stops.sum()),
        min_dt=float(t.min()),
        segments=len(t),
        short_ratio=float(t.min() / (t.sum() / len(t))),
    )
    for col, label in enumerate(("xy", "yaw")):
        i = peaks[col]
        rec.update({
            "jerk_" + label: float(j[:, col].sum()),
            "max_segment_" + label: float(j[i, col]),
            "peak_segment_" + label: int(i),
            "peak_dt_" + label: float(t[i]),
            "peak_by_stop_" + label: int(adjacent_stop[i]),
        })
    return rec


def quality(g, sc, c, t):
    """Return JSON scalars, retaining undecided evidence as a distinct status.

    Fail closed on corrupted inputs. A zero recheck_ok requires investigation.
    Other clearance levels have NO power to promote or select any trajectory.
    """
    tic = perf_counter()
    if SAFE != .09 or dyadic11.tube != "axial":
        raise RuntimeError("MF13 requires the frozen 90 mm axial verifier")
    name, q, t0, _ = sc
    body = partition(name)[0]
    q, t0, c, t = map(np.asarray, (q, t0, c, t))
    if (q.shape != (len(t0) + 1, 3) or c.shape != (len(t), 6, 3)
            or t.ndim != 1 or t0.ndim != 1 or not len(t) or not len(t0)
            or not all(np.isfinite(a).all() for a in (q, t0, c, t))
            or min(t.min(), t0.min()) <= 0
            or t.dtype != np.float64 or c.dtype != np.float64):
        raise ValueError("malformed archive")
    check = dyadic11.verify(g, body, c, t)
    codes, info = limits(c, t)
    end, start = joints(c, t)
    bc = bc0(q)
    pva_err = float(max(abs(start[0] - bc[:3]).max(), abs(end[-1] - bc[3:]).max()))
    seam_err = float(abs(end[:-1] - start[1:]).max(initial=0.))
    time_err = float(abs(t.sum() - t0.sum()))
    ep = float(g.distances(body, q[[0, -1]]).min())
    result = dict(
        dyadic_code=check["code"], dyadic_status=check["status"],
        limits_ok=int((codes == 1).all()), limit_upper=float(info[:, 1].max()),
        pva_err=pva_err, seam_err=seam_err, time_err=time_err,
        endpoint_clearance=ep, endpoint110=int(ep >= .110),
    )
    result.update(_diagnostics(c, t, q, t0, start))
    # Preserve each raw GEOS result, even if another level is informative.
    # A small numerical guard band or work limit can give "unresolved".
    for mm, gate in GATES.items():
        status, lo, _, _, _ = gate(g, body, c, t)
        result[f"status{mm}"] = status
        result[f"p{mm}"] = int(status == "ok" and lo >= mm / 1000.)
    result["recheck_ok"] = int(
        result["p90"] and check["code"] == 1 and result["limits_ok"]
        and pva_err <= TOL and seam_err < TOL and time_err <= TOL
    )
    result["verify_ms"] = (perf_counter() - tic) * 1000.
    return result
