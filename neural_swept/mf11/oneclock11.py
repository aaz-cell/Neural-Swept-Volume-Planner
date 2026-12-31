"""End-to-end cap including three independent representations. No fallback clocks."""

from common11 import common
from veto11 import finish, control
from trial11 import startup
from flat11 import trial_flat
from integer11 import paired11, now, ms, BASES, OUT
import json
from pathlib import Path
import numpy as np
import sys

SPEC = json.loads(Path(__file__).with_suffix(".json").read_text())


def execute(g, sc, name, method, cap, *, verification="checked", backend=common):
    """Every method receives exactly one call of the same geometry pipeline."""
    start = now()
    shape, poses, seconds, points = sc
    q = np.array(poses, order="C", dtype=np.float64, copy=True)
    t = np.array(seconds, order="C", dtype=np.float64, copy=True)
    if (
        shape != name
        or t.ndim != 1
        or q.shape != (len(t) + 1, 3)
        or not np.isfinite(t).all()
        or t.min() <= 0
        or not np.isfinite(q).all()
        or cap <= 0
        or not np.isfinite(cap)
    ):
        raise ValueError("bad input to timed repair")
    task = (shape, q, t, points)
    if method == "detour":
        if g.discs or g.r >= 0.1:
            raise ValueError("fine occupancy cells required")
        r, p = trial_flat(g, task, name, method, cap)
    else:
        r, p = backend(g, task, name, method, cap)
    r.update(before_veto_ms=ms(start), provisional=int(p is not None))
    if p is not None:
        p = finish(g, task, name, r, p, verification)
        if p is not None:
            p.coefficients.setflags(write=False)
            p.durations.setflags(write=False)
    dt = ms(start)
    r.update(ms=dt, over=max(0.0, dt - cap), before_deadline=r["reason"])
    if dt > cap:
        r.update(success=0, reason="timeout")
        p = None
    if (p is not None) != bool(r["success"]):
        raise RuntimeError("invalid final state")
    return r, p


def run(split):
    names = SPEC["additional"].get(split, SPEC["methods"])
    startup(names)
    ext = {"population": SPEC["counts"][split]} if split in SPEC["counts"] else {}
    paired11.compare(
        "oneclock_" + split,
        split,
        False,
        names,
        SPEC["cap_ms"],
        SPEC["seed"],
        execute,
        control,
        stamp=SPEC,
        **ext
    )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
