"""Minimal local, real-area, offline repair and independent replay."""

import io, json, sys
import numpy as np
from protocol import OUT, atomic
from entry11 import World, footprint
from block import joints
from data7 import coeff
import dyadic11


def demo():
    # A closed occupied 1 m x 1 m square [8,9] x [7,8].
    bitmap = np.zeros((14, 18), dtype=bool)
    bitmap[7, 8] = True
    vertices = np.asarray([[-0.28, -0.22], [0.28, -0.22], [0.28, 0.22], [-0.28, 0.22]])
    world = World(bitmap, 1.0)
    name = footprint(vertices)
    q = np.linspace([4.5, 7.24, 0.0], [12.5, 7.24, 0.0], 9)
    t = np.full(8, 2.6)
    # The fourth interior knot lies inside the obstacle.
    assert world._grid.distances(vertices, q[[4]])[0] == 0.0
    # Use 500 ms to allow for a cold Python import in a fresh interpreter.
    # No smoke-test timings are included in the 35 ms experiments.
    a = world.repair(name, q, t, cap_ms=500.0, strategy="gate", review="nested")
    if a.plan is None:
        print("No trajectory:", a.stats["reason"], file=sys.stderr)
        return 1
    c = a.plan.coefficients
    times = a.plan.durations
    b = dyadic11.verify(world._grid, vertices, c, times)
    if b["status"] != "ok":
        raise RuntimeError("veto on replay")
    x = joints(c, times)
    assert abs(times.sum() - t.sum()) <= 1.0e-7
    assert np.max(abs(x[1, 0, 0] - q[0])) <= 1.0e-7
    assert np.max(abs(x[0, -1, 0] - q[-1])) <= 1.0e-7
    # Keep the refusal test independent. No cached a.plan may escape here.
    qbad = q.copy()
    qbad[0, :2] = [8.5, 7.5]
    failed = world.repair(name, qbad, t, cap_ms=500.0, review="nested")
    if failed.plan is not None:
        raise RuntimeError("fixed collision released")
    data = io.BytesIO()
    np.savez_compressed(
        data,
        occupancy=bitmap,
        resolution=1.0,
        polygon=vertices,
        initial_q=q,
        initial_c=coeff(q, t),
        initial_t=t,
        coefficients=c,
        durations=times,
    )
    dest = OUT / "example" / "repair.npz"
    atomic(dest, data.getvalue())
    summary = dict(
        free_SE2=True,
        result=a.stats["reason"],
        trajectory=str(dest),
        duration_s=float(times.sum()),
        certified_lower_m=float(a.stats["lower"]),
        independent=b["status"],
        blocked_start=failed.stats["reason"],
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(demo())
