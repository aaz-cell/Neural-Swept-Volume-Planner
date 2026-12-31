"""Deterministic endpoint, transport, geometric veto and deadline tests."""

from unittest.mock import patch

import numpy as np

from frame11 import World, restore, footprint, repair_aligned, world_check
from protocol import OUT, Grid, write, partition, bc0
from integer11 import joints
from isometry11 import positions, rigid
from test_entry11 import refused


def correction():
    rng = np.random.default_rng(118601)
    records = []
    for i in range(96):
        n = 1 + i % 19
        t = rng.uniform(0.3, 3.0, n)
        g = Grid(np.zeros((3, 3), bool), 1.0, rng.normal(0, 1.0, 3)).setup()
        start = rng.normal(size=3)
        c = np.zeros((n, 6, 3))
        c[:, 0] = start
        yaw = g.origin[2] + 2.0 * np.pi * (i % 5)
        pose = rigid(start, g.origin[2], g.origin[:2], yaw - g.origin[2])[0]
        q = pose + rng.normal(size=(2, 3)) * 0.3
        y, _ = restore(c, t, g, q, yaw)
        ep = joints(y, t)
        end = bc0(q)
        error = max(np.abs(ep[0, -1] - end[3:]).max(), np.abs(ep[1, 0] - end[:3]).max())
        join = np.max(np.abs(ep[0, :-1] - ep[1, 1:]), initial=0.0)
        u = np.linspace(0.0, 1.0, 105)
        oracle = q[0] + (10 * u**3 - 15 * u**4 + 6 * u**5)[:, None] * (q[-1] - q[0])
        err = np.max(abs(positions(y, t, u * t.sum()) - oracle))
        assert max(join, error, err) < 1.0e-10
        records.append(dict(trial=i, segments=n, join=join, endpoint=error, path=err))
    write(OUT / "frame_correction.csv", records)


def attempts():
    a = np.zeros((14, 18), bool)
    a[7, 8] = True
    b = np.array([[-0.28, -0.22], [0.28, -0.22], [0.28, 0.22], [-0.28, 0.22]])
    name = footprint(b)
    g = World(a, 1.0, origin=(17.0, -2.0, 1.91))
    q = rigid(
        np.linspace([4.5, 7.24, 0.0], [12.5, 7.24, 0.0], 9),
        1.91,
        np.array([17.0, -2.0]),
        2 * np.pi,
    )[0]
    t = np.full(8, 2.6)
    refused(repair_aligned, g, name, q, t, mode="unknown")
    refused(repair_aligned, g, name, q, t * 0)
    refused(repair_aligned, g, name, q * np.nan, t)
    refused(repair_aligned, g, name, q, t, cap_ms=-1.0)
    assert repair_aligned(g, name, q, t, cap_ms=1.0e-10).plan is None
    for mode in ("map", "canonical"):

        def solve():
            return repair_aligned(g, name, q, t, cap_ms=1000.0, mode=mode)

        a = solve()
        assert a.plan is not None, a.stats
        c = a.plan.coefficients
        ts = a.plan.durations
        assert not c.flags.writeable and not ts.flags.writeable
        assert a.stats["replay_code"] == a.stats["extra_why"] == "ok"
        blocked = World(np.ones_like(g._grid.a), 1.0, origin=g._grid.origin)
        assert world_check(blocked._grid, name, q, t.sum(), c, ts)[0] != "ok"
        assert world_check(g._grid, name, q, t.sum() + 1.0, c, ts)[0] == "endpoints"
        with patch("frame11.world_check", return_value=("veto", {})):
            assert solve().plan is None
        with patch(
            "frame11.exact.verify", return_value={"code": 0, "status": "unresolved"}
        ):
            assert (
                world_check(g._grid, name, q, t.sum(), c, ts)[0] == "integer_unresolved"
            )

        def reject(g, sc, name, kind, r, p):
            r.update(success=0, reason="injected_veto")

        with patch("frame11.audit_window", side_effect=reject):
            a = solve()
            assert a.plan is None and a.stats["reason"] == "injected_veto"


if __name__ == "__main__":
    correction()
    attempts()
    print("96 endpoint lifts, both registrations, independent vetoes and timeout OK")
