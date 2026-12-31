"""Run a real request, corrupt an independent replay, and test refusal semantics."""

from entry11 import *
from unittest.mock import patch
from block import joints
from protocol import write, OUT
import sys


def refused(f, *args, **kw):
    try:
        f(*args, **kw)
    except (ValueError, KeyError):
        return
    raise AssertionError("invalid inputs were accepted")


def main():
    refused(footprint, [[1, 1], [-1, -1], [-1, 1], [1, -1]])
    refused(World, [[1, 2], [0, 1]], 0.05)
    a = np.zeros((14, 18), bool)
    a[7, 8] = True
    p = np.array([[-0.28, -0.22], [0.28, -0.22], [0.28, 0.22], [-0.28, 0.22]])
    name = footprint(np.vstack([p, p[0]])[::-1])
    g = World(a, 1.0)
    a[:] = False
    assert g._grid.a[7, 8] and not g._grid.a.flags.writeable
    refused(g.replan, name, [-1, 1], [10, 10])
    refused(g.replan, name, [0, 1], [10.1, 10])
    q = np.linspace([4.5, 7.24, 0.0], [12.5, 7.24, 0.0], 9)
    t = np.full(8, 2.6)
    refused(g.repair, name, q, np.zeros(8))
    refused(g.repair, name, q, t, strategy="oracle")
    refused(g.repair, name, q, t, cap_ms=np.nan)
    refused(g.repair, name, q + np.nan, t)
    refused(g.repair, name, q, t, strategy="detour")
    reports = []

    def run(kind, res, valid=True):
        r, p = res.stats, res.plan
        assert valid == bool(r["success"]) == (p is not None), r
        if valid:
            assert (
                r["integer_code"] == 1
                and r["audit_ms"] > 0
                and r["lower"] >= 0.09
                and r["wrong"] == 0
            )
            assert (
                not p.durations.flags.writeable and not p.coefficients.flags.writeable
            )
            c, d = p.coefficients, p.durations
            x = joints(c, d)
            assert np.max(abs(x[0, :-1] - x[1, 1:]), initial=0.0) <= 1.0e-7
            if kind == "local":
                assert (
                    abs(t.sum() - d.sum()) < 1.0e-7
                    and np.max(abs(x[1, 0, 0] - q[0])) < 1.0e-7
                )
        reports.append(dict(kind=kind, **r))
        print(
            kind,
            r["reason"],
            r["backend_with_adapter_ms"],
            r["through_return_ms"],
            flush=True,
        )

    run("local", g.repair(name, q, t, cap_ms=500.0))
    run("whole", g.replan(name, (7, 4), (7, 12), cap_ms=500.0))
    run("invalid endpoint", g.replan(name, (7, 8), (7, 12)), False)
    run("zero length", g.replan(name, (7, 4), (7, 4)), False)
    run("timeout", g.repair(name, q, t, cap_ms=1.0e-9), False)
    q[0, :] = [8.5, 7.5, 0.0]
    run("blocked start", g.repair(name, q, t, cap_ms=500.0), False)
    q[0, :] = [4.5, 7.24, 0.0]

    def veto(_g, _sc, _name, _kind, row, p):
        row.update(success=0, reason="forced_veto")

    with patch("entry11.audit_window", veto):
        run("injected refusal", g.repair(name, q, t, cap_ms=500.0), False)
    f = World(np.kron(g._grid.a, np.ones((20, 20), bool)), 0.05)
    run("fine", f.repair(name, q, t, strategy="detour", cap_ms=500.0))
    run(
        "raster",
        f.replan(name, (144, 90), (144, 250), strategy="raster", cap_ms=1000.0),
    )
    cyl = World(g._grid.a, 1.0, cylinders=True)
    run(
        "cylinder",
        cyl.replan("jackal", (7, 4), (7, 12), strategy="axial", cap_ms=500.0),
    )
    write(OUT / "entry_checks.csv", reports)


if __name__ == "__main__":
    main()
