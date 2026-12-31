"""API invariants for both optional reserve controls; no STOMP library needed."""

import sys
from unittest.mock import patch
import numpy as np
from entry11 import World, footprint
from protocol import OUT, write
from test_entry11 import refused
from block import joints


def test():
    body = footprint([[-0.28, -0.22], [0.28, -0.22], [0.28, 0.22], [-0.28, 0.22]])
    q = np.linspace([4.5, 7.24, 0.0], [12.5, 7.24, 0.0], 9)
    t = np.full(8, 2.6)
    cache = q.copy()
    checks = []
    for circle in [False, True]:
        occ = np.zeros((14, 18), bool)
        occ[7, 8] = True
        world = World(occ, 1.0, cylinders=circle)
        for strategy in ["high", "allow"]:

            def run(case, good, ms=500.0):
                sol = world.repair(
                    body, q, t, strategy=strategy, review="joint", cap_ms=ms
                )
                z, p = sol.stats, sol.plan
                assert bool(z["success"]) == good == (p is not None)
                if good:
                    assert z["through_return_ms"] <= ms and z["veto_code"] == "ok"
                    assert z["integer_code"] == 1 and z["lower"] >= 0.09
                    assert (
                        not p.coefficients.flags.writeable
                        and not p.durations.flags.writeable
                    )
                    assert abs(t.sum() - p.durations.sum()) < 1.0e-7
                    j = joints(p.coefficients, p.durations)
                    assert (
                        np.max(abs(j[1, 0, 0] - q[0])) < 1.0e-7
                        and np.max(abs(j[0, -1, 0] - q[-1])) < 1.0e-7
                    )
                    assert np.max(abs(j[0, :-1] - j[1, 1:])) < 1.0e-7
                checks.append(dict(strategy=strategy, cylinders=circle, case=case, **z))
                assert np.array_equal(q, cache) and np.all(t == 2.6)
                return z["reason"]

            for review in ["archive", "deadline", "nested", "chords", "boxes"]:
                refused(world.repair, body, q, t, review=review, strategy=strategy)
            run("pass", True)
            with patch("jointcover11.combined", return_value=("unresolved", {})):
                assert run("deny", False) == "veto_unresolved"
            assert run("expired", False, 1.0e-10) == "timeout"
            run("fresh", True)
    write(OUT / "buffer_api_tests.csv", checks)
    print(
        "buffer proposals",
        len(checks),
        "no external solver dependency",
        "reference11" not in sys.modules,
    )
    assert "reference11" not in sys.modules


if __name__ == "__main__":
    test()
