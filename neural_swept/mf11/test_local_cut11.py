"""Restrict the optional filters to validated map types. None may allow a plan."""

import numpy as np
from unittest.mock import patch
from entry11 import World, footprint
from protocol import OUT, write
from test_entry11 import refused


def test():
    name = footprint([[-0.25, -0.22], [0.25, -0.22], [0.25, 0.22], [-0.25, 0.22]])
    a = np.zeros((200, 248), bool)
    # The straight trajectory collides, the obstacle can be passed laterally.
    a[76:79, 116:121] = True
    q = np.linspace([2.0, 4.0, 0.0], [9.0, 4.0, 0.0], 11)
    t = np.full(10, 2.6)
    source = World(a, 0.05)
    large = World(a, 0.1)
    circles = World(a, 0.05, cylinders=True)
    a[80, 40] = True
    blocked = World(a, 0.05)
    rows = []
    for policy in ["pin", "defer", "crop"]:
        kw = dict(strategy=policy, review="joint")
        for w in (large, circles):
            refused(w.repair, name, q, t, **kw)
        refused(source.repair, name, q, t, strategy=policy)
        for w, expect in ((source, True), (blocked, False)):
            sol = w.repair(name, q, t, cap_ms=1200.0, **kw)
            assert bool(sol.stats["success"]) == (sol.plan is not None) == expect
            if expect:
                assert not sol.plan.coefficients.flags.writeable
                assert sol.stats["integer_code"] == 1 and sol.stats["veto_code"] == "ok"
                with patch("jointcover11.combined", return_value=("unresolved", {})):
                    reject = w.repair(name, q, t, cap_ms=1200.0, **kw)
                    assert (
                        reject.plan is None
                        and reject.stats["reason"] == "veto_unresolved"
                    )
            rows.append(dict(policy=policy, **sol.stats))
            expired = w.repair(name, q, t, cap_ms=1.0e-9, **kw)
            assert not expired.stats["success"] and expired.plan is None
    write(OUT / "ordered_api_tests.csv", rows)
    print("review/crop API checks", len(rows))


if __name__ == "__main__":
    test()
