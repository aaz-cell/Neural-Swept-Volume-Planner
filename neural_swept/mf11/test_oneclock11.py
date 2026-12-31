"""No probability, time budget or veto can mask an unsafe result."""

from entry11 import World, footprint
from protocol import OUT, write
from unittest.mock import patch
import numpy as np
from block import joints
from test_entry11 import refused
from oneclock11 import execute


def test():
    rows = []
    name = footprint([[-0.28, -0.22], [0.28, -0.22], [0.28, 0.22], [-0.28, 0.22]])
    occ = np.zeros((14, 18), bool)
    occ[7, 8] = True
    world = World(occ, 1.0)
    q = np.linspace([4.5, 7.24, 0.0], [12.5, 7.24, 0.0], 9)
    t = np.full(8, 2.6)
    refused(world.repair, name, q, t, review="skip")
    refused(world.repair, name, q, t, strategy="B2", review="deadline")

    def test_case(case, success, cap=500.0):
        result = world.repair(name, q, t, cap_ms=cap, review="deadline")
        p = result.plan
        z = result.stats
        assert bool(z["success"]) == success == (p is not None)
        if p is not None:
            assert z["through_return_ms"] <= cap and z["ms"] <= cap
            assert (
                z["veto_code"] == "ok"
                and z["veto_scheduled"] > 0
                and z["integer_code"] == 1
            )
            assert (
                not p.coefficients.flags.writeable and not p.durations.flags.writeable
            )
            j = joints(p.coefficients, p.durations)
            assert np.max(abs(j[0, :-1] - j[1, 1:])) < 1.0e-7
            assert abs(t.sum() - p.durations.sum()) < 1.0e-7
        rows.append(dict(case=case, **z))

    test_case("unmodified", True)
    with patch("veto11.geos", return_value=("unresolved", {})):
        test_case("predicate_uncertain", False)
        assert rows[-1]["reason"] == "veto_unresolved"
    with patch("veto11.threshold", return_value=("witness", 0.0, 0.0, 1, 1)):
        test_case("hull_refusal", False)
        assert rows[-1]["reason"] == "veto_threshold_witness"
    with patch("oneclock11.ms", return_value=501.0):
        test_case("late_safe", False)
        assert rows[-1]["reason"] == "timeout" and rows[-1]["veto_code"] == "ok"
    test_case("expired", False, 1.0e-9)
    test_case("fresh", True)
    write(OUT / "oneclock_tests.csv", rows)
    print({z["case"]: z["reason"] for z in rows})


if __name__ == "__main__":
    test()
