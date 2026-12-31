"""Test the public boundary including error, deadline and asynchronous refusal paths."""

from clock11 import timed, replay_candidate
from route_clock11 import solve, supplement
from protocol import *
from block import joints
from threshold11 import threshold


def test():
    # A distant cell keeps the real point/area map nonempty, but the
    # example still has an exactly feasible immutable trajectory.
    q = np.array([[1.5, 2.5, 0.0], [3.5, 2.5, 0.0], [5.5, 2.5, 0.0]])
    t = np.full(2, 4.0)
    obs = np.array([[6.5, 4.5]])
    body = partition("rect")[0]
    a = np.zeros((6, 8), bool)
    a[4, 6] = 1
    g = Grid(a, 1.0).setup()
    sc = "rect", q, t, obs
    records = []
    for k in ("base", "walls", "screen", "memo"):
        for fast in (True, False):
            r, p = timed(g, sc, k, 2000, accelerated=fast)
            assert p is not None and r["success"]
            assert np.allclose(joints(p.coefficients, p.durations)[1, 0], bc0(q)[:3])
            replay_candidate(g, sc, r, p)
            assert r["success"] and not r["wrong"] and r["replay_code"] == "ok"
            short, blocked = timed(g, sc, k, 0.000001, accelerated=fast)
            assert (
                blocked is None
                and not short["success"]
                and short["reason"] == "timeout"
            )
            records.append(
                dict(
                    method=k,
                    fast=fast,
                    passed=1,
                    lower=r["lower"],
                    replay_error=r["replay_bound_error"],
                )
            )
    # Data outside a certified static map may not reuse previous conclusions.
    b = a.copy()
    b[2, 1] = True
    blocked = Grid(b, 1.0).setup()
    r, p = timed(blocked, sc, "memo", 2000.0)
    assert not r["success"] and p is None
    for bad in (0.0, -0.2, np.nan, np.inf):
        try:
            timed(g, sc, "memo", bad)
        except ValueError:
            pass
        else:
            raise AssertionError("bad cap")
    for invalid in [
        ("rect", q, t * 0.0, obs),
        ("rect", q[:-1], t, obs),
        ("rect", q * np.nan, t, obs),
    ]:
        try:
            timed(g, invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("nonfinite")
    task = (7, (2, 1), (2, 5), 4.0)
    for k in ("turn", "bracket"):
        r, p = solve(g, task, "rect", k, 2000)
        assert p is not None and r["success"] and r["independent_inside"] > 0
        supplement(g, "rect", r, p)
        assert r["success"] and not r["wrong"]
        assert not solve(g, task, "rect", k, 0.000001)[0]["success"]
        records.append(dict(method=k, fast=1, passed=r["success"], lower=r["lower"]))
    write(OUT / "release_tests.csv", records)
    print("positive, veto, PVA, bad input, tiny deadline", len(records))


if __name__ == "__main__":
    test()
