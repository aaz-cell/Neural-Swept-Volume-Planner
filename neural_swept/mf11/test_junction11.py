"""Force a failed first graph to exercise the supplemental branch and all vetoes."""

from unittest.mock import patch
import numpy as np
import junction11 as j
from protocol import pin, OUT, write, Grid
from closure11 import check


def test():
    pin()
    rows = []
    g = np.ones((9, 9), bool)
    g[4] = False
    g[:, 4] = False
    grid = Grid(g, 1.0).setup()
    assert j.shapes() == j.shapes()

    def stub(*args):
        return (
            dict(queries=0, steps=0, reason="front", wrong=0, success=0, audit_ms=0.0),
            None,
        )

    for name in ("U", "fork11"):
        for direction in (-1, 1):
            # Source and target do not themselves intersect the corner.
            a = np.array([0.0, direction * np.pi * 0.5])
            ends = np.c_[
                4.5 + np.array([-2.0, 2.0])[:, None] * np.c_[np.cos(a), np.sin(a)], a
            ]
            q = np.linspace(ends[0], ends[1], 8)
            seconds = np.full(7, 3.0)
            sc = (name, q, seconds, np.empty((0, 2)))
            with patch.object(j, "common", side_effect=stub):
                for arm, limit in [
                    ("centred", 1000.0),
                    ("swing", 1000.0),
                    ("swing", 1.0e-9),
                ]:
                    r, p = j.execute(grid, sc, name, arm, limit)
                    ok = bool(r["success"])
                    assert ok == (p is not None)
                    if limit < 1:
                        assert not ok and r["reason"] == "timeout"
                    if arm == "centred" and name == "U":
                        assert not ok
                    if arm == "swing" and limit > 1:
                        assert (
                            ok
                            and r["junction_shifts"] > 0
                            and r["integer_code"] == 1
                            and r["veto_code"] == "ok"
                        ), r
                        assert check(grid, sc, p.coefficients, p.durations)[0]
                    rows.append(
                        dict(name=name, direction=direction, arm=arm, limit=limit, **r)
                    )
                with patch.object(
                    j.exact, "verify", return_value={"code": 0, "status": "unresolved"}
                ):
                    r, p = j.execute(grid, sc, name, "swing", 1000.0)
                    assert (
                        p is None
                        and r["reason"] == "junction_unresolved"
                        and not r["success"]
                    )
                with patch("veto11.validate", return_value=("independent", {})):
                    r, p = j.execute(grid, sc, name, "swing", 1000.0)
                    assert (
                        p is None
                        and r["reason"] == "veto_independent"
                        and not r["success"]
                    )
    write(OUT / "junction_tests.csv", rows)
    print("tested", len(rows), "plus 8 forced vetoes")


if __name__ == "__main__":
    test()
