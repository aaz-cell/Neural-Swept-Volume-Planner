"""Offline caller tests on solid raster maps, including reversed and rotated input frames."""

from unittest.mock import patch
import numpy as np
import shapely as sh
from entry11 import World, footprint
from test_entry11 import refused
from protocol import SAFE, write, OUT, pin, partition
from shellgraph11 import attempt


def tests():
    pin()
    rng = np.random.default_rng(121460)
    name = footprint(
        [
            [-0.34, -0.24],
            [0.34, -0.24],
            [0.34, -0.16],
            [0.15, -0.16],
            [0.15, 0.24],
            [-0.34, 0.24],
        ]
    )
    rows = []
    for j in range(36):
        pitch = 0.05
        cells = rng.random((75, 93)) < rng.uniform(0.0, 0.8)
        if j == 0:
            cells[:] = False
        if j == 1:
            cells[:] = True
        origin = (*rng.uniform(-4, 4, 2), rng.uniform(-4, 4))
        left = World(cells, pitch, origin)
        right = World(cells, pitch, origin, merge_rows=True)
        probes = np.c_[
            left._grid.world(
                np.c_[rng.integers(75, size=128), rng.integers(93, size=128)]
            ),
            rng.uniform(-7, 7, 128),
        ]
        # Polygon distances can be zero in a filled cell. Also check points
        # and strict interior misses by directly asking both spatial indices.
        b = partition(name)[0]
        x = left._grid.distances(b, probes)
        y = right._grid.distances(b, probes)
        error = np.max(np.abs(x - y))
        assert error < 1e-10
        u = rng.random((65, 2)) * left._grid.size
        if cells.any():
            check = [
                g._grid.tree.query_nearest(
                    sh.points(u), return_distance=True, all_matches=False
                )[1]
                for g in (left, right)
            ]
            assert np.max(np.abs(check[1] - check[0])) < 1.0e-10
        rows.append(
            dict(
                case="map",
                id=j,
                error=error,
                cells=cells.sum(),
                runs=len(right._grid.ij),
            )
        )
    refused(World, cells, 0.05, merge_rows=True, cylinders=True)
    coarse = World(cells, 0.6)
    refused(coarse.replan, name, (12, 21), (55, 56), strategy="compact_shell16")
    fine = np.zeros((129, 174), bool)
    fine[32:103, 75:94] = True
    for i, phi in enumerate((0.0, 0.87, -2.43, 3.42)):
        w = World(fine, 0.05, (0.45, -4.0, phi), merge_rows=True)
        a = (45, 24)
        b = (74, 145)
        for k in (16, 32):
            saved = []
            for mode in ("compact_demand", "compact_shell"):
                strategy = mode + str(k)
                x = w.replan(name, a, b, cap_ms=600.0, strategy=strategy)
                assert (
                    x.plan is not None
                    and x.stats["success"]
                    and x.stats["lower"] >= SAFE
                )
                assert (
                    x.stats["through_return_ms"]
                    >= x.stats["backend_with_adapter_ms"]
                    > 0
                )
                assert (
                    x.stats["guard_code"] == "ok"
                    and x.stats["integer_code"] == 1
                    and x.stats["audit_ms"] > 0
                )
                assert not x.plan.coefficients.flags.writeable
                saved.append(x.plan.coefficients)
                rows.append(dict(case="full_route", id=i, strategy=strategy, **x.stats))
                for ab, ms in (
                    ([a, b], 1e-10),
                    ([a, (46, 82)], 500.0),
                    ([a, a], 500.0),
                ):
                    z = w.replan(name, *ab, cap_ms=ms, strategy=strategy)
                    assert not z.stats["success"] and z.plan is None
            assert np.array_equal(*saved)

        def veto(g, task, name, k, r, plan):
            r.update(success=0, wrong=1, reason="test_veto")

        with patch("entry11.audit_route", veto):
            result = w.replan(name, a, b, strategy="compact_shell32")
            assert result.plan is None and result.stats["reason"] == "test_veto"
    write(OUT / "rooms_tests.csv", rows)
    print("36 rasters, 16 routed, 48 failure / timeout and 4 veto controls")


if __name__ == "__main__":
    tests()
