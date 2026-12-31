"""Return both coefficients and durations or no solution. Independent strict replay vetoes."""

from exchange11 import *
from hull11 import audit_hulls
from dataclasses import dataclass
import shapely as sh


@dataclass(frozen=True)
class Plan:
    coefficients: np.ndarray
    durations: np.ndarray


def verified(sc, grid=None, method=None, cap=35.0, steps=8, second=False):
    name, raw, t, o = sc
    q = arr(raw)
    t = arr(t)
    if (
        q.shape != (len(t) + 1, 3)
        or t.ndim != 1
        or len(t) < 2
        or not np.isfinite(t).all()
        or t.min() <= 0
        or not np.isfinite(q).all()
    ):
        raise ValueError(
            "expect finite poses and positive durations with at least two segments"
        )
    if not np.isfinite(cap) or cap <= 0 or not isinstance(steps, int) or steps < 0:
        raise ValueError("require a positive cap and nonnegative step count")
    if grid is not None:
        if not hasattr(grid, "tree"):
            raise ValueError(
                "initialize complete grid geometry with Grid.setup before planning"
            )
        if type(grid.discs) not in (bool, np.bool_):
            raise ValueError("ambiguous solid type")
        if not np.isfinite(np.asarray(grid.a, float)).all():
            raise ValueError("invalid map")
    elif second:
        raise ValueError("the second GEOS gate requires a map")
    if not sh.Polygon(partition(name)[0]).is_valid:
        raise ValueError("invalid footprint")
    if method is None:
        method = "fast_bandcoarse-2" if grid is None else "fast_base"
    if not method.startswith("fast_") or "oracle" in method or "hindsight" in method:
        raise ValueError("choose an online MF11 method")
    solution = {}
    r, c = plan(
        grid,
        (name, q, t, o),
        cfg(method, cap=cap, steps=steps),
        solution=solution,
        second=second,
    )
    if not r["success"]:
        assert not solution and c is None
        return r, None
    return r, Plan(**solution)


def test():
    from protocol import load

    n = "rect"
    q = np.array([[1.0, 1.0, 0.0], [2.0, 1.0, 0.0], [3.0, 1.0, 0.0]])
    t = np.array([3.0, 3.0])
    sc = (n, q, t, np.array([[7.0, 7.0]]))
    a = np.zeros((9, 10), bool)
    g = Grid(a, 0.5).setup()
    r, z = verified(sc, g, second=True)
    assert r["success"] and r["dual_queries"] > 0
    assert z.coefficients.shape == (2, 6, 3) and np.array_equal(z.durations, t)
    a[2, 2] = True
    r, z = verified(sc, Grid(a, 0.5).setup(), second=True)
    assert not r["success"] and z is None
    a[:] = False
    r, z = verified(sc, Grid(a, 0.5).setup(), second=True, cap=0.000001)
    assert z is None and r["reason"] == "timeout"
    print("verified plan, endpoint rejection and timeout rejection OK")


if __name__ == "__main__":
    test()
