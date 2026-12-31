"""Adversarial and differential checks for the independent rational proof."""

from fractions import Fraction as F
from dyadic11 import *


def machin():
    def atan(n):
        def partial(k):
            return sum(F((-1) ** j, (2 * j + 1) * n ** (2 * j + 1)) for j in range(k))

        return partial(16), partial(17)

    a, b = atan(5)
    x, y = atan(239)
    val = 1727108826178
    assert val < (8 * a - 2 * y) * 2**40 < (8 * b - 2 * x) * 2**40 < val + 1


def simple():
    body = np.array([[-0.25, 0.15], [0.25, 0.15], [0.25, -0.15], [-0.25, -0.15]])
    occ = np.zeros((10, 10), bool)
    occ[5, 5] = True
    g = Grid(occ, 1.0).setup()

    def test(p, grid=g, b=body):
        c = np.zeros((1, 6, 3))
        c[0, 0] = p
        return verify(grid, b, c, [1.0])["status"]

    assert test([4.66 - 1.0e-6, 5.5, 0]) == "ok"
    for x in [4.66 - 1.0e-10, 4.66, 4.66 + 1.0e-10, 4.661, 5.0, 5.5]:
        assert test([x, 5.5, 0]) == "clearance_unresolved"
    assert test([5.5, 5.5, 0], b=5 * body) == "clearance_unresolved"
    assert test([5.5, 5.5, 0], b=body * [5, 0.1]) == "clearance_unresolved"
    assert test([0.34 - 0.00001, 4.0, 0]) == "clearance_unresolved"
    assert test([0.34 + 0.00001, 4.0, 0]) == "ok"
    h = Grid(occ, 1.0, discs=True).setup()
    assert (
        test([4.75, 4.83, 0], h) == "ok"
        and test([4.75, 4.83, 0], g) == "clearance_unresolved"
    )
    assert test([5.5, 5.5, 0], h) == "clearance_unresolved"
    # Both endpoints clear, interior at 180 degrees crosses the cell.
    c = np.zeros((1, 6, 3))
    c[0, 0] = [4.6, 5.5, np.pi / 2]
    c[0, 3:, 2] = np.array([10.0, -15.0, 6.0]) * np.pi / (4.0 ** np.arange(3, 6))
    assert verify(g, body * [3, 1], c, [4])["code"] == 0
    c[0, 0, 0] = 2.3
    assert verify(g, body * [3, 1], c, [4])["code"] == 1
    assert verify(g, body * [3, 1], c, [4], 1)["code"] != 1
    c[0, 3:, 2] *= 2.0
    assert verify(g, body * [3, 1], c, [4])["code"] == -2
    c[0, 3:, 2] = 0.0
    d = np.repeat(c, 2, axis=0)
    d[1, 0, 0] += 1.0e-5
    assert verify(g, body, d, [4, 4])["code"] == -4
    c[0, 0, 0] = np.nan
    try:
        verify(g, body, c, [4])
    except ValueError:
        pass
    else:
        raise AssertionError("NaN accepted")


def randomized():
    rng = np.random.default_rng(115301)
    rows = []
    for j in range(600):
        a = rng.random((20, 24)) < 0.085
        pitch = [0.05, 0.34, 1.25][j % 3]
        o = rng.normal(size=3) * np.array([1.0e3, 1.0e3, 39])
        g = Grid(a, pitch, o, bool((j // 3) % 2)).setup()
        name = ["rect", "L", "U", "jackal", "circle"][j % 5]
        body = partition(name)[0] * [0.12, 0.7, 1.1][j % 3]
        xyz = np.r_[g.world(rng.uniform([1, 1], [17, 21])), rng.uniform(-12.0, 12.0)]
        delta = rng.uniform(-1, 1, 3) * np.array([pitch, pitch, 3.0])
        c = np.zeros((1, 6, 3))
        c[0, 0] = xyz
        c[0, 3:] = delta[None, :] * (
            (np.array([10.0, -15.0, 6.0]) / 5.0 ** np.arange(3, 6))[:, None]
        )
        r = verify(g, body, c, [5.0])
        # GEOS discrete witness here is a falsification check only.
        points = xyz[None, :] + delta[None, :] * np.linspace(0, 1, 601)[:, None]
        upper = g.distances(body, points).min()
        assert (upper >= 0.09 and r["code"] == 1) or (
            upper < 0.091 and r["code"] == 0
        ), (j, upper, r)
        rows.append(dict(j=j, shape=name, pitch=pitch, disc=g.discs, upper=upper, **r))
    write(OUT / (root.name + "_tests.csv"), rows)
    print(collections.Counter(r["status"] for r in rows))


if __name__ == "__main__":
    machin()
    simple()
    randomized()
