"""Paired local MINCO fixtures. Obstacles are points, not solid walls."""

import numpy as np
from regions2 import SHAPES, partition

CASES = "open single random dense narrow elbow S spin coupled shared opposite switch interior multiple".split()


def make(case, seed):
    rng = np.random.default_rng(4129 + seed + 100 * CASES.index(case))
    name = list(SHAPES)[seed % 7]
    p, b, parts, w = partition(name)
    top = p[:, 1].max()
    bottom = p[:, 1].min()
    X = np.array([-0.82, -0.26, 0.27, 0.82])
    y = rng.uniform(-0.06, 0.06, 4)
    a = rng.uniform(-0.1, 0.1, 4)
    dt = np.full(3, 1.5)
    gap = rng.uniform(0.018, 0.105)
    o = []

    def walls(center, dist):
        return [
            [x, center(x) + h]
            for x in np.linspace(-0.67, 0.67, 5)
            for h in [top + dist, bottom - dist]
        ]

    if case == "open":
        o = [[0, 2.1], [0.5, -1.7]]
    if case == "single":
        o = [[rng.uniform(-0.22, 0.22), top + gap]]
    if case in ("random", "dense"):
        for i in range(6 if case == "random" else 14):
            side = rng.choice([-1, 1])
            o.append(
                [
                    rng.uniform(-0.7, 0.7),
                    (top if side == 1 else bottom) + side * rng.uniform(-0.025, 0.35),
                ]
            )
    if case == "narrow":
        o = walls(lambda x: 0, gap)
    if case == "elbow":
        X = np.array([-0.84, -0.32, 0.01, 0])
        y += np.array([0, 0, 0.26, 0.87])
        a += np.array([0, 0.25, 1.23, 1.57])
        o = [
            [-0.54, top + gap],
            [-0.44, top + gap],
            [0.45, -0.38],
            [0.48, 0.17],
            [0.47, 0.5],
            [-0.48, 0.68],
        ]
    if case == "S":
        y += np.array([-0.16, 0.17, -0.17, 0.16])
        a += np.array([0.25, -0.25, -0.25, 0.25])
        o = walls(lambda x: -0.13 * np.sin(6 * x), gap + 0.06)
    if case in ("spin", "coupled"):
        a += np.array([2.65, 3.3, 4.45, 5.25])
        dt[:] = 1.35
        if case == "spin":
            X = np.zeros(4)
            y[:] = 0
        else:
            dt[:] = 1.08
        radius = np.linalg.norm(p, axis=1).max()
        o = [[0.04, radius + gap - 0.095], [-0.13, -radius - gap + 0.075], [0.55, 0.31]]
    if case == "shared":
        # Bias toward an exported Voronoi junction, including interior contacts.
        k = int(rng.integers(8))
        pts = parts[k][0]
        o = [pts[np.argmin(np.linalg.norm(pts, axis=1))] + rng.normal(0, 0.02, 2)]
    if case == "opposite":
        o = [
            [-0.13, top + gap],
            [0.12, bottom - gap],
            [0.28, top + gap],
            [-0.26, bottom - gap],
        ]
    if case == "switch":
        a += np.array([-0.5, 0.42, -0.5, 0.46])
        o = walls(lambda x: 0, gap + 0.065)
    if case == "interior":
        X = np.array([-1.2, -0.85, 0.85, 1.2])
        a[:] = 0
        y[:] = 0
        dt[:] = [1.5, 2.4, 1.5]
        o = [[rng.uniform(-0.09, 0.09), top - 0.03]]
    if case == "multiple":
        X = np.array([-0.75, 0.55, -0.48, 0.78])
        y *= 0.4
        o = [[0, top + gap], [0.04, bottom - gap]]
        dt[:] = 2.2
    q = np.c_[X, y, np.unwrap(a)]
    return name, q, dt, np.asarray(o, float)


def clear_ends(scene):
    """Keep q, times and number of obstacles. Move only blocked points, deterministically."""
    import shapely as sh

    name, q, dt, obs = scene
    p = partition(name)[0]

    def pose(z):
        x, y, a = z
        return sh.Polygon(
            p @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + [x, y]
        )

    endpoints = sh.union_all([pose(q[0]), pose(q[-1])])
    changed = obs.copy()
    angle = 2 * np.pi * np.arange(96) / 96
    rays = np.c_[np.cos(angle), np.sin(angle)]
    for i, x in enumerate(obs):
        if not endpoints.covers(sh.Point(x)):
            continue
        ring = x + np.arange(1, 151)[:, None, None] * 0.01 * rays
        choices = ring.reshape(-1, 2)
        valid = sh.distance(endpoints, sh.points(choices)) >= 0.01
        valid &= (
            np.linalg.norm(choices[:, None] - changed[None], axis=-1).min(1) > 0.003
        )
        if not valid.any():
            raise ValueError("endpoint projection failed")
        changed[i] = choices[valid][0]
    assert not sh.intersects(endpoints, sh.points(changed)).any()
    return name, q, dt, changed
