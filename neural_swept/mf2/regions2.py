"""Geometric support of the eight network codes, in export order."""

from pathlib import Path
import numpy as np
import shapely as sh
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "results/top2/shared.txt"


def read():
    result = {}
    with WEIGHTS.open() as f:
        assert f.readline().strip() == "NS_TOP2_10_48_v1"
        for name in ["T", "long", "L", "circle"]:
            p = np.array(
                [
                    list(map(float, f.readline().split()))
                    for _ in range(int(f.readline()))
                ]
            )
            b = np.array([list(map(float, f.readline().split()[:3])) for _ in range(8)])
            result[name] = (p, b)
    for name, pts in dict(
        rect=[[-4, -3], [4, -3], [4, 3], [-4, 3]],
        U=[[-5, -4], [5, -4], [5, 4], [2, 4], [2, -1], [-2, -1], [-2, 4], [-5, 4]],
        comb=[
            [-5, -4],
            [5, -4],
            [5, 4],
            [3, 4],
            [3, -1],
            [1, -1],
            [1, 3],
            [-1, 3],
            [-1, -1],
            [-3, -1],
            [-3, 4],
            [-5, 4],
        ],
    ).items():
        p = np.array(pts, dtype=float) / 10
        ring = sh.Polygon(p).exterior
        x = sh.get_coordinates(
            sh.line_interpolate_point(ring, np.arange(256) / 256, normalized=True)
        )
        c = [x[0]]
        for _ in range(7):
            c.append(x[((x[:, None] - c) ** 2).sum(-1).min(1).argmax()])
        result[name] = (p, np.c_[c, np.zeros(8)])
    return result


SHAPES = read()


@lru_cache(None)
def partition(name):
    p, b = SHAPES[name]
    b = b.copy()
    body = sh.Polygon(p)
    tiles = sh.get_parts(
        sh.voronoi_polygons(sh.MultiPoint(b[:, :2]), extend_to=body.envelope)
    )
    parts = []
    for i, v in enumerate(b):
        (tile,) = [t for t in tiles if t.covers(sh.Point(v[:2]))]
        cell = body.intersection(tile)
        polys = [g for g in sh.get_parts(cell) if g.area > 1e-14]
        assert polys and all(
            g.geom_type == "Polygon" and not g.interiors for g in polys
        )
        from shapely.geometry.polygon import orient

        loops = [np.array(orient(g).exterior.coords)[:-1] for g in polys]
        radius = np.linalg.norm(np.vstack(loops) - v[:2], axis=1).max()
        if not v[2]:
            v[2] = radius + 1e-8
        assert radius <= v[2] + 1e-12
        parts.append(loops)
    cells = [sh.union_all([sh.Polygon(g) for g in loops]) for loops in parts]
    assert body.symmetric_difference(sh.union_all(cells)).area < 1e-10
    assert abs(sum(g.area for g in cells) - body.area) < 1e-10
    return p, b, parts, np.array([g.area / body.area for g in cells])


def fixed(q, x, b, mode):
    y = q[:, :2, None] + np.einsum(
        "ijt,kt->ijk",
        np.array(
            [[np.cos(q[:, 2]), -np.sin(q[:, 2])], [np.sin(q[:, 2]), np.cos(q[:, 2])]]
        ).transpose(2, 0, 1),
        b[:, :2],
    )
    d = np.linalg.norm(y - x[None, :, None], axis=1).min(0)
    return np.argsort(d, kind="stable")[
        : {"top1": 1, "top2": 2, "top4": 4, "all": 8}[mode]
    ]
