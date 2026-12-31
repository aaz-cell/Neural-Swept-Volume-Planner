"""Standalone continuous *positive* check for the recess case, figure 17.

Only CPython's standard library is used. Hashes, pose, time and contour are
fixed to the single archived motion. No trust in simulator outcomes or in
another verifier's clearance labels. A negative answer from one of the
sufficient tests means 'could not certify', never 'collision'.
"""

from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import argparse
import json
import math
import runpy
import struct
import zipfile

ROOT = Path(__file__).resolve().parent
one = runpy.run_path(str(ROOT / "corner_proof11.py"))
require = one["require"]
U = 10**14
R = Q(51, 100)
VERTICES = [
    [-0.40, -0.30],
    [0.40, -0.30],
    [0.40, -0.14],
    [0.06, -0.14],
    [0.06, 0.12],
    [0.40, 0.12],
    [0.40, 0.30],
    [-0.40, 0.30],
]


def rectangles():
    """Closed union equivalent to the binary64 polygon from even4.json."""
    require(
        json.loads((ROOT / "even4.json").read_text())["bay11"] == VERTICES,
        "unexpected geometry",
    )
    # Split at x=0.06. Two prongs on the right share edges with the solid left piece.
    for a, b, c, d in [
        (-0.4, 0.06, -0.3, 0.3),
        (0.06, 0.4, 0.12, 0.3),
        (0.06, 0.4, -0.3, -0.14),
    ]:
        v = [(Q(x), Q(y)) for x in (a, b) for y in (c, d)]
        require(max(x * x + y * y for x, y in v) < R * R, "vertex outside radius bound")
        yield v


def controls(rows, duration, k=0):
    """For the k-th physical derivative of a vector quintic over a segment."""
    n = 5 - k
    x = [
        Q(math.factorial(i + k), math.factorial(i)) * duration**i for i in range(n + 1)
    ]
    return [
        tuple(
            sum(
                Q(math.comb(j, i), math.comb(n, i)) * x[i] * rows[i + k][p]
                for i in range(j + 1)
            )
            for p in range(3)
        )
        for j in range(n + 1)
    ]


def halves(poly):
    a, b = [], []
    while poly:
        a.append(poly[0])
        b.append(poly[-1])
        poly = [
            tuple((x + y) / 2 for x, y in zip(u, v)) for u, v in zip(poly, poly[1:])
        ]
    return a, b[::-1]


def dynamics(poly, k, count, depth=0):
    speed, turn = [(Q(5, 4), Q(21, 10)), (Q(31, 20), Q(9, 2))][k - 1]
    if all(x * x + y * y <= speed**2 and abs(h) <= turn for x, y, h in poly):
        count["derivative_leaves"] += 1
        return
    require(depth < 16, "derivative unresolved")
    for side in halves(poly):
        dynamics(side, k, count, depth + 1)


def hull(points):
    def chain(v):
        out = []
        for x, y in v:
            while len(out) > 1:
                a, b = out[-2]
                c, d = out[-1]
                if (c - a) * (y - b) > (d - b) * (x - a):
                    break
                out.pop()
            out.append((x, y))
        return out

    v = sorted(set(points))
    return v if len(v) < 3 else chain(v)[:-1] + chain(v[::-1])[:-1]


def separates(h, i, j, r):
    """Test distance from zero to hull minus the closed unit cell, all integers."""
    dx = i * U
    dy = j * U
    p = hull((a - dx - x, b - dy - y) for a, b in h for x in (0, U) for y in (0, U))
    # A polygon edge whose inward plane separates the whole polygon.
    for (x, y), (a, b) in zip(p, p[1:] + p[:1]):
        c = x * b - y * a
        if c < 0 and c * c >= r * r * ((x - a) ** 2 + (y - b) ** 2):
            return True
    # Vertex possibility. Check the separating halfspace against EVERY vertex.
    for x, y in p:
        d = x * x + y * y
        if d >= r * r and all(x * a + y * b >= d for a, b in p):
            return True
    return False


def segment_safe(poly, cells, parts, safe, count):
    xs, ys, hs = zip(*poly)
    # Cheap exclusion by diagonal radius. The map exterior is forbidden.
    far = R + safe
    bounds = (min(xs), min(ys), 32 - max(xs), 32 - max(ys))
    close = [
        (i, j)
        for i, j in cells
        if min(xs) - far < i + 1
        and i < max(xs) + far
        and min(ys) - far < j + 1
        and j < max(ys) + far
    ]
    if not close and min(bounds) >= far:
        count["radius_only"] += 1
        return True
    # Rotation linearized at the interval's angular midrange, without angle wrapping.
    theta = (min(hs) + max(hs)) / 2
    dr = (max(hs) - min(hs)) / 2
    c, s, eps = one["orient"](theta)
    # cos,sin enclosure in operator norm. Taylor remainder bounded by dr^2/2.
    # Floor each scaled coordinate independently, Euclidean rounding <=2 ticks.
    guard = math.ceil(U * (safe + R * (dr * dr / 2 + eps * (1 + dr)))) + 2
    for piece in parts:
        points = []
        for a, b in piece:
            u, v = c * a - s * b, s * a + c * b
            for x, y, h in poly:
                points.append(
                    (
                        math.floor(U * (x + u - (h - theta) * v)),
                        math.floor(U * (y + v + (h - theta) * u)),
                    )
                )
        p = hull(points)
        if any(min(x, y, 32 * U - x, 32 * U - y) < guard for x, y in p):
            return False
        for i, j in close:
            count["separation_tests"] += 1
            if not separates(p, i, j, guard):
                return False
    return True


def prove(poly, cells, parts, safe, count, depth=0):
    count["depth"] = max(count["depth"], depth)
    if segment_safe(poly, cells, parts, safe, count):
        count["covered"] += Q(1, 1 << depth)
        count["leaves"] += 1
        return
    require(depth < 16 and count["leaves"] < 12000, "clearance unresolved")
    for side in halves(poly):
        prove(side, cells, parts, safe, count, depth + 1)


def check(map_file, item):
    one["map_check"](map_file)
    one["check"](item)
    with zipfile.ZipFile(map_file) as z:
        lines = z.read(one["MAP_ID"]).decode("ascii").splitlines()[4:]
    require(
        len(lines) == 32 and all(len(row) == 32 for row in lines), "bitmap dimensions"
    )
    cells = [
        (i, 31 - k)
        for k, row in enumerate(lines)
        for i, s in enumerate(row)
        if s not in ".GS"
    ]
    pieces = list(rectangles())
    payload = list(map(Q, struct.unpack("<285d", bytes.fromhex(item["source_le_hex"]))))
    durations = payload[-15:]
    require(sum(durations) == 6 * Q(3.8) and min(durations) > 0, "time")
    start = (Q(13.5), Q(25.5), Q(0))
    end = (Q(6.5), Q(23.5), Q(float.fromhex("0x1.921fb54442d18p+2")))
    rest = (Q(0),) * 3
    before = [start, rest, rest]
    count = Counter(segments=15, occupied=len(cells))
    max_join = Q(0)
    for i, duration in enumerate(durations):
        c = [payload[j : j + 3] for j in range(i * 18, (i + 1) * 18, 3)]
        for k in (2, 1, 0):
            p = controls(c, duration, k)
            max_join = max(max_join, *(abs(a - b) for a, b in zip(before[k], p[0])))
            before[k] = p[-1]
            if k:
                dynamics(p, k, count)
        prove(p, cells, pieces, Q(9, 100), count)
    for u, v in zip(before, [end, rest, rest]):
        max_join = max(max_join, *(abs(a - b) for a, b in zip(u, v)))
    require(max_join <= Q(1, 10**7), "PVA endpoints or joins")
    require(count["covered"] == 15, "incomplete dyadic cover")
    return dict(
        count,
        covered=int(count["covered"]),
        max_pva_error=float(max_join),
        required_m=0.09,
    )


def selftest():
    # Closed-set containment, edge, corner, sign and tangent tests in integer ticks.
    square = hull([(0, 0), (U, 0), (0, U), (U, U), (0, 0), (1, 1)])
    require(len(square) == 4, "hull")
    require(not separates(square, 0, 0, 1), "containment")
    require(not separates(square, 1, 0, 1), "touch")
    require(
        separates(square, 2, 0, U) and not separates(square, 2, 0, U + 1), "edge bound"
    )
    require(
        separates(square, 4, 5, 5 * U) and not separates(square, 4, 5, 5 * U + 1),
        "corner",
    )
    require(
        separates(square, -4, -5, 5 * U) and not separates(square, -4, -5, 5 * U + 1),
        "corner sign",
    )
    require(not separates([(0, 0), (U, U)], 0, 0, 1), "line contact")
    test = controls([(Q(x), Q(0), Q(0)) for x in (0, 1, 2, 3, 4, 5)], Q(1))
    require(
        halves(test)[0][-1] == halves(test)[1][0] == (Q(57, 32), Q(0), Q(0)),
        "spatial subdivision",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--map", type=Path, required=True)
    args = cli.parse_args()
    selftest()
    print(
        json.dumps(
            check(args.map, json.loads((ROOT / "corner_proof11.json").read_text())),
            sort_keys=True,
        )
    )
