"""Stdlib-only certificate checker for the frozen MF10 Nav2 obstruction.

Inputs are the upstream PGM/YAML and the repository's historical points.csv.
No generated occupancy file, component map or collision code is consumed.
Reject malformed certificates even with python -O.
"""

import argparse
import csv
from fractions import Fraction as F
import hashlib
import io
import json
from pathlib import Path

SPEC = json.loads(Path(__file__).with_suffix(".json").read_text())
HEADER = b"P5\n# CREATOR: Map_generator.cpp 0.050 m/pix\n384 384\n255\n"
W = 384
PITCH = F(0.05)
RADIUS = F(SPEC["radius_lower_nanometres"], 10**9)
E = SPEC["edge_cells"]


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def verified(path):
    content = path.read_bytes()
    require(
        hashlib.sha256(content).hexdigest() == SPEC["archive"][path.name],
        path.name + " SHA256",
    )
    return content


def tasks(raw, index):
    # Fixed bytes for YAML with negate 0, free threshold 0.196 and 5cm pitch.
    yml = verified(raw / "turtlebot3_world.yaml").decode()
    for spec in [
        "free_thresh: 0.196",
        "negate: 0",
        "resolution: 0.050000",
        "origin: [-10.000000, -10.000000, 0.000000]",
    ]:
        require(spec in yml.splitlines(), spec)
    data = verified(raw / "turtlebot3_world.pgm")
    require(data.startswith(HEADER) and len(data) == len(HEADER) + W * W, "Nav2 PGM")
    a = data[len(HEADER) :]
    # p>=0.196 includes all unknown cells, occupancy, and the entire closed cell.
    filled = {
        (i % W, W - 1 - i // W)
        for i, v in enumerate(a)
        if (255 - v) * 1000 >= 196 * 255
    }

    def read_cell(field):
        y, x = map(int, field.strip("[]").split())
        require(0 <= y < W and 0 <= x < W, "end outside grid")
        return x, W - 1 - y

    records = list(csv.DictReader(io.StringIO(verified(index).decode())))
    pairs = [
        (int(t["id"]), read_cell(t["src"]), read_cell(t["dst"])) for t in records[::6]
    ]
    require(
        len(records) == 300 and [i for i, x, y in pairs] == list(range(50)), "task IDs"
    )
    require(len(filled) == 139553, "occupancy mismatch")
    return filled, pairs


def radius():
    """The exact binary64 polygon contains the closed disc at its origin."""
    p = [tuple(map(F, x)) for x in SPEC["footprint"]]
    for a, b in zip(p, p[1:] + p[:1]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        distance_num = a[0] * b[1] - a[1] * b[0]
        require(
            distance_num > 0 and distance_num**2 >= RADIUS**2 * (dx**2 + dy**2),
            "radius",
        )
        require(
            all(dx * (t - a[1]) - dy * (s - a[0]) >= 0 for s, t in p), "convex polygon"
        )
    require(
        0 < RADIUS and E * PITCH / 2 - RADIUS < F(80765, 10**6) < F(9, 100),
        "insufficient gap",
    )


def winding(ring, cell):
    # Twice the cell-centre coordinates are odd. Vertices have even coordinates.
    # An endpoint on an edge would need a separate proof. Reject that case.
    x, y = 2 * cell[0] + 1, 2 * cell[1] + 1
    total = 0
    for (a, b), (c, d) in zip(ring, ring[1:] + ring[:1]):
        det = (c - a) * (y - 2 * b) - (d - b) * (x - 2 * a)
        if min(2 * b, 2 * d) < y < max(2 * b, 2 * d):
            require(det != 0, "endpoint on barrier")
            if b < d and det > 0:
                total += 1
            if b > d and det < 0:
                total -= 1
    return total


def verify(filled, pairs, rings, *, emit=True):
    radius()
    require(type(rings) is list and 1 <= len(rings) <= 100, "missing barrier")
    covered = {}
    info = []
    for i, v in enumerate(rings):
        require(type(v) is list and 3 <= len(v) < 2000, "bad vertex count")
        require(
            all(
                type(p) is list
                and len(p) == 2
                and all(type(x) is int and 0 <= x <= W for x in p)
                for p in v
            ),
            "invalid corner",
        )
        for (a, b), (c, d) in zip(v, v[1:] + v[:1]):
            require(
                any((a + u, b + w) in filled for u in (-1, 0) for w in (-1, 0)),
                "not occupied",
            )
            require(0 < (c - a) ** 2 + (d - b) ** 2 <= E**2, "chord too long or zero")
        sep = 0
        for j, p, q in pairs:
            first, second = winding(v, p), winding(v, q)
            if first != second:
                sep += 1
                covered.setdefault(j, []).append((i, first, second))
        require(sep > 0, "unused chain")
        info.append(dict(id=i, vertices=len(v), separated=sep))
    require(set(covered) == {j for j, _, _ in pairs}, "missing separation")
    # Endpoints may be displaced by 1e-7 m in each coordinate. The rational
    # gap of an odd-half-grid centre to a nonincident segment is at least
    # PITCH/(2E), either by integer determinant or via the nearest endpoint.
    require(2 * F(1, 10**7) < PITCH / (2 * E), "roundoff at endpoints")
    if emit:
        print(
            json.dumps(
                dict(
                    chains=info,
                    tasks=len(covered),
                    clearance_upper_mm=80.765,
                    required_mm=90,
                ),
                sort_keys=True,
            )
        )
    return covered


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--raw", type=Path, default=Path("results/mf10/raw"))
    arg.add_argument("--table", type=Path, default=Path("results/mf10/points.csv"))
    arg.add_argument(
        "--proof", type=Path, default=Path(__file__).with_name("rings11.json")
    )
    args = arg.parse_args()
    verify(*tasks(args.raw, args.table), json.loads(args.proof.read_text()))
