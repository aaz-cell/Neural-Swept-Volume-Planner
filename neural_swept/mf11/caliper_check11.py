"""Independent verification of moving separating walks (no solver or NumPy).

Run with python3 -I; the geometry calculation uses rational numbers. The
official compressed array and the frozen tasks are identity-checked first.
One separating walk suffices. Failure to find one proves nothing.
"""

import argparse
import csv
from fractions import Fraction as Q
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
from zipfile import ZipFile

ARCHIVE = "ce1971c8bb414bad95c194d161927b1f15a05ca6c488e7a0a15ec6925103765c"
TASKS = "31910d15c8f7cfd15516f405c7e5ccd826727b28fa428e9d27cb3da393b93b93"
SHAPE = "2c2d4ddb2c14601bfeeaad438b8297ed929bc974027b80adf13b61fa0cabc89a"
BODY = [
    (-0.375, -0.31),
    (0.15, -0.31),
    (0.45, -0.09),
    (0.30, 0.27),
    (-0.18, 0.33),
    (-0.375, 0.14),
]
DELTA = Q(9, 100)
R = Q(487, 1000)
INSIDE = Q(305, 1000)
WIDTH = Q(639999, 1000000)
PITCH = Q(0.05)


def require(test, *context):
    if not test:
        raise ValueError(context)


def diff(a, b):
    return a[0] - b[0], a[1] - b[1]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def pairs(a):
    return zip(a, a[1:] + a[:1])


def sq(a):
    return dot(a, a)


def distance2(a, b, x):
    v = diff(b, a)
    u = diff(x, a)
    if dot(u, v) <= 0:
        return sq(u)
    if dot(u, v) >= sq(v):
        return sq(diff(b, x))
    return Q(cross(v, u) ** 2, sq(v))


def support(body, rad, inner, width):
    require(len(body) >= 3 and len(body) == len(set(body)), "polygon")
    for a, b in pairs(body):
        v = diff(b, a)
        require(sq(a) < rad**2, "insufficient radius")
        d = cross(v, (-a[0], -a[1]))
        require(d > 0 and d * d > inner**2 * sq(v), "origin support")
        projections = [cross(v, diff(c, a)) for c in body if c != a and c != b]
        require(min(projections) > 0, "not strictly convex counterclockwise")
        # K-K has supporting edge normals taken from the normals of
        # K and -K. Their distances from zero are matching caliper widths.
        require(max(projections) ** 2 > width**2 * sq(v), "overclaimed minimum width")
    return True


def winding(loop, x):
    # Odd crossing test for a ray pointing to positive x. Half open at
    # vertices, with all equality cases at the test point rejected.
    parity = 0
    for a, b in pairs(loop):
        require(distance2(a, b, x) > 0, "endpoint on walk")
        if (a[1] > x[1]) != (b[1] > x[1]):
            parity ^= (cross(diff(b, a), diff(x, a)) > 0) == (b[1] > a[1])
    return int(parity)


def certificate(loop, ends, rad, inner, width, delta):
    require(len(loop) >= 3 and len(ends) == 2, "wrong dimensions")
    extra = 0
    distances = []
    for a, b in pairs(loop):
        gap = sq(diff(a, b))
        require(0 < gap < (width + 2 * delta) ** 2, "open link", a, b)
        distances.append(gap)
        if gap >= (2 * (inner + delta)) ** 2:
            # Straight links can be replaced, for EACH yaw, by two
            # colliding segments through an overlap of configuration
            # obstacles. The replacement triangle lies in this tube.
            for x in ends:
                require(
                    distance2(a, b, x) > (rad + delta) ** 2, "homotopy crosses endpoint"
                )
            extra += 1
    u, v = [winding(loop, p) for p in ends]
    require(u != v, "equal parity")
    return dict(
        links=len(loop),
        bridges=extra,
        start=u,
        goal=v,
        largest_squared=str(max(distances)),
    )


def read_source(folder, archive):
    raw = archive.read_bytes()
    require(sha256(raw).hexdigest() == ARCHIVE, "archive identity")
    with ZipFile(io.BytesIO(raw)) as z:
        a = z.read("fr079/occmap.npy")
    # Exact original NumPy header; C order, float64, first array axis x.
    expected = b"{'descr': '<f8', 'fortran_order': False, 'shape': (1000, 1000), }"
    require(
        len(a) == 8000128
        and a[:10] == b"\x93NUMPY\x01\x00v\x00"
        and a[10:128].strip() == expected,
        "array layout",
    )
    tasks = (folder / "bonn/tasks.csv").read_bytes()
    require(sha256(tasks).hexdigest() == TASKS, "frozen tasks")
    require(
        sha256(b"".join(struct.pack("<dd", *p) for p in BODY)).hexdigest() == SHAPE,
        "footprint",
    )

    def occupied(x, y):
        if not (0 <= x < 1000 and 0 <= y < 1000):
            return True
        prob = struct.unpack_from("<d", a, 128 + 8 * (x * 1000 + y))[0]
        require(0 <= prob <= 1.0, "grid probability")
        return prob >= 0.196

    def vertex(x, y):
        require(
            type(x) == type(y) == int and 0 <= x <= 1000 and 0 <= y <= 1000,
            "malformed corner",
        )
        require(
            any(occupied(x - i, y - j) for i in (0, 1) for j in (0, 1)),
            "unoccupied corner",
        )
        return PITCH * x, PITCH * y

    def center(txt):
        j, i = map(int, txt.strip("[]").split())
        # In grid coordinates, recover the actual rounded input position.
        return tuple(Q((u + 0.5) * 0.05 - 25.0) + 25 for u in (i, j))

    return vertex, {
        r["uid"]: (center(r["src"]), center(r["dst"]))
        for r in csv.DictReader(io.StringIO(tasks.decode()))
        if r["map"] == "fr079" and r["name"] == "chisel11" and r["front"] != "endpoint"
    }


def tests():
    body = [(Q(x), Q(y)) for x, y in BODY]
    support(body, R, INSIDE, WIDTH)
    # Negative controls are independent of the discovered walk.
    square = [(Q(x, 10), Q(y, 10)) for x, y in ((0, 0), (7, 0), (7, 7), (0, 7))]
    ends = [(Q(3, 10), Q(3, 10)), (Q(2), Q(2))]

    def trial(pts, ab):
        return certificate(pts, ab, R, INSIDE, WIDTH, DELTA)

    trial(square, ends)
    controls = [
        lambda: support(body, R, INSIDE, Q(641, 1000)),
        lambda: support(body, R, Q(306, 1000), WIDTH),
        lambda: support(body[::-1], R, INSIDE, WIDTH),
        lambda: trial(square, [ends[0]] * 2),
        lambda: trial(square[:2] + square[3:], ends),
        lambda: trial(square, [(0, 0), ends[1]]),
        lambda: trial([(Q(8, 7) * x, Q(8, 7) * y) for x, y in square], ends),
    ]
    for f in controls:
        try:
            f()
        except ValueError:
            continue
        raise RuntimeError("invalid certificate accepted")
    print("Negative controls rejected", len(controls))


def run(folder, archive):
    tests()
    vertex, records = read_source(folder, archive)
    report = []
    for mode in ["disc", "difference"]:
        where = folder / "caliper" / mode
        require(
            {p.stem for p in where.glob("*.json")} == records.keys(), "unpaired paths"
        )
        for u, ends in records.items():
            z = json.loads((where / (u + ".json")).read_text())
            require(z["uid"] == u and z["mode"] == mode, "bad provenance")
            if not z["cycle"]:
                continue
            q = [vertex(*v) for v in z["cycle"]]
            proof = certificate(q, ends, R, INSIDE, WIDTH, DELTA)
            require(
                mode == "difference" or not proof["bridges"], "not a disc-only result"
            )
            report.append(dict(uid=u, method=mode, **proof))
    require(len(report) > 0, "empty archive")
    buf = io.StringIO()
    lines = csv.DictWriter(buf, sorted(report[0]))
    lines.writeheader()
    lines.writerows(report)
    out = folder / "caliper" / "proofs.csv"
    if out.exists():
        require(
            out.read_bytes() == buf.getvalue().encode(), "existing certificate differs"
        )
    else:
        out.write_bytes(buf.getvalue().encode())
    print(
        "paired tasks",
        len(records),
        "separators",
        len(report),
        "links",
        sum(r["links"] for r in report),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    run(args.folder, args.archive)
