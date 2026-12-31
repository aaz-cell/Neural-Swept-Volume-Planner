"""Python 3 standard library only. Exclusion by *containment* of closed box cells.

A contour that enters the 90 mm exclusion offset for the entire pose
box makes that pose box impossible. This checker uses an inscribed rounded
Minkowski sum at each orientation and interval scan lines. A connection
is never evidence of a safe motion.
"""

from __future__ import annotations
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path
import argparse, hashlib, json, math, runpy, time

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "cutset11.json").read_text())
scope = runpy.run_path(str(HERE / "scope11.py"))
POS = scope["POS"]
require, hull, digest, orient = map(
    scope.__getitem__, ["require", "hull", "digest", "orient"]
)
U = 10**10
OFFSETS = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]


def pi_bounds():
    # Machin's identity with exact alternating-series bounds.
    def bounds(n):
        s = sum(Q((-1) ** i, (2 * i + 1) * n ** (2 * i + 1)) for i in range(16))
        return s, s + Q(1, 33 * n**33)

    a, b = bounds(5)
    c, d = bounds(239)
    return 16 * a - 4 * d, 16 * b - 4 * c


LOW, HIGH = pi_bounds()
PI = Q(3141592653589793, 10**15)
require(PI <= LOW < HIGH < PI + Q(1, 10**15), "angular bound")


def disk_polygon(r):
    # All vertices at or inside r, so the polygon never rounds outward.
    out = set()
    for j in range(17):
        a, b = 256 - j * j, 32 * j
        x, y = r * a // (256 + j * j), r * b // (256 + j * j)
        require(x * x + y * y <= r * r, "disk rounding")
        out.update(((x, y), (-y, x), (-x, -y), (y, -x)))
    return sorted(out)


def sum_body(left, right):
    return hull([(a + x, b + y) for x, y in left for a, b in right])


def levels(p, f):
    """For y=j/f compute integer-grid x intervals fully inside p."""
    # Intersections with every edge including both ends. Round *inwards*.
    lo = {}
    hi = {}
    for (x, y), (a, b) in zip(p, p[1:] + p[:1]):
        if b == y:
            continue
        if b < y:
            x, y, a, b = a, b, x, y
        z = U * (b - y)
        for j in range(max(-f, -((-y * f) // U)), 1 + min(2 * f, b * f // U)):
            v = x * f * (b - y) + (j * U - y * f) * (a - x)
            lo[j] = min(lo.get(j, 4 * f), -(-v // z))
            hi[j] = max(hi.get(j, -3 * f), v // z)
    # Four corners in one convex polygon suffice. Never combine top from
    # one material part with bottom from another.
    return {
        j: (max(lo[j], lo[j + 1]), min(hi[j], hi[j + 1])) for j in lo if j + 1 in lo
    }


def angle_mask(parts, anchor, R, f, k, i):
    c, s, e = orient(2 * PI * i / k)
    require(e < Q(1, 10**14) and R < 1, "rotation precision")
    r = math.floor(U * (Q(9, 100) - R * HIGH / k - Q(2, 10**6)))
    require(0 < r < U // 10, "angle too coarse")
    rounded = sum_body([(0, 0), (0, U), (U, 0), (U, U)], disk_polygon(r))
    out = [0] * 8
    for part in parts:
        neg = []
        for x, y in part:
            x -= anchor[0]
            y -= anchor[1]
            require(x * x + y * y <= R * R, "bounding radius")
            neg.append((-round(U * (x * c - y * s)), -round(U * (y * c + x * s))))
        intervals = levels(sum_body(rounded, neg), f)
        for idx, (dy, dx) in enumerate(OFFSETS):
            for row in range(f):
                z = intervals.get(row - dy * f)
                if z is None:
                    continue
                left = max(0, z[0] + dx * f)
                right = min(f, z[1] + dx * f)
                if right > left:
                    out[idx] |= ((1 << (right - left)) - 1) << (row * f + left)
    return out


def flood(seed, domain, f, k):
    """Six faces with periodic yaw, no wraparound between position rows."""
    plane = f * f
    last = plane * (k - 1)
    require(seed and seed & domain == seed, "bad flood origin")
    one = (1 << plane) - 1
    all_yaw = ((1 << (k * plane)) - 1) // one
    full = one * all_yaw
    west = full // ((1 << f) - 1)
    south = all_yaw * ((1 << f) - 1)
    east = west << (f - 1)
    north = south << (plane - f)
    w, e = full ^ west, full ^ east
    s, n = full ^ south, full ^ north
    old = 0
    while seed != old:
        old = seed
        # One sweep can move through more than one face. Each substep is
        # individually intersected with the allowed mask.
        seed |= ((seed & e) << 1 | (seed & w) >> 1) & domain
        seed |= ((seed & n) << f | (seed & s) >> f) & domain
        seed |= (
            (seed << plane) | (seed >> plane) | ((seed & one) << last) | (seed >> last)
        ) & domain
    return seed


class Cover:
    def __init__(self, name, f, k, marker=None, R=None):
        self.name = name
        self.f = f
        self.k = k
        self.d = f * f
        self.anchor = tuple(
            map(Q, marker if marker is not None else S["body_anchor"][name])
        )
        self.R = R if R is not None else Q(S["radius_mm"][name], 1000)
        parts = POS["split"](name)
        require(name in ("L", "U") and f >= 2 and k >= 16, "invalid cover parameters")

        # A pose with this marker inside any obstacle would violate the
        # distance to a material point strictly less than 90 mm away.
        def close(p):
            x, y = zip(*p)
            a, b = self.anchor
            return (
                max(0, min(x) - a, a - max(x)) ** 2
                + max(0, min(y) - b, b - max(y)) ** 2
                < Q(8999, 10**5) ** 2
            )

        require(any(close(part) for part in parts), "marker outside the safety offset")
        self.mask = [0] * 8
        for i in range(k):
            for j, bits in enumerate(angle_mask(parts, self.anchor, self.R, f, k, i)):
                self.mask[j] |= bits << (self.d * i)
        self.all = (1 << (k * self.d)) - 1
        self.face = [
            self.all // ((1 << f) - 1),
            self.all // ((1 << self.d) - 1) * ((1 << f) - 1),
        ]
        self.shift = [f - 1, self.d - f]
        self.cache = {}
        self.edges = {}
        self.counters = Counter()

    def labels(self, word):
        if word not in self.cache:
            domain = self.all
            for i, t in enumerate(self.mask):
                if word >> i & 1:
                    domain &= ~t
            parts = []
            while domain:
                seed = domain & -domain
                v = flood(seed, domain, self.f, self.k)
                require(v & domain == v and v, "component")
                parts.append(v)
                domain ^= v
            self.cache[word] = parts
            self.counters["patterns"] += 1
            self.counters["parts"] += len(parts)
        return self.cache[word]

    def glue(self, u, v, axis):
        key = (u, v, axis)
        if key not in self.edges:
            pairs = []
            for j, x in enumerate(self.labels(u)):
                face = x >> self.shift[axis] & self.face[axis]
                if face:
                    for i, y in enumerate(self.labels(v)):
                        if face & y:
                            pairs.append((j, i))
            self.edges[key] = pairs
        return self.edges[key]

    def index(self, pose):
        a, b = self.anchor
        x, y, h = map(Q, pose)
        c, s, e = orient(h)
        require(e < Q(1, 10**14), "endpoint angle")
        u, v = math.floor(self.f * (x + a * c - b * s)), math.floor(
            self.f * (y + a * s + b * c)
        )
        i = round(h * self.k / (2 * PI))
        require(
            abs(h - 2 * PI * i / self.k) <= HIGH / self.k + Q(1, 10**11), "angle index"
        )
        return (u // self.f, v // self.f), (
            i % self.k * self.d + v % self.f * self.f + u % self.f
        )

    def locate(self, words, pose):
        (x, y), idx = self.index(pose)
        require(0 <= y < len(words) and 0 <= x < len(words[0]), "out of map")
        item = words[y][x]
        require(item is not None, "occupied terminal")
        seen = [j for j, v in enumerate(self.labels(item)) if (v >> idx) & 1]
        require(len(seen) == 1, "inconsistent endpoint occupancy")
        return x, y, seen[0]


def region(rows):
    w = len(rows[0])
    h = len(rows)
    d = [[None] * w for _ in range(h)]
    for y, line in enumerate(rows):
        for x, a in enumerate(line):
            if a:
                continue
            bits = 0
            for j, (dy, dx) in enumerate(OFFSETS):
                i = y + dy
                k = x + dx
                if i < 0 or k < 0 or i >= h or k >= w or rows[i][k]:
                    bits |= 1 << j
            d[y][x] = bits
    return d


class Components:
    """Different orientation components in one tile stay distinct."""

    def __init__(self, atlas, words):
        self.a, self.w = atlas, words
        self.parent = []
        self.links = 0
        self.offset = [[0] * len(t) for t in words]
        for y, line in enumerate(words):
            for x, u in enumerate(line):
                if u is None:
                    continue
                pos = self.offset[y][x] = len(self.parent)
                self.parent.extend(range(pos, pos + len(atlas.labels(u))))
                for axis, (i, j) in enumerate(((x - 1, y), (x, y - 1))):
                    if i < 0 or j < 0 or words[j][i] is None:
                        continue
                    for r, t in atlas.glue(words[j][i], u, axis):
                        z, v = self.find(self.offset[j][i] + r), self.find(pos + t)
                        self.links += 1
                        if z != v:
                            self.parent[max(z, v)] = min(z, v)

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def label(self, pose):
        x, y, i = self.a.locate(self.w, pose)
        return self.find(self.offset[y][x] + i)


def selftest():
    # Compare all bit-set components with an explicit 3-D search on small
    # random masks. Angle 0 touches angle k-1 even at k=2.
    from random import Random

    rng = Random(S["seed"])
    for f, k in ((2, 2), (3, 4), (5, 8)):
        for _ in range(42):
            domain = rng.getrandbits(f * f * k)
            free = {i for i in range(f * f * k) if domain >> i & 1}
            while free:
                start = min(free)
                live = [start]
                seen = {start}
                while live:
                    n = live.pop()
                    a, v = divmod(n, f * f)
                    y, x = divmod(v, f)
                    points = [
                        n + d
                        for d, good in [
                            (-f, y > 0),
                            (f, y + 1 < f),
                            (-1, x > 0),
                            (1, x + 1 < f),
                        ]
                        if good
                    ]
                    points += [(a + j) % k * f * f + v for j in (-1, 1)]
                    for u in points:
                        if u in free and u not in seen:
                            seen.add(u)
                            live.append(u)
                require(
                    flood(1 << start, domain, f, k) == sum(1 << i for i in seen),
                    "run components",
                )
                free -= seen
    for f in (4, 9, 16):
        box = hull([(a * U, b * U) for a in (-1, 1) for b in (0, 1)])
        require(levels(box, f) == {i: (-f, f) for i in range(f)}, "grid edges")
    for name in ("L", "U"):
        test = Cover(name, 6, 64)
        for sealed in [0, 1]:
            a = [bytes(12) if j != 6 else bytes([sealed]) * 12 for j in range(12)]
            c = Components(test, region(a))
            require(
                (c.label([2.5, 2.5, 0.0]) != c.label([3.5, 9.5, 0.0])) == bool(sealed),
                "disconnection control",
            )


def check(o, raw, points, filter_body):
    doc, groups, nav, full = scope["census"](o, raw, points)
    rows = []
    info = []
    for name in filter_body:
        f, k = S["resolution"][name]
        tic = time.perf_counter()
        atlas = Cover(name, f, k)
        built = time.perf_counter() - tic
        for key, items in groups.items():
            if items[0]["name"] != name:
                continue
            grid = scope["grid_data"](raw, doc, key, nav)
            require(
                not grid[4] and grid[1] == scope["U"] and not any(grid[-1]),
                "expected unit squares",
            )
            t = time.perf_counter()
            graph = Components(atlas, region(grid[0]))
            detail = []
            for it in items:
                uid = it["uid"]
                if uid not in full:
                    continue

                def compare(part, poses, label):
                    a, b = map(graph.label, poses)
                    need = label in ("cspace", "geometry_path")
                    state = "cut" if a != b else "open"
                    r = dict(
                        uid=uid,
                        part=part,
                        grid=key,
                        body=name,
                        f=f,
                        k=k,
                        start=a,
                        goal=b,
                        observed=state,
                        claim=label,
                        miss=int(need and state == "open"),
                    )
                    require(
                        state == "open" or label not in ("feasible", "verified"),
                        "contradiction " + uid,
                    )
                    detail.append(r)

                compare("route", scope["endpoints"](it, grid), full[uid]["certificate"])
                if uid in doc["tasks"]:
                    case = doc["tasks"][uid]
                    if case["closure"][0] != "fixed_endpoint":
                        compare(
                            "window",
                            [case[k] for k in ("start", "goal")],
                            case["closure"][0],
                        )
            results = Counter(r["observed"] for r in detail)
            spec = dict(
                grid=key,
                body=name,
                f=f,
                k=k,
                build=built,
                seconds=time.perf_counter() - t,
                patterns=len(atlas.cache),
                links=graph.links,
                nodes=len(graph.parent),
                cases=len(detail),
                cuts=results["cut"],
                open=results["open"],
                miss=sum(r["miss"] for r in detail),
            )
            info.append(spec)
            rows += detail
            print(spec, flush=True)
            del graph
        del atlas
    folder = o / "portable" / "cutset"
    if len(filter_body) < 2:
        folder = folder / filter_body[0]
    scope["writefile"](folder / "checks.csv", rows)
    scope["writefile"](folder / "maps.csv", info)
    specs = dict(
        checker=digest(Path(__file__).read_bytes()),
        methods=S,
        source=doc["source"],
        rows=len(rows),
        missing=sum(r["miss"] for r in rows),
        window=sum(r["observed"] == "cut" and r["part"] == "window" for r in rows),
        route=sum(r["observed"] == "cut" and r["part"] == "route" for r in rows),
    )
    (folder / "summary.json").write_text(json.dumps(specs, indent=2) + "\n")
    print(
        "maps, rows, window cuts, route cuts, unresolved",
        len(info),
        len(rows),
        specs["window"],
        specs["route"],
        specs["missing"],
    )
    require(not specs["missing"], "some exclusions remain unresolved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", choices=["L", "U"])
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--root", type=Path, default=Path("results/mf11"))
    parser.add_argument("--table", type=Path, default=Path("results/mf10/points.csv"))
    parser.add_argument("--raw", type=Path, default=Path("results/mf10/raw"))
    arg = parser.parse_args()
    selftest()
    if arg.test:
        print("flood and wall controls passed")
    else:
        check(arg.root, arg.raw, arg.table, [arg.body] if arg.body else ["L", "U"])
