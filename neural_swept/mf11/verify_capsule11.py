"""Stand-alone verification of frozen MF11 primary windows, CPython stdlib only.

No optimizer, GEOS, NumPy, MF10 map reader, native (interval) checker, or
occupancy cache. The capsule is the claim to test. Use --digest to bind it
to the exact release. Never infer impossibility from a negative result here.
All lengths in metres. A zero-width map cell or a touching edge is closed.
"""

from pathlib import Path
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from xml.etree import ElementTree as ET
import argparse, base64, csv, gzip, hashlib, json, math, multiprocessing, os, runpy, struct, sys, zipfile

ROOT = Path(__file__).resolve().parent
maths = runpy.run_path(str(ROOT / "notch_cert11.py"))
require = maths["require"]
controls, halves, dynamics, hull = (
    maths[k] for k in ("controls", "halves", "dynamics", "hull")
)
U = 10**14
SAFETY = 9 * U // 100
# The BARN world coordinates and pitch have finite decimal expansions.
# Binary64 pitch differs by < 6e-18, for < 100 cells. Add 32 integer
# units even for integral cells. More than 0.3 pm beyond roundoff.
PAD = 32
ZERO = (Q(0),) * 3
LOCK = json.loads((ROOT / "proof_inputs11.json").read_text())
SETTINGS = json.loads((ROOT / "capsule11.json").read_text())
EPS = Q(1, 10**7)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def raster(raw, key, spec):
    """Derive the entire grid again, including BARN's exact model centres."""
    typ, name = key.split("/")
    if typ == "barn":
        h, w = 70, 30
        pitch = 15 * U // 100
        origin = (-4.5, 0.0, 0.0)
        with zipfile.ZipFile(raw / "BARN_dataset.zip") as z:
            world = ET.fromstring(
                z.read(f"BARN_dataset/world_files/world_{int(name)}.world")
            )
        rows = [bytearray(w) for _ in range(h)]
        for m in world.findall("./world/model"):
            if m.attrib["name"] == "ground_plane":
                continue
            require(
                m.attrib["name"].startswith("unit_cylinder_")
                and m.findtext("static") == "1",
                "BARN entity",
            )
            [c] = m.findall("link/collision")
            require(
                Q(c.findtext("geometry/cylinder/radius")) == Q("0.075")
                and not c.findall("pose")
                and not m.findall("link/pose"),
                "cylinder shape",
            )
            x, y, z, r, p, t = map(Q, m.findtext("pose").split())
            require(
                r == p == 0 and not m.find("pose").attrib.get("frame"),
                "tilted cylinder",
            )
            u = (x + Q("4.5")) * U / pitch - Q(1, 2)
            v = y * U / pitch - Q(1, 2)
            require(
                u.denominator == v.denominator == 1 and 0 <= u < w and 0 <= v < h,
                "BARN centre",
            )
            rows[int(v)][int(u)] = 1
    else:
        require(
            typ in ("room", "maze", "random", "street"), "expected a movingAI bitmap"
        )
        with zipfile.ZipFile(raw / (typ + "-map.zip")) as z:
            header, height, width, kind, *data = z.read(name).splitlines()
        h, w = int(height.split()[1]), int(width.split()[1])
        require(header == b"type octile" and kind == b"map", "format")
        lut = bytes(int(k not in b".GS") for k in range(256))
        rows = [row.translate(lut) for row in reversed(data) if row]
        pitch = U
        origin = (0.0, 0.0, 0.0)
    require(
        len(rows) == h and all(len(line) == w for line in rows), "raster dimensions"
    )
    require(
        spec
        == dict(
            pitch=pitch / U,
            origin=list(origin),
            cylinders=typ == "barn",
            shape=[h, w],
            occ=digest(b"".join(rows)),
        ),
        "independent map differs",
    )
    return rows, pitch, w * pitch, h * pitch, typ == "barn", tuple(map(Q, origin))


def pieces(vertices):
    """Convex footprints or the exact rectangular decomposition of L,U,hook."""
    p = [tuple(map(Q, v)) for v in vertices]
    # The trigonometry and broad phase below assume the polygon lies within 1 m.
    require(all(x * x + y * y < 1 for x, y in p), "body radius bound")
    edges = list(zip(p, p[1:] + p[:1]))
    if all(
        (c - a) * (y - b) >= (d - b) * (x - a) for (a, b), (c, d) in edges for x, y in p
    ):
        return [p]
    require(
        all((a == c) ^ (b == d) for (a, b), (c, d) in edges),
        "expected an orthogonal body",
    )
    xx = sorted({x for x, y in p})
    parts = []
    for s, t in zip(xx, xx[1:]):
        # Vertices are on the boundaries between strips. Horizontal edges
        # span open strips. Closing each retained rectangle also covers the
        # original vertical edges.
        cuts = sorted(
            b for (a, b), (c, d) in edges if b == d and min(a, c) <= s < t <= max(a, c)
        )
        require(len(cuts) % 2 == 0, "open strip")
        for v, u in zip(cuts[::2], cuts[1::2]):
            require(v < u, "repeated boundary")
            parts.append([(s, u), (t, u), (t, v), (s, v)])
    area = sum(
        abs((part[1][0] - part[0][0]) * (part[3][1] - part[0][1])) for part in parts
    )
    require(
        2 * area == sum(a * d - b * c for (a, b), (c, d) in edges), "area difference"
    )
    return parts


@lru_cache(maxsize=65536)
def rotated(name, tick):
    # Anchor theta0 is an integer multiple of 1/65536 rad. The size of
    # this grid affects tightness only. It never changes the pose.
    theta0 = Q(tick, 65536)
    a = theta0
    n = 0
    while abs(a) >= 16:
        a /= 2
        n += 1
    c, s, e = maths["one"]["orient"](a)
    for _ in range(n):
        c, s = c * c - s * s, 2 * c * s
        e = 2 * e + e * e
    require(e * U < 1, "inadequate sine and cosine enclosure")
    return [
        [
            ((U * (c * x - s * y)).__floor__(), (U * (s * x + c * y)).__floor__())
            for x, y in piece
        ]
        for piece in split(name)
    ]


@lru_cache(maxsize=8)
def split(name):
    return pieces(LOCK["bodies"][name])


def separated(p, r):
    """Positive separating line with integer coefficients at distance >= r.

    Tests the supporting planes of a convex hull and vertex normals.
    For a degenerate hull a plane is accepted only when it separates all
    vertices. This is also exactly the test needed for a cylindrical cell.
    """
    if len(p) >= 3:
        for (x, y), (a, b) in zip(p, p[1:] + p[:1]):
            det = x * b - y * a
            if det < 0 and det * det >= r * r * ((x - a) ** 2 + (y - b) ** 2):
                return True
    return any(
        d >= r * r and all(x * a + y * b >= d for a, b in p)
        for x, y in p
        for d in [x * x + y * y]
    )


def interval(poly, name, g, count):
    rows, pitch, w, h, discs, _ = g
    # R=1 m is conservative for every registered shape. Include both
    # touching cells where the enclosure hits a grid line.
    xs, ys, hs = zip(*poly)
    extent = U + SAFETY + PAD
    x0 = math.floor(min(xs) * U) - extent
    x1 = math.ceil(max(xs) * U) + extent
    y0 = math.floor(min(ys) * U) - extent
    y1 = math.ceil(max(ys) * U) + extent
    gap = pitch // 2 if discs else 0
    occupied = [
        (i * pitch + gap, j * pitch + gap)
        for j in range(max(0, (y0 - 1) // pitch), min(len(rows), 1 + y1 // pitch))
        for i in range(max(0, (x0 - 1) // pitch), min(len(rows[j]), 1 + x1 // pitch))
        if rows[j][i]
    ]
    if not occupied and x0 >= 0 and y0 >= 0 and x1 <= w and y1 <= h:
        count["spatially_clear"] += 1
        return True
    anchor = round((min(hs) + max(hs)) * 32768)
    theta0 = Q(anchor, 65536)
    span = max(abs(v - theta0) for v in (min(hs), max(hs)))
    # Radius 1 times Taylor bound. The rotated vector error is <3 ticks
    # including flooring, the angle contributes <1 tick times <2 m, and
    # translation and product floor together cost <4 ticks in Euclidean norm.
    margin = SAFETY + PAD + math.ceil(U * span * span / 2 + 12 + 3 * span)
    scaled = [
        (math.floor(x * U), math.floor(y * U), math.floor((theta - theta0) * U))
        for x, y, theta in poly
    ]
    for piece in rotated(name, anchor):
        p = hull(
            (x + a - (v * b // U), y + b + (v * a // U))
            for x, y, v in scaled
            for a, b in piece
        )
        xx, yy = zip(*p)
        left, right = min(xx) - margin, max(xx) + margin
        lower, upper = min(yy) - margin, max(yy) + margin
        if left < 0 or lower < 0 or right > w or upper > h:
            return False
        for i, j in occupied:
            if (
                i - gap > right
                or j - gap > upper
                or i - gap + pitch < left
                or j - gap + pitch < lower
            ):
                continue
            count["axes_tested"] += 1
            if discs:
                if not separated([(x - i, y - j) for x, y in p], margin + gap):
                    return False
            else:
                d = hull(
                    (x - i - u, y - j - v)
                    for x, y in p
                    for u in (0, pitch)
                    for v in (0, pitch)
                )
                if not separated(d, margin):
                    return False
    return True


def cover(poly, name, g, count, depth=0):
    count["depth"] = max(count["depth"], depth)
    if interval(poly, name, g, count):
        count["leaves"] += 1
        return Q(1, 1 << depth)
    if depth >= 20:
        raise ArithmeticError("unresolved geometry")
    left, right = halves(poly)
    return cover(left, name, g, count, depth + 1) + cover(
        right, name, g, count, depth + 1
    )


def prove(buf, task, g):
    size = 19 * 8
    require(len(buf) > 0 and len(buf) % size == 0, "bad coefficients")
    n = len(buf) // size
    values = struct.unpack("<" + str(19 * n) + "d", buf)
    require(all(math.isfinite(x) for x in values), "non-finite")
    p = [Q(v) for v in values]
    times = p[-n:]
    require(
        min(times) > 0 and abs(sum(times) - sum(map(Q, task["times"]))) <= EPS,
        "duration",
    )
    prev = [tuple(map(Q, task["start"])), ZERO, ZERO]
    count = Counter(segments=n)
    error = Q(0)
    for i, duration in enumerate(times):
        coeff = [p[k : k + 3] for k in range(18 * i, 18 * (i + 1), 3)]
        for k in (2, 1, 0):
            z = controls(coeff, duration, k)
            error = max(error, *(abs(a - b) for a, b in zip(prev[k], z[0])))
            prev[k] = z[-1]
            if k:
                dynamics(z, k, count)
        local = [tuple(x - y for x, y in zip(v, g[-1])) for v in z]
        require(
            cover(local, task["name"], g, count) == 1, "incomplete interval coverage"
        )
    for z, expect in zip(prev, [tuple(map(Q, task["goal"])), ZERO, ZERO]):
        error = max(error, *(abs(a - b) for a, b in zip(z, expect)))
    require(error <= EPS, "PVA endpoints or internal join")
    return dict(count, max_error=float(error), status="verified")


def selftest():
    maths["selftest"]()
    require(separated([(5, 0)], 5) and not separated([(4, 0)], 5), "point")
    require(not separated([(-9, 0), (9, 0)], 5), "segment interior")
    square = hull([(-2, -2), (2, -2), (2, 2), (-2, 2)])
    require(not separated(square, 1), "containment")
    require(
        separated([(x + 7, y) for x, y in square], 5)
        and not separated([(x + 7, y) for x, y in square], 6),
        "edge",
    )
    require(
        len(split("U")) == 3 and len(split("L")) == 2 and len(split("hook")) == 3,
        "split",
    )
    # A straight sweep passes through a solid even though both ends are safe.
    for disc in (True, False):
        a = [bytearray(10) for _ in range(10)]
        a[4][4] = 1
        g = (a, U, 10 * U, 10 * U, disc, ZERO)
        line = [(Q(i + 2), Q("4.5"), Q(0)) for i in range(6)]
        for x in (line[0], line[-1]):
            require(interval([x] * 6, "rect", g, Counter()), "test endpoint")
        require(not interval(line, "rect", g, Counter()), "missed through-motion")
        require(
            not interval([(Q(0), Q(3), Q(0))] * 6, "rect", g, Counter()), "map boundary"
        )
    # Isolate the independent sub-model of each shape.
    for name in LOCK["bodies"]:
        rotated(name, 0)


def check_one(job):
    key, tasks, raw, spec, cache, source = job
    mark = None
    if cache:
        mark = cache / (digest(key.encode()) + ".json")
        if mark.exists():
            saved = json.loads(mark.read_text())
            require(
                saved["source"] == source and saved["grid"] == key, "checkpoint drift"
            )
            return saved["rows"]
    g = raster(raw, key, spec)
    reports = []
    for uid, task in tasks:
        for k, content in task["plans"].items():
            b = base64.b64decode(content, validate=True)
            require(digest(b) == k, "plan hash")
            try:
                res = prove(b, task, g)
            except (ArithmeticError, ValueError) as e:
                res = {"status": "unresolved", "why": str(e)}
            labels = [
                arm + "/" + method
                for arm, x in task["status"].items()
                for method, (_, v) in x.items()
                if v == k
            ]
            if task["closure"][1] == k:
                labels.append("closure")
            reports.append(
                dict(
                    uid=uid,
                    body=task["name"],
                    sha=k,
                    grid=key,
                    references=",".join(sorted(labels)),
                    **res,
                )
            )
    if mark:
        partial = mark.with_suffix(".tmp")
        partial.write_text(
            json.dumps(dict(grid=key, source=source, rows=reports), sort_keys=True)
        )
        partial.replace(mark)
    return reports


def validate(d, raw, query):
    require(
        d["version"] == SETTINGS["version"]
        and d["protocol"] == SETTINGS
        and d["raw"] == LOCK["raw"]
        and d["bodies"] == LOCK["bodies"],
        "input definitions changed",
    )
    for f, h in LOCK["raw"].items():
        require(digest((raw / f).read_bytes()) == h, "source differs " + f)
    expect = d["scope"]
    require(
        expect in ("pilot", "primary", "full")
        and (expect == "pilot" or len(d["tasks"]) == 3050),
        "tasks",
    )
    require(
        len(d["tasks"]) == d["raw_rows"] == (327 if expect == "pilot" else 3050), "size"
    )
    require(
        d["arms"]
        == (
            SETTINGS["methods"]
            if expect == "full"
            else {"oneclock_original": SETTINGS["methods"]["oneclock_original"]}
        ),
        "labels",
    )
    counts = Counter()
    groups = defaultdict(list)
    n = 0
    for uid, task in d["tasks"].items():
        require(
            set(task["status"]) == set(d["arms"])
            and len(task["start"]) == len(task["goal"]) == 3,
            "invalid input",
        )
        refs = set()
        for tag, items in task["status"].items():
            require(set(items) == set(d["arms"][tag]), "unpaired")
            for method, (reason, k) in items.items():
                require((reason == "ok") == bool(k), "invalid decision")
                if k:
                    counts[tag] += 1
                    refs.add(k)
        label, k = task["closure"]
        require((label == "feasible") == bool(k), "wrong closure label")
        if k:
            refs.add(k)
            counts["closure"] += 1
        require(refs == set(task["plans"]), "unbound claim")
        n += len(refs)
        if refs and (not query or uid in query):
            groups[task["grid"]].append((uid, task))
    require(n == d["unique"] and counts == d["decisions"], "counts differ")
    if query:
        require(
            {uid for records in groups.values() for uid, _ in records} == set(query),
            "query not found or no positive claim",
        )
    return groups


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("capsule", type=Path, nargs="?")
    arg.add_argument("--raw", type=Path, default=Path("results/mf10/raw"))
    arg.add_argument("--digest", help="SHA-256 of the uncompressed claim file")
    arg.add_argument("--uid", nargs="+")
    arg.add_argument("--workers", type=int, default=1)
    arg.add_argument("--out", type=Path)
    arg.add_argument("--test", action="store_true")
    args = arg.parse_args()
    selftest()
    if args.test:
        print("Independent verifier unit checks passed")
        return
    require(
        args.capsule and 1 <= args.workers <= 64, "required capsule and 1–64 workers"
    )
    content = gzip.decompress(args.capsule.read_bytes())
    sig = digest(content)
    if args.digest:
        require(sig == args.digest, "claim digest mismatch")
    d = json.loads(content)
    groups = validate(d, args.raw, args.uid)
    proof = digest(
        b"".join(
            (ROOT / name).read_bytes()
            for name in (
                "verify_capsule11.py",
                "notch_cert11.py",
                "corner_proof11.py",
                "proof_inputs11.json",
                "capsule11.json",
            )
        )
    )
    source = [sig, proof, sorted(args.uid or [])]
    path = None
    if args.out:
        path = args.out / "maps"
        path.mkdir(parents=True, exist_ok=True)
        existing = args.out / "binding.json"
        if existing.exists():
            require(
                json.loads(existing.read_text()) == source, "output directory drift"
            )
        else:
            existing.write_text(json.dumps(source) + "\n")
    jobs = [
        (k, table, args.raw, d["grids"][k], path, source)
        for k, table in sorted(groups.items(), key=lambda it: -len(it[1]))
    ]
    rows = []

    # The pool performs no planning. Split only offline replay, at map granularity.
    def collect(parts):
        for i, a in enumerate(parts, 1):
            rows.extend(a)
            if i % 25 == 0:
                print("maps", i, "paths", len(rows), flush=True)

    if args.workers == 1:
        collect(map(check_one, jobs))
    else:
        with multiprocessing.Pool(args.workers) as pool:
            collect(pool.imap_unordered(check_one, jobs))
    rows.sort(key=lambda r: (r["uid"], r["sha"]))
    require(
        len({(r["uid"], r["sha"]) for r in rows})
        == len(rows)
        == sum(len(t["plans"]) for items in groups.values() for _, t in items),
        "lost paths",
    )
    by = Counter(r["status"] for r in rows)
    totals = Counter()
    for r in rows:
        for k in [
            "leaves",
            "segments",
            "axes_tested",
            "derivative_leaves",
            "spatially_clear",
        ]:
            totals[k] += r.get(k, 0)
    summary = dict(
        scope=d["scope"],
        selection=args.uid,
        claim=sig,
        implementation=proof,
        counts=by,
        maps=len(jobs),
        distinct=len(rows),
        references=sum(1 + x["references"].count(",") for x in rows),
        maximum_pva=max(r.get("max_error", 0) for r in rows),
        depth=max(r.get("depth", 0) for r in rows),
        **totals,
    )
    if args.out:
        with (args.out / "checks.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, sorted(set().union(*(r.keys() for r in rows))))
            w.writeheader()
            w.writerows(rows)
        (args.out / "summary.json").write_text(
            json.dumps(summary, indent=1, sort_keys=True) + "\n"
        )
    print(json.dumps(summary, sort_keys=True))
    if by["unresolved"]:
        print(
            "First unresolved",
            next(x for x in rows if x["status"] == "unresolved"),
            file=sys.stderr,
        )
        raise SystemExit(2)


if __name__ == "__main__":
    main()
