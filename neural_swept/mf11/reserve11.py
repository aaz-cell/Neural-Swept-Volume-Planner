"""Extra geometric reserve of released curves, in the frozen physical model.

Only CPython's stdlib is used. The nominal 90 mm condition is a prerequisite
from a separate positive proof for this exact trajectory, not a variable.
"""

import argparse, base64, csv, gzip, json, math, multiprocessing, runpy, struct
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path

here = Path(__file__).resolve().parent
spec = json.loads((here / "reserve11.json").read_text())
D = runpy.run_path(str(here / "depthband11.py"))
P, S, U, require = [D[k] for k in ("P", "S", "U", "require")]
digest = P["digest"]
levels = spec["levels"]
thresholds = [P["SAFETY"] + i * (U // 1_000_000) for i in levels]
require(
    levels == sorted(set(levels)) and levels[0] == 0 and P["SAFETY"] == 9 * U // 100,
    "levels",
)
ceiling = thresholds[-1]


def bounds(name, v, g):
    """v consists of exact world-space Bernstein controls. index 0 certified upstream."""
    upper = len(levels)
    # A witness is a point on the actual trajectory; no hull vertex at a
    # non-endpoint can serve as a witness.
    hit = {}

    def sample(i, f, x):
        nonlocal upper
        for key, dist, err in D["shape"](name, [x], g, padding=ceiling):
            while upper and D["below"](key, dist, err, thresholds[upper - 1]):
                upper -= 1
                hit.update(
                    marker=key,
                    piece=i,
                    numerator=f.numerator,
                    denominator=f.denominator,
                )
        require(upper > 0, "nominal safety contradiction")

    for i, p in enumerate(v):
        sample(i, Q(0), p[0])
        sample(i, Q(1), p[-1])
    endpoint_hi = upper
    count = Counter()
    limit = upper - 1

    def visit(i, p, l, depth):
        nonlocal limit
        limit = min(limit, upper - 1)
        if not limit:
            return
        if count["nodes"] >= spec["max_nodes"]:
            limit = 0
            count["exhausted"] += 1
            return
        count["nodes"] += 1
        count["depth"] = max(count["depth"], depth)

        def proven(m):
            for key, dist, err in D["shape"](name, p, g, padding=ceiling):
                if key == "wall":
                    if dist - err < thresholds[m]:
                        return False
                elif not P["separated"](dist[0], thresholds[m] + dist[1] + err):
                    return False
            return True

        if proven(limit):
            return
        a, b = P["halves"](p)
        sample(i, Q(2 * l + 1, 2 << depth), b[0])
        limit = min(limit, upper - 1)
        if not limit:
            return
        # If the threshold lies on an exact tie, record a bracket rather than
        # lowering a safety margin to pass it. Continue looking for a witness.
        if depth >= spec["max_level"] or all(x == p[0] for x in p[1:]):
            while limit and not proven(limit):
                limit -= 1
            count["stalls"] += 1
            return
        visit(i, a, 2 * l, depth + 1)
        visit(i, b, 2 * l + 1, depth + 1)

    for i, p in enumerate(v):
        visit(i, p, 0, 0)
    require(0 <= limit < upper, "non-overlapping reserve bracket")
    return dict(
        lower_um=levels[limit],
        upper_um=levels[upper] if upper < len(levels) else "",
        knots_upper_um=levels[endpoint_hi] if endpoint_hi < len(levels) else "",
        undecided=upper - limit - 1,
        nodes=count["nodes"],
        depth=count["depth"],
        exhausted=count["exhausted"],
        stalls=count["stalls"],
        **hit,
    )


def test():
    zero = P["ZERO"]
    # 'long' extends exactly +/-0.60 m nominally. Use an analytic wall gap
    # constructed from the actual footprint, including binary64 rounding.
    g = ([bytearray(10) for _ in range(10)], U, 10 * U, 10 * U, False, zero)
    radius = max(Q(x) for x, y in P["LOCK"]["bodies"]["long"])
    a = Q(0), Q(4), Q(0)

    def line(vals):
        return [(radius + Q(x), a[1], a[2]) for x in vals]

    for i in range(len(levels)):
        dx = Q(90000 + levels[i] + 1, 1000000)
        r = bounds("long", [line([dx] * 6)], g)
        require(
            r["lower_um"] == levels[i] and not r["undecided"], "translation bracket"
        )
    r = bounds("long", [line([".091"] * 6)], g)
    require(r["undecided"] == 1 and r["lower_um"] == 500, "do not decide a tie")
    # Endpoints have >50 mm spare, the interior passes much closer to the wall.
    r = bounds("long", [line([".15", ".092", ".092", ".092", ".092", ".15"])], g)
    require(r["knots_upper_um"] == "" and r["upper_um"] == 10000, "continuous gap")
    try:
        bounds("long", [line([".089"] * 6)], g)
    except (ValueError, AssertionError):
        pass
    else:
        raise ValueError("missed nominal contradiction")
    print("translation and continuous interval checks passed", flush=True)


def job(args):
    grid, definition, items, raw, file, stamp = args
    if file.exists():
        record = json.loads(file.read_bytes())
        require(record["stamp"] == stamp and record["grid"] == grid, "old checkpoint")
        return record["rows"]
    g = P["raster"](raw, grid, definition)
    rows = []
    for uid, name, k, encoded, methods in items:
        buf = base64.b64decode(encoded, validate=True)
        require(digest(buf) == k and len(buf) % (19 * 8) == 0, "changed data")
        n = len(buf) // (19 * 8)
        v = struct.unpack("<" + str(19 * n) + "d", buf)
        require(all(map(math.isfinite, v)) and min(v[-n:]) > 0, "invalid polynomial")
        poly = [
            P["controls"](
                [tuple(map(Q, v[s : s + 3])) for s in range(j, j + 18, 3)], Q(t), 0
            )
            for j, t in zip(range(0, 18 * n, 18), v[-n:])
        ]
        info = bounds(name, poly, g)
        rows.append(
            dict(
                uid=uid,
                grid=grid,
                name=name,
                sha=k,
                arms=",".join(sorted(methods)),
                segments=n,
                **info,
            )
        )
    tmp = file.with_suffix(".part")
    tmp.write_text(json.dumps(dict(stamp=stamp, grid=grid, rows=rows), sort_keys=True))
    tmp.replace(file)
    return rows


def run(o, raw, workers, pilot):
    area = o / "portable"
    mode = "reserve_pilot" if pilot else "reserve"
    dest = area / mode
    path = dest / "maps"
    path.mkdir(exist_ok=True, parents=True)
    source = gzip.decompress((area / "capsule_full.json.gz").read_bytes())
    doc = json.loads(source)
    groups = P["validate"](doc, raw, None)
    passed = S["readfile"](area / "full/checks.csv")
    nominal = {(r["uid"], r["sha"]) for r in passed if r["status"] == "verified"}
    require(len(nominal) == len(passed) == doc["unique"], "nominal proofs missing")
    dev = {
        r["uid"]
        for r in S["readfile"](o / "frozen.csv")
        if r["dev"] == "1" and r["front"] == "repair"
    }
    require(len(dev) == 327, "development set")
    deps = [
        "reserve11.py",
        "reserve11.json",
        "depthband11.py",
        "after11.py",
        "start11.py",
        "verify_capsule11.py",
        "scope11.py",
        "notch_cert11.py",
        "corner_proof11.py",
        "proof_inputs11.json",
    ]
    stamp = digest(source) + digest(b"".join((here / f).read_bytes() for f in deps))
    jobs = []
    expected = set()
    for key, entries in groups.items():
        items = []
        chosen = 0
        for uid, r in sorted(entries):
            if pilot and (uid not in dev or chosen >= 2):
                continue
            by = {}
            for arm in spec["arms"]:
                _, k = r["status"][spec["tag"]][arm]
                if not k:
                    continue
                require((uid, k) in nominal, "no nominal certificate")
                by.setdefault(k, []).append(arm)
                expected.add((uid, arm))
            chosen += bool(by)
            items.extend(
                (uid, r["name"], k, r["plans"][k], methods) for k, methods in by.items()
            )
        if items:
            jobs.append(
                (
                    key,
                    doc["grids"][key],
                    items,
                    raw,
                    path / (digest(key.encode()) + ".json"),
                    stamp,
                )
            )
    jobs.sort(key=lambda x: -len(x[2]))
    rows = []
    with multiprocessing.Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs), 1):
            rows.extend(r)
            if not i % 50:
                print("maps", i, "records", len(rows), flush=True)
    actual = [(r["uid"], m) for r in rows for m in r["arms"].split(",")]
    require(len(actual) == len(expected) and set(actual) == expected, "coverage")
    rows.sort(key=lambda r: (r["uid"], r["sha"]))
    S["writefile"](dest / "checks.csv", rows)
    rec = dict(
        stamp=stamp,
        records=len(rows),
        approvals=len(actual),
        unique=len({r["uid"] for r in rows}),
        unresolved=sum(bool(r["undecided"]) for r in rows),
        exhausted=sum(r["exhausted"] for r in rows),
        visited=sum(r["nodes"] for r in rows),
        bands=Counter(r["lower_um"] for r in rows),
    )
    (dest / "summary.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    print(rec, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("goal", choices=["test", "pilot", "full"])
    ap.add_argument("--root", type=Path, default=Path("results/mf11"))
    ap.add_argument("--raw", type=Path, default=Path("results/mf10/raw"))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    test()
    if a.goal != "test":
        run(a.root, a.raw, a.workers, a.goal == "pilot")
