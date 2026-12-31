"""Independent checks on the *unrepaired* MF10 foreground. Use python3 -I.

A strict witness is a concrete dyadic time on an archived polynomial, never
the distance to a point cloud. A complete interval proof is required before
calling a reference input safe. Labels in the original study remain frozen.
"""

from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import argparse, base64, gzip, json, math, multiprocessing, runpy, struct, zlib

HERE = Path(__file__).resolve().parent
W = runpy.run_path(str(HERE / "wholecase11.py"))
S, P = W["S"], W["POS"]
T = json.loads((HERE / "start11.json").read_text())
require, digest, U = S["require"], S["digest"], S["U"]


def edges(g, q):
    """Regenerate the four exposed-face lists in MF10's *diagnostic* order."""
    rows, pitch, w, h, discs, o = g
    r = pitch / U
    pad = math.ceil(2 / r) + 1
    require(not o[2] and r in (0.05, 0.15, 1.0), "grid type")
    a, b = zip(
        *[
            (math.floor((x - float(o[0])) / r), math.floor((y - float(o[1])) / r))
            for x, y, _ in q
        ]
    )
    occupied = [
        (x, y)
        for y in range(max(0, min(b) - pad), min(len(rows), max(b) + pad + 1))
        for x in range(max(0, min(a) - pad), min(len(rows[y]), max(a) + pad + 1))
        if rows[y][x]
    ]
    k = math.ceil(r / 0.15)
    require(not discs or k == 1, "cylinder resolution")
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        offsets = [
            (
                r * (dx / 2 + dy * ((i + 0.5) / k - 0.5)),
                r * (dy / 2 + dx * ((i + 0.5) / k - 0.5)),
            )
            for i in range(k)
        ]
        for x, y in occupied:
            if (
                not (0 <= y + dy < len(rows) and 0 <= x + dx < len(rows[0]))
                or rows[y + dy][x + dx]
            ):
                continue
            for u, v in offsets:
                i = (x + 0.5) * r + float(o[0]) + u
                j = (y + 0.5) * r + float(o[1]) + v
                if any(
                    math.sqrt((i - xx) * (i - xx) + (j - yy) * (j - yy)) < 2
                    for xx, yy, _ in q
                ):
                    yield i, j


def read(blob):
    b = zlib.decompress(base64.b64decode(blob, validate=True))
    n = (len(b) - 24) // 176
    require(n > 0 and 176 * n + 24 == len(b), "initial bytes")
    v = struct.unpack("<" + str(22 * n + 3) + "d", b)
    require(all(math.isfinite(u) for u in v), "nonfinite")
    q = [v[3 * j : 3 * j + 3] for j in range(n + 1)]
    t = v[3 * n + 3 : 4 * n + 3]
    c = [v[4 * n + 3 + 18 * j : 4 * n + 3 + 18 * (j + 1)] for j in range(n)]
    return q, t, c, b[: 32 * n + 24]


def bind(g, u, task, blob):
    q, t, c, b = read(blob)
    lng = int(u["segments"])
    m = (lng + 11) // 12
    cuts = [i * (lng // m) + min(i, lng % m) for i in range(m + 1)]
    require(all(x == (3.8 if g[1] == U else 2.6) for x in t), "changed duration")
    if task is None:
        require(u["front"] == "direct" and len(t) == lng, "scope")
        for row, p in zip(S["endpoints"](u, g), [q[0], q[-1]]):
            require(list(p[:2]) == row[:2], "global input xy")
            W["lift"](Q(p[2]), row[2])
        return q, t, c, set(cuts)
    j = int(u["block"])
    require(
        0 <= j < m and cuts[j + 1] - cuts[j] == len(t) == int(u["changed"]),
        "chunk identity",
    )
    require(
        list(q[0]) == task["start"]
        and list(q[-1]) == task["goal"]
        and list(t) == task["times"],
        "splice file",
    )
    points = list(edges(g, q)) or [(1e5, 1e5)]
    buf = b"".join(struct.pack("<dd", x, y) for x, y in points)
    require(
        len(points) == int(u["witnesses"])
        and digest(u["name"].encode() + b + buf) == task["init"] == u["init_sha"],
        ("initial commitments", u["uid"], len(points), u["witnesses"]),
    )
    return q, t, c, {0, len(c)}


def point(g, name, p):
    x, y, h = p
    # Only for this pointwise evaluation. No angle wraps inside the
    # interval test. The 1 micrometre inward allowance includes the
    # <1e-12 radian error of subtracting these integer turns.
    require(abs(h) < 1000, "unexpected angle")
    pi = W["COVER"]["PI"]
    angle = h - round(h / (2 * pi)) * 2 * pi
    return S["witness"](g, name, (x + g[-1][0], y + g[-1][1], angle))


def parts(z, t):
    raw = tuple(map(Q, z))
    c = [raw[i : i + 3] for i in range(0, 18, 3)]
    return [P["controls"](c, Q(t), k) for k in range(5)]


def locate(g, name, v, count, seg, l=0, d=0):
    # Complete on successful leaves. Explore the other child even
    # if the first was undecided. Never prune by a discrete score.
    count["depth"] = max(count["depth"], d)
    if P["interval"](v, name, g, count):
        count["leaves"] += 1
        return None
    a, b = P["halves"](v)
    hit = point(g, name, b[0])
    if hit:
        return (seg, Q(2 * l + 1, 2 << d), hit)
    if d >= T["interval_depth"]:
        count["maybe"] += 1
        return None
    return locate(g, name, a, count, seg, l * 2, d + 1) or locate(
        g, name, b, count, seg, 2 * l + 1, d + 1
    )


def result(g, name, q, t, c, cuts):
    count = Counter()
    error = Q(0)
    c4 = Q(0)
    prior = None
    pieces = []
    found = None
    for i, (raw, dt) in enumerate(zip(c, t)):
        v = parts(raw, dt)
        for k, z in enumerate(v):
            if k == 0:
                error = max(
                    error,
                    *(
                        abs(e - Q(x))
                        for y, xs in [(z[0], q[i]), (z[-1], q[i + 1])]
                        for e, x in zip(y, xs)
                    )
                )
            if 0 < k <= 2:
                if i in cuts:
                    error = max(error, *map(abs, z[0]))
                if i + 1 in cuts:
                    error = max(error, *map(abs, z[-1]))
                P["dynamics"](z, k, count)
            if prior and i not in cuts:
                dif = max(abs(e - f) for e, f in zip(z[0], prior[k]))
                if k <= 2:
                    error = max(error, dif)
                else:
                    c4 = max(c4, dif)
        prior = [z[-1] for z in v]
        xy = [tuple(w - h for w, h in zip(x, g[-1])) for x in v[0]]
        pieces.append(xy)
        if found is None:
            for f, z in enumerate((xy[0], xy[-1])):
                if P["interval"]([z], name, g, count):
                    continue
                hit = point(g, name, z)
                if hit:
                    found = (i, Q(f), hit)
                    break
                count["knot_unknown"] += 1
    require(max(error, c4) <= P["EPS"], ("initial PVA or C4", float(error), float(c4)))
    knot = found is not None
    if not knot:
        for i, v in enumerate(pieces):
            found = locate(g, name, v, count, i)
            if found:
                break
    row = dict(
        status="unresolved" if count["maybe"] else "verified",
        pva=float(error),
        c4=float(c4),
        segments=len(t),
        knot_unknown=count["knot_unknown"],
        max_depth=count["depth"],
        leaves=count["leaves"],
        derivatives=count["derivative_leaves"],
    )
    if found:
        i, f, (ob, part) = found
        row.update(
            status="knot" if knot else "interior",
            segment=i,
            numerator=f.numerator,
            denominator=f.denominator,
            time=float(sum(map(Q, t[:i])) + f * Q(t[i])),
            entity=ob,
            material=part,
        )
    return row


def check(job):
    key, grid, items, nav, raw = job
    g = S["grid_data"](raw, grid, key, nav)
    out = []
    for u, task, blob in items:
        name = u["name"]
        data = bind(g, u, task, blob)
        row = result(g, name, *data)
        out.append(dict(uid=u["uid"], body=name, grid=key, front=u["front"], **row))
    return out


def selftest():
    r = U
    rows = [bytearray(16) for i in range(8)]
    rows[3][7] = 1
    g = rows, r, 16 * U, 8 * U, False, (0, 0, 0)
    q = [[2.5, 3.5, 0], [13.5, 3.5, 0]]

    def line(v):
        d = 20
        z = [tuple(v[0]), (0, 0, 0), (0, 0, 0)] + [
            (11 * Q(b, d**k), 0, 0) for k, b in enumerate((10, -15, 6), 3)
        ]
        return result(g, "rect", v, [d], [sum(z, ())], {0, 1})

    require(line(q)["status"] == "interior", "swept crossing")
    require(
        line([[x, y + 2, z] for x, y, z in q])["status"] == "verified",
        "clear path control",
    )
    require(
        line([[x, y, 8 * math.pi] for x, y, _ in q])["status"] == "interior",
        "unwrapped",
    )
    require(
        line([[x - 2, y, z] for x, y, z in q])["status"] == "interior",
        "100 mm from boundary",
    )
    require(
        line([[x - 2.02, y, z] for x, y, z in q])["status"] == "knot",
        "80 mm from boundary",
    )


def run(o, raw, points, workers, pilot):
    doc, groups, nav, full = S["census"](o, raw, points)
    path = o / "portable/mf10_front.csv"
    require(digest(path.read_bytes()) == T["front_sha"], "MF10 launch table")
    oldrows = S["readfile"](path)
    ref = {t["dataset"] + "." + t["map"] + "." + t["id"]: t for t in oldrows}
    require(len(oldrows) == len(ref) == 3850, "duplicate MF10 task")
    for items in groups.values():
        for u in items:
            require(
                all(u[k] == v for k, v in ref[u["uid"]].items() if k != "front_ms"),
                "MF10 identities",
            )
    payload = gzip.decompress((o / "portable/capsule_start.json.gz").read_bytes())
    d = json.loads(payload)
    initials = d["initial"]
    require(
        set(initials) == set(full)
        and d["source"] == doc["source"]
        and d["protocol"] == T,
        "input scope",
    )
    jobs = []
    for key, items in sorted(groups.items()):
        if pilot and key.startswith("barn/") and int(key[5:]) > 12:
            continue
        items = [r for r in items if r["uid"] in initials]
        if pilot:
            items = items[:3]
        if not items:
            continue
        tasks = []
        for u in items:
            uid = u["uid"]
            state = doc["tasks"].get(uid)
            tasks.append(
                (
                    u,
                    (
                        None
                        if state is None
                        else {k: state[k] for k in ("start", "goal", "times", "init")}
                    ),
                    initials[uid],
                )
            )
        grid = {"grids": {key: doc["grids"][key]} if key in doc["grids"] else {}}
        jobs.append((key, grid, tasks, nav if key == "nav/0" else None, raw))
    out = []
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for i, rows in enumerate(
            pool.imap_unordered(check, sorted(jobs, key=lambda x: -len(x[2]))), 1
        ):
            out.extend(rows)
            if i % 50 == 0:
                print("maps", i, "initials", len(out), flush=True)
    out.sort(key=lambda x: x["uid"])
    if not pilot:
        require(len(out) == 3295, "wrong count")
    folder = o / "portable" / ("start_pilot" if pilot else "start")
    stats = dict(
        source=doc["source"],
        original=digest(payload),
        implementation=digest(Path(__file__).read_bytes()),
        results=Counter(r["front"] + "/" + r["status"] for r in out),
        unclear_knot=sum(1 for r in out if r["knot_unknown"]),
        max_c4=max(r["c4"] for r in out),
        max_pva=max(r["pva"] for r in out),
        segments=sum(r["segments"] for r in out),
    )
    S["writefile"](folder / "checks.csv", out)
    (folder / "summary.json").write_text(
        json.dumps(stats, sort_keys=True, indent=2) + "\n"
    )
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/mf11"))
    parser.add_argument("--raw", type=Path, default=Path("results/mf10/raw"))
    parser.add_argument("--table", type=Path, default=Path("results/mf10/points.csv"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--test", action="store_true")
    arg = parser.parse_args()
    selftest()
    if not arg.test:
        run(arg.root, arg.raw, arg.table, arg.workers, arg.pilot)
