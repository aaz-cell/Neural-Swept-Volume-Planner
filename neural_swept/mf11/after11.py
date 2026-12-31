"""Independent C6 forensic replay from *reconstructed*, quarantined coefficients.

A matching fingerprint is not an archival coefficient hash. The point test is
a diagnostic and cannot authorize any robot motion. Uses CPython -I.
"""

from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import argparse, base64, csv, gzip, io, json, math, multiprocessing, runpy, struct, zlib

PATH = Path(__file__).resolve()
T = json.loads(PATH.with_suffix(".json").read_text())
B = runpy.run_path(str(PATH.with_name("start11.py")))
P, S, U, require = map(B.__getitem__, ["P", "S", "U", "require"])
digest = S["digest"]


def clear(v, name, pts, count, depth=0):
    """Covers the exact point list. Use local *world* poses, not image pixels."""
    count["height"] = max(count["height"], depth)
    x, y, h = zip(*v)
    code = round((min(h) + max(h)) * 32768)
    o = Q(code, 65536)
    span = max(abs(min(h) - o), abs(max(h) - o))
    ir = P["SAFETY"] + 66 + math.ceil(U * span * span / 2 + 3 * span)
    scaled = [
        (math.floor(a * U), math.floor(b * U), math.floor((c - o) * U)) for a, b, c in v
    ]
    for part in P["rotated"](name, code):
        p = P["hull"](
            (a + i - r * j // U, b + j + r * i // U)
            for a, b, r in scaled
            for i, j in part
        )
        x, y = zip(*p)
        x0, x1, y0, y1 = min(x) - ir, max(x) + ir, min(y) - ir, max(y) + ir
        if any(
            not P["separated"]([(a - i, b - j) for a, b in p], ir)
            for i, j in pts
            if x0 <= i <= x1 and y0 <= j <= y1
        ):
            if depth >= T["max_depth"]:
                return Q(0)
            a, b = P["halves"](v)
            left = clear(a, name, pts, count, depth + 1)
            if left != Q(1, 2 << depth):
                return Q(0)
            return left + clear(b, name, pts, count, depth + 1)
    count["leaves"] += 1
    return Q(1, 1 << depth)


def inspect(g, name, task, t, pts, b):
    n = len(t)
    require(len(b) == n * 152, "wrong length")
    v = struct.unpack("<" + str(19 * n) + "d", b)
    require(all(map(math.isfinite, v)) and tuple(t) == v[-n:], "times changed")
    pts = [(round(Q(a) * U), round(Q(b) * U)) for a, b in pts]
    prev = [task["start"], P["ZERO"], P["ZERO"]]
    gap = Q(0)
    count = Counter()
    parts = []
    ok = True
    for i, dt in enumerate(t):
        ctrl = B["parts"](v[18 * i : 18 * i + 18], dt)
        for k in range(3):
            gap = max(gap, *(abs(a - Q(b)) for a, b in zip(ctrl[k][0], prev[k])))
            if k:
                P["dynamics"](ctrl[k], k, count)
            prev[k] = ctrl[k][-1]
        ok &= clear(ctrl[0], name, pts, count) == 1
        parts.append([tuple(x - y for x, y in zip(p, g[-1])) for p in ctrl[0]])
    for a, end in zip(prev, [task["goal"], P["ZERO"], P["ZERO"]]):
        gap = max(gap, *(abs(e - Q(f)) for e, f in zip(a, end)))
    require(gap <= P["EPS"], "PVA error")
    row = dict(
        sha=digest(b),
        point_resolved=int(ok),
        points=len(pts),
        point_depth=count["height"],
        point_leaves=count["leaves"],
        pva=float(gap),
        segments=n,
    )
    unknown = 0
    hit = None
    for i, z in enumerate(parts):
        for k, p in enumerate((z[0], z[-1])):
            if P["interval"]([p], name, g, count):
                continue
            witness = B["point"](g, name, p)
            if witness:
                hit = i, Q(k), witness
                break
            unknown += 1
        if hit:
            break
    knot = bool(hit)
    if hit is None:
        for i, z in enumerate(parts):
            hit = B["locate"](g, name, z, count, i)
            if hit:
                break
    row.update(
        knot_unknown=unknown, status="unresolved" if count["maybe"] else "verified"
    )
    if hit:
        i, f, (material, j) = hit
        row.update(
            status="knot" if knot else "interior",
            segment=i,
            numerator=f.numerator,
            denominator=f.denominator,
            obstacle=material,
            part=j,
            time=float(sum(map(Q, t[:i])) + f * Q(t[i])),
        )
    return row


def one(data):
    g, records = data
    out = []
    for r, sc, blob, past, candidate, delta in records:
        q, t, _, _ = B["bind"](g, r, sc, blob)
        pts = list(B["edges"](g, q)) or [(1e5, 1e5)]
        b = zlib.decompress(base64.b64decode(candidate, validate=True))
        row = inspect(g, r["name"], sc, t, pts, b)
        out.append(
            dict(
                uid=r["uid"],
                dataset=r["dataset"],
                map=r["map"],
                body=r["name"],
                legacy=past["grid_reason"],
                original=past["reason"],
                upper=past["grid_upper"],
                changed="|".join(delta),
                **row
            )
        )
    return out


def run(o, raw, points, workers, pilot):
    doc, groups, nav, _ = S["census"](o, raw, points)
    area = o / "portable"
    store = json.loads(gzip.decompress((area / "capsule_after.json.gz").read_bytes()))
    init = json.loads(gzip.decompress((area / "capsule_start.json.gz").read_bytes()))[
        "initial"
    ]
    history = gzip.decompress((area / "mf10_public.csv.gz").read_bytes())
    require(
        store["config"] == T
        and store["input"] == doc["source"]
        and digest(history) == T["history"],
        "history",
    )
    runs = store["cases"]
    rows = [
        r
        for r in csv.DictReader(io.StringIO(history.decode()))
        if r["point_ok"] == "1" and r["method"] == T["method"]
    ]
    reported = {".".join(r[k] for k in ["dataset", "map", "id"]): r for r in rows}
    require(
        set(reported) == set(runs) and len(rows) == len(runs) == T["rows"],
        "history scope",
    )
    require(
        sum(r["grid_reason"] == "witness" for r in rows) == T["confirmed"],
        "witness scope",
    )
    todo = []
    picked = set()
    for key, items in groups.items():
        block = []
        for r in items:
            uid = r["uid"]
            if uid not in runs:
                continue
            past = reported[uid]
            if pilot:
                pair = r["name"], past["grid_reason"]
                if pair in picked:
                    continue
                picked.add(pair)
            d = runs[uid]
            delta = []
            for f in T["fields"]:
                a = past[f] if f == "grid_reason" else float(past[f]).hex()
                if a != d["fingerprint"][f]:
                    delta.append(f)
            sc = {k: doc["tasks"][uid][k] for k in ("start", "goal", "times", "init")}
            block.append((r, sc, init[uid], past, d["trajectory"], delta))
        if block:
            todo.append((S["grid_data"](raw, doc, key, nav), block))
    out = []
    with multiprocessing.get_context("fork").Pool(workers) as p:
        for batch in p.imap_unordered(one, todo):
            out += batch
    if not pilot:
        require(
            len(out) == len(rows) and {u["uid"] for u in out} == runs.keys(),
            "check coverage",
        )
    dest = area / ("after_pilot" if pilot else "after")
    S["writefile"](dest / "checks.csv", sorted(out, key=lambda r: r["uid"]))
    for u in out:
        require(
            not (
                u["legacy"] == "ok"
                and u["status"] in ("knot", "interior")
                and not u["changed"]
            ),
            "contradiction",
        )
    rep = dict(
        rows=len(out),
        changes=sum(bool(r["changed"]) for r in out),
        source=T["history"],
        checker=digest(PATH.read_bytes()),
        groups=Counter(x["legacy"] + "/" + x["status"] for x in out),
        segments=sum(x["segments"] for x in out),
        point_covered=sum(r["point_resolved"] for r in out),
        uncertain_knots=sum(r["knot_unknown"] for r in out),
        max_pva=max(r["pva"] for r in out),
        depth=max(r["point_depth"] for r in out),
    )
    (dest / "summary.json").write_text(json.dumps(rep, sort_keys=True, indent=2) + "\n")
    print(rep, flush=True)


def test():
    stats = Counter()
    # Body through an interior point and stationary far away.
    require(clear([(Q(0), Q(0), Q(0))] * 6, "rect", [(U * 2, 0)], stats) == 1, "empty")
    # A degenerate time cell is intentionally left undecided, never certified.
    require(
        clear([(Q(0), Q(0), Q(0))] * 6, "rect", [(0, 0)], stats, T["max_depth"]) == 0,
        "occupied",
    )
    require(clear([(Q(0), Q(0), Q(0))] * 6, "L", [(0, 0)], stats) == 0, "inside L")
    require(
        clear([(Q(0), Q(0), Q(0))] * 6, "L", [(3 * U // 10, 2 * U // 10)], stats) == 1,
        "L recess",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/mf11"))
    p.add_argument("--raw", type=Path, default=Path("results/mf10/raw"))
    p.add_argument("--table", type=Path, default=Path("results/mf10/points.csv"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    test()
    run(a.root, a.raw, a.table, a.workers, a.pilot)
