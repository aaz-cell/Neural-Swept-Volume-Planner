"""Classify the *severity* of strict 90 mm failures. Offline negative evidence only.

All bounds are on reconstructed C6 polynomials, on full solids and all walls.
An open penetration is required to call a strict overlap. Relaxing an offline
diagnostic level can never turn one of these failures into a release.
"""

from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import argparse, base64, gzip, json, math, multiprocessing, runpy, struct, zlib

PATH = Path(__file__).resolve()
T = json.loads(PATH.with_suffix(".json").read_text())
A = runpy.run_path(str(PATH.with_name("after11.py")))
P, S, U, require = map(A.__getitem__, ["P", "S", "U", "require"])
levels = [u * (U // 10**6) for u in T["cuts_um"]]
require(
    0 == min(levels) and levels == sorted(set(levels)) and levels[-1] == P["SAFETY"],
    "level order",
)
last = len(levels) - 1


def shape(body, p, g, component="all", *, padding=None):
    # Same affine Taylor enclosure as the positive verifier. Retain the
    # uncertainty radius separately for the opposite witness inequality.
    rows, pitch, w, h, discs, o = g
    hs = [v[2] for v in p]
    anchor = round((min(hs) + max(hs)) * 32768)
    mid = Q(anchor, 65536)
    span = max(abs(mid - min(hs)), abs(mid - max(hs)))
    err = 64 + math.ceil(U * span * span / 2 + 3 * span)
    b = [
        (
            math.floor((x - o[0]) * U),
            math.floor((y - o[1]) * U),
            math.floor((theta - mid) * U),
        )
        for x, y, theta in p
    ]
    hull = P["hull"]
    for piece in P["rotated"](body, anchor):
        v = hull(
            (x + a - (z * d // U), y + d + (z * a // U))
            for x, y, z in b
            for a, d in piece
        )
        x, y = zip(*v)
        edge = min(min(x), min(y), w - max(x), h - max(y))
        # The optional extension is used for reserve diagnostics only.
        if padding is not None:
            require(padding >= levels[-1], "invalid broad phase")
        pad = (levels[-1] if padding is None else padding) + err
        if component != "cells" and edge <= pad:
            yield "wall", edge, err
        if component == "boundary":
            continue
        for i in range(
            max(0, (min(y) - pad - 1) // pitch),
            min(len(rows), (max(y) + pad) // pitch + 1),
        ):
            for j in range(
                max(0, (min(x) - pad - 1) // pitch),
                min(len(rows[i]), (max(x) + pad) // pitch + 1),
            ):
                if not rows[i][j]:
                    continue
                ox = j * pitch
                oy = i * pitch
                if discs:
                    r = pitch // 2
                    p = [(a - ox - r, d - oy - r) for a, d in v]
                else:
                    r = 0
                    p = hull(
                        (a - ox - c, d - oy - e)
                        for a, d in v
                        for c in (0, pitch)
                        for e in (0, pitch)
                    )
                yield i * len(rows[i]) + j, (p, r), err


def below(marker, d, err, threshold):
    if marker == "wall":
        return d + err < threshold
    poly, r = d
    inward = threshold + r - err
    if inward > 0:
        return S["nearer"](poly, inward)
    # A ball about the origin survives rotation/rounding error.
    for (x, y), (a, b) in zip(poly, poly[1:] + poly[:1]):
        det = x * b - y * a
        if det <= 0 or det * det <= inward * inward * ((x - a) ** 2 + (y - b) ** 2):
            return False
    return True


def possible(body, poly, g, threshold, component):
    for marker, d, err in shape(body, poly, g, component):
        if marker == "wall":
            if d - err < threshold:
                return True
        elif not P["separated"](d[0], threshold + d[1] + err):
            return True
    return False


def band(body, curves, g, component="all"):
    require(component in ("all", "cells", "boundary"), "unknown component")
    # No threshold may be skipped without either complete dyadic separation
    # or an explicit point witness on the more severe side.
    hit = None
    hi = len(levels)
    unknown = set()
    visits = 0
    depth = 0

    def probe(i, f, z):
        nonlocal hi, hit
        if not hi:
            return
        for marker, d, e in shape(body, [z], g, component):
            while hi and below(marker, d, e, levels[hi - 1]):
                hi -= 1
                hit = (marker, i, f)

    def branch(i, v, l, k):
        nonlocal depth, visits
        if not hi:
            return
        visits += 1
        depth = max(depth, k)
        if not possible(body, v, g, levels[hi - 1], component):
            return
        a, b = P["halves"](v)
        prev = hi
        probe(i, Q(2 * l + 1, 2 << k), b[0])
        if not hi:
            return
        if k >= T["depth"] or all(z == v[0] for z in v[1:]):
            if hi == prev or possible(body, v, g, levels[hi - 1], component):
                unknown.add(hi - 1)
            return
        branch(i, a, l * 2, k + 1)
        branch(i, b, l * 2 + 1, k + 1)

    for i, z in enumerate(curves):
        probe(i, Q(0), z[0])
        probe(i, Q(1), z[-1])
    for i, z in enumerate(curves):
        branch(i, z, 0, 0)
    # An unresolved old cutoff above the new upper witness does not matter.
    # One at any *higher* threshold than the desired separation may have
    # stopped subdivision before that separation, so conservatively flag it.
    state = (
        "open"
        if hi and unknown
        else ("overlap" if not hi else "clearance" if hi <= last else "above")
    )
    row = dict(state=state, nodes=visits, depth=depth, unknown=len(unknown))
    if state in ("clearance", "above"):
        row.update(lower_um=T["cuts_um"][hi - 1])
    if hit:
        marker, i, f = hit
        row.update(
            upper_um=T["cuts_um"][hi],
            marker=marker,
            segment=i,
            numerator=f.numerator,
            denominator=f.denominator,
        )
    return row


def run_job(data):
    g, items, separate = data
    out = []
    for task, sc, expected, packed in items:
        b = zlib.decompress(base64.b64decode(packed, validate=True))
        require(S["digest"](b) == expected["sha"], "coefficient substitution")
        n = len(sc["times"])
        v = struct.unpack("<" + str(19 * n) + "d", b)
        require(list(v[-n:]) == sc["times"], "times")
        curves = [
            A["B"]["parts"](v[18 * i : 18 * i + 18], dt)[0]
            for i, dt in enumerate(sc["times"])
        ]
        z = band(task["name"], curves, g)
        require(z["state"] != "above", "contradiction with original witness")
        if separate:
            split = {
                src: band(task["name"], curves, g, src) for src in ("boundary", "cells")
            }
            for src, u in split.items():
                for k, v in u.items():
                    z[src + "_" + k] = v
            if all(r["state"] != "open" for r in [*split.values(), z]):
                require(
                    min(r.get("upper_um", 10**6) for r in split.values())
                    == z["upper_um"],
                    "component union",
                )
        out.append(
            dict(
                uid=task["uid"],
                dataset=task["dataset"],
                map=task["map"],
                sha=expected["sha"],
                **z
            )
        )
    return out


def run(o, raw, points, workers, pilot, separate):
    doc, groups, nav, _ = S["census"](o, raw, points)
    area = o / "portable"
    hist = S["readfile"](area / "after/checks.csv")
    restored = json.loads(
        gzip.decompress((area / "capsule_after.json.gz").read_bytes())
    )["cases"]
    selected = {r["uid"]: r for r in hist if r["legacy"] == "witness"}
    require(
        len(selected) == 1659
        and all(
            r["point_resolved"] == "1"
            and not r["changed"]
            and r["status"] in ("knot", "interior")
            for r in selected.values()
        ),
        "source set",
    )
    todo = []
    seen = set()
    for key, items in groups.items():
        group = []
        for task in items:
            uid = task["uid"]
            if uid not in selected:
                continue
            r = selected[uid]
            if pilot:
                pair = task["name"], r["status"]
                if pair in seen and float(r["upper"]) > 0:
                    continue
                seen.add(pair)
            group.append(
                (
                    task,
                    dict(times=doc["tasks"][uid]["times"]),
                    r,
                    restored[uid]["trajectory"],
                )
            )
        if group:
            todo.append((S["grid_data"](raw, doc, key, nav), group, separate))
    out = []
    with multiprocessing.get_context("fork").Pool(workers) as p:
        for batch in p.imap_unordered(run_job, todo):
            out += batch
    if not pilot:
        require(
            len(out) == len(selected) and {u["uid"] for u in out} == selected.keys(),
            "coverage",
        )
    dest = area / (
        ("components" if separate else "severity") + ("_pilot" if pilot else "")
    )
    S["writefile"](dest / "checks.csv", sorted(out, key=lambda r: r["uid"]))
    stats = dict(
        rows=len(out),
        state=Counter(r["state"] for r in out),
        upper_um=Counter(r.get("upper_um", -1) for r in out),
        depth=max(r["depth"] for r in out),
        nodes=sum(r["nodes"] for r in out),
        seed=T["seed"],
    )
    if separate:
        stats["components"] = Counter(
            x["cells_state"] + "/" + x["boundary_state"] for x in out
        )
    (dest / "summary.json").write_text(
        json.dumps(stats, sort_keys=True, indent=2) + "\n"
    )
    print(stats, flush=True)


def test():
    g = ([bytes(10) for _ in range(10)], U, U * 10, U * 10, False, (0, 0, 0))
    g[0][4] = bytes([0] * 4 + [1] + [0] * 5)

    def wall(g, x, y):
        return band("long", [[(Q(str(x)), Q(str(y)), Q(0))] * 6], g)

    for x in ("0.10", "4.5", "3.41"):
        require(wall(g, x, "4.5")["state"] == "overlap", "overlap")
    require(wall(g, "3.348", "4.5")["upper_um"] == 60000, "clearance")
    require(wall(g, "3.30", "4.5")["state"] == "above", "safe control")
    circ = (*g[:4], True, g[5])
    require(wall(circ, "4.5", "4.5")["state"] == "overlap", "cylinder")
    require(wall(circ, "3.31", "4.5")["state"] == "open", "threshold tie")
    require(
        band("long", [[(Q(x), Q(9, 2), Q(0)) for x in (2, 2, 2, 7, 7, 7)]], g)["state"]
        == "overlap",
        "interior",
    )
    print("offline bands self-test ok", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/mf11"))
    p.add_argument("--raw", type=Path, default=Path("results/mf10/raw"))
    p.add_argument("--table", type=Path, default=Path("results/mf10/points.csv"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--components", action="store_true")
    a = p.parse_args()
    test()
    run(a.root, a.raw, a.table, a.workers, a.pilot, a.components)
