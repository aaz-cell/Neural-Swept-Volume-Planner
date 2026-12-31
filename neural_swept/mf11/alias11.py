"""Independent, standard-library counterexample to two incomplete checks.

Bound the length of the *set of violating times*. Cells still unknown at the
two roots are charged in full to its upper bound. No negative time cell can
be used to give an online clearance certificate.
"""

from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import argparse, gzip, json, math, runpy

PATH = Path(__file__).resolve()
T = json.loads(PATH.with_suffix(".json").read_text())
BEFORE = runpy.run_path(str(PATH.with_name("start11.py")))
P, S, U, require = map(BEFORE.__getitem__, ["P", "S", "U", "require"])
H = P["hull"]
MICRON = U // 10**6


def tube(v):
    """Affine rigid-motion enclosure of each particular body vertex."""
    lo = min(z[2] for z in v)
    hi = max(z[2] for z in v)
    code = round((lo + hi) * 32768)
    center = Q(code, 65536)
    span = max(abs(lo - center), abs(hi - center))
    err = 64 + math.ceil(U * span * span / 2 + 3 * span)
    scaled = [
        (math.floor(x * U), math.floor(y * U), math.floor((h - center) * U))
        for x, y, h in v
    ]
    [piece] = P["rotated"]("long", code)
    clouds = [
        [(x + a - z * b // U, y + b + z * a // U) for x, y, z in scaled]
        for a, b in piece
    ]
    return clouds, err


def point_set(v, points, stats, depth=0):
    clouds, err = tube(v)
    poly = H(a for c in clouds for a in c)
    pad = T["point_floor_um"] * MICRON + err + 2
    x, y = zip(*poly)
    choices = [
        (i, j)
        for i, j in points
        if min(x) - pad <= i <= max(x) + pad and min(y) - pad <= j <= max(y) + pad
    ]
    if all(P["separated"]([(a - i, b - j) for a, b in poly], pad) for i, j in choices):
        stats["point_leaf"] += 1
        stats["point_depth"] = max(depth, stats["point_depth"])
        return Q(1, 1 << depth)
    require(depth < T["max_depth"], "point-cloud proof unresolved")
    a, b = P["halves"](v)
    return point_set(a, points, stats, depth + 1) + point_set(
        b, points, stats, depth + 1
    )


def within(v, ceiling):
    x, y = T["corner"]
    clouds, err = tube(v)
    r = ceiling * MICRON - err
    if r <= 0:
        return False
    j = T["body_vertex"]
    left = clouds[j]
    if all((a - x * U) ** 2 + (b - y * U) ** 2 < r * r for a, b in left):
        return True
    # Project the target to a material edge at the start of this interval.
    # Keep the convex weights fixed, and test the whole polynomial hull.
    a, b = left[0]
    for i in ((j - 1) % len(clouds), (j + 1) % len(clouds)):
        right = clouds[i]
        u, v = right[0]
        d = (u - a) ** 2 + (v - b) ** 2
        p = (x * U - a) * (u - a) + (y * U - b) * (v - b)
        if 0 < p < d and all(
            ((d - p) * l + p * m - d * x * U) ** 2
            + ((d - p) * n + p * o - d * y * U) ** 2
            < (r * d) ** 2
            for (l, n), (m, o) in zip(left, right)
        ):
            return True
    return False


def sample(v, g, stats, depth=0):
    if depth < 7:
        a, b = P["halves"](v)
        return sample(a, g, stats, depth + 1) + sample(b, g, stats, depth + 1)
    for z in [v[0], v[-1]]:
        # Extend the robot's convex enclosure by 69 additional micrometres
        # only at the evaluation instants, without touching the online gate.
        clouds, e = tube([z])
        p = H(a for c in clouds for a in c)
        x, y = zip(*p)
        margin = T["sample_floor_um"] * MICRON + e
        rows, pitch, w, h, discs, o = g
        require(min(min(x), w - max(x), min(y), h - max(y)) >= margin, "wall")
        for j in range((min(y) - margin) // U, (max(y) + margin) // U + 1):
            for i in range((min(x) - margin) // U, (max(x) + margin) // U + 1):
                if rows[j][i]:
                    hull = H(
                        (a - i * U - u, b - j * U - t)
                        for a, b in p
                        for u in (0, U)
                        for t in (0, U)
                    )
                    require(
                        P["separated"](hull, margin), "insufficient sample separation"
                    )
    return 1


def leaves(v, g, i, l=0, d=0):
    if P["interval"](v, "long", g, Counter()):
        kind = "clear"
    elif within(v, 90000):
        kind = "strict"
    elif d == T["max_depth"]:
        kind = "uncertain"
    else:
        a, b = P["halves"](v)
        yield from leaves(a, g, i, l * 2, d + 1)
        yield from leaves(b, g, i, l * 2 + 1, d + 1)
        return
    yield (i, Q(l, 1 << d), Q(l + 1, 1 << d), kind)


def run(o, raw, points):
    doc, groups, nav, full = S["census"](o, raw, points)
    uid = T["case"]
    spec = doc["tasks"][uid]
    info = next(r for r in groups[spec["grid"]] if r["uid"] == uid)
    g = S["grid_data"](raw, doc, spec["grid"], nav)
    x, y = T["corner"]
    require(
        spec["name"] == "long"
        and g[1] == U
        and not g[4]
        and not any(g[-1])
        and g[0][y][x],
        "world",
    )
    store = json.loads(
        gzip.decompress((o / "portable/capsule_start.json.gz").read_bytes())
    )
    q, t, c, _ = BEFORE["bind"](g, info, spec, store["initial"][uid])
    pts = [(round(Q(a) * U), round(Q(b) * U)) for a, b in BEFORE["edges"](g, q)]
    require(len(pts) == 108, "point list")
    cum = Q(0)
    stats = Counter()
    cert = []
    for i, (z, dt) in enumerate(zip(c, t)):
        ctrl = BEFORE["parts"](z, dt)[0]
        require(point_set(ctrl, pts, stats) == 1, "point time coverage")
        require(sample(ctrl, g, stats) == 128, "sample count")
        if i == T["segment"]:
            f = Q(*T["fraction"])
            p = ctrl
            while len(p) > 1:
                p = [
                    tuple(x * (1 - f) + y * f for x, y in zip(a, b))
                    for a, b in zip(p, p[1:])
                ]
            require(within(p, T["witness_ceiling_um"]), "witness")
            stats["witness_s"] = float(cum + f * Q(dt))
        for _, a, b, status in leaves(ctrl, g, i):
            left, right = cum + a * Q(dt), cum + b * Q(dt)
            require((not cert and left == 0) or (cert and cert[-1][1] == left), "gap")
            cert.append((left, right, status))
        cum += Q(dt)
    require(cum == cert[-1][1] and stats["witness_s"] > 0, "stage count")
    widths = {
        kind: sum((b - a for a, b, s in cert if s == kind), Q(0))
        for kind in ["strict", "uncertain", "clear"]
    }
    require(sum(widths.values()) == cum and widths["strict"] > 0, "partition")
    out = o / "portable" / "alias_edge"
    data = [
        dict(left=str(a), right=str(b), t0=float(a), t1=float(b), state=s)
        for a, b, s in cert
    ]
    S["writefile"](out / "checks.csv", data)
    spec = dict(
        settings=T,
        points=len(pts),
        leaves=len(cert),
        segments=len(c),
        source=doc["source"],
        checker=S["digest"](PATH.read_bytes()),
        clock=float(cum),
        **stats,
        violation_lower_ns=math.floor(widths["strict"] * 10**9),
        violation_upper_ns=math.ceil((widths["strict"] + widths["uncertain"]) * 10**9)
    )
    (out / "summary.json").write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    print({k: v for k, v in spec.items() if k != "settings"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/mf11"))
    p.add_argument("--raw", type=Path, default=Path("results/mf10/raw"))
    p.add_argument("--table", type=Path, default=Path("results/mf10/points.csv"))
    a = p.parse_args()
    run(a.root, a.raw, a.table)
