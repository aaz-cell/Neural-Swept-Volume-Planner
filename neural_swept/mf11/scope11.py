"""Standalone checks for endpoint, identity and winding statements, under python3 -I."""

from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path
import argparse, ast, csv, gzip, json, math, runpy, struct, zipfile

HERE = Path(__file__).resolve().parent
POS = runpy.run_path(str(HERE / "verify_capsule11.py"))
NAV = runpy.run_path(str(HERE / "barrier11.py"))
SPEC = json.loads((HERE / "scope11.json").read_text())
require, digest, U = map(POS.__getitem__, ["require", "digest", "U"])
orient = POS["maths"]["one"]["orient"]
hull = POS["maths"]["hull"]
B = POS["LOCK"]["bodies"]
# Conservative witness threshold. Allows the endpoint tolerance (L2 < 0.15
# micrometres, < 0.11 micrometres extra for yaw), fixed-point and trig errors.
CLEAR = POS["SAFETY"] - U // 10**6
SHAPES = ["circle", "rect", "long", "L", "U", "asym", "hook"]


def index(k, n):
    # Reproduce MF10's linspace(...,dtype=int) endpoint inclusion and IEEE step.
    require(n >= k > 1, "insufficient choices")
    step = (n - 1) / (k - 1)
    return [math.floor(j * step) for j in range(k - 1)] + [n - 1]


def rc(field):
    i, j = map(int, field.strip("[]").replace(",", " ").split())
    return (i, j)


def point(ij, grid):
    y, x = ij
    rows, pitch, w, h, discs, origin = grid
    require(0 <= x < len(rows[0]) and 0 <= y < len(rows), "point out of raster")
    return [
        (x + 0.5) * (pitch / U) + float(origin[0]),
        (y + 0.5) * (pitch / U) + float(origin[1]),
        math.pi / 2 if discs else 0.0,
    ]


def endpoints(t, grid):
    return [point(rc(t[k]), grid) for k in ("src", "dst")]


def barn_pair(f, i):
    b = f.read(f"BARN_dataset/path_files/path_{i}.npy")
    require(b[:8] == b"\x93NUMPY\x01\x00", "npy format")
    a = 10 + int.from_bytes(b[8:10], "little")
    h = ast.literal_eval(b[10:a].decode("ascii"))
    n, d = h["shape"]
    require(
        h["descr"] == "<i8"
        and not h["fortran_order"]
        and d == 2
        and len(b) == a + 16 * n
        and n >= 2,
        "bad path",
    )
    return [
        (y + 34, x)
        for x, y in [struct.unpack_from("<qq", b, j) for j in (a, len(b) - 16)]
    ]


def raw_tasks(raw, points):
    # Independent of the stored front-end decision and of all optimiser results.
    grids = {}
    with zipfile.ZipFile(raw / "BARN_dataset.zip") as z:
        for i in range(300):
            grids["barn/" + str(i)] = ("jackal", {i: barn_pair(z, i)})
    for d in ["room", "maze", "random", "street"]:
        file = raw / (d + "-scen.zip")
        require(
            digest(file.read_bytes()) == SPEC["scenario_hash"][file.name],
            "source " + file.name,
        )
        with zipfile.ZipFile(raw / (d + "-map.zip")) as z, zipfile.ZipFile(
            file
        ) as scen:
            names = sorted(
                r
                for r in z.namelist()
                if r.endswith(".map") and (d != "street" or "_256." in r)
            )
            for k, j in enumerate(index(5 if d == "street" else 10, len(names))):
                f = names[j]
                _, h, w = z.read(f).splitlines()[:3]
                H, W = int(h.split()[1]), int(w.split()[1])
                lines = [
                    r.split()
                    for r in scen.read(f + ".scen").decode().splitlines()[1:]
                    if r.strip()
                ]
                tasks = {}
                for number in index(100, len(lines)):
                    s = lines[number]
                    require(
                        s[1] == f and (int(s[2]), int(s[3])) == (W, H),
                        "scenario identity",
                    )
                    x, y, u, v = map(int, s[4:8])
                    tasks[number] = [(H - 1 - y, x), (H - 1 - v, u)]
                grids[d + "/" + f] = (SHAPES[k % len(SHAPES)], tasks)
    filled, pairs = NAV["tasks"](raw, points)
    grids["nav/0"] = ("circle", {n: [(y, x), (v, u)] for n, (x, y), (u, v) in pairs})
    require(
        len(grids) == 336 and sum(len(x[1]) for x in grids.values()) == SPEC["pairs"],
        "map identities",
    )
    return grids, (filled, pairs)


def grid_data(raw, d, g, nav):
    spec = d["grids"].get(g)
    if g == "nav/0":
        xy = nav[0]
        rows = [bytes(int((x, y) in xy) for x in range(384)) for y in range(384)]
        require(
            spec
            == dict(
                pitch=0.05,
                origin=[-10.0, -10.0, 0.0],
                cylinders=False,
                shape=[384, 384],
                occ=digest(b"".join(rows)),
            ),
            "Nav2 metadata",
        )
        return rows, U // 20, 384 * U // 20, 384 * U // 20, False, (-10, -10, 0)
    if spec is None:
        # The only missing maps are entirely direct BARN tasks. Parse XML
        # once to bind the occupancy digest; raster() separately checks units.
        require(g.startswith("barn/"), "missing grid")
        rows = [bytearray(30) for _ in range(70)]
        with zipfile.ZipFile(raw / "BARN_dataset.zip") as z:
            root = POS["ET"].fromstring(
                z.read("BARN_dataset/world_files/world_" + g.split("/")[1] + ".world")
            )
            for m in root.findall("./world/model"):
                if m.attrib["name"] == "ground_plane":
                    continue
                x, y, *_ = map(Q, m.findtext("pose").split())
                rows[math.floor(y * 20 / 3)][math.floor((x + Q(9, 2)) * 20 / 3)] = 1
        spec = dict(
            occ=digest(b"".join(rows)),
            pitch=0.15,
            origin=[-4.5, 0.0, 0.0],
            cylinders=True,
            shape=[70, 30],
        )
    return POS["raster"](raw, g, spec)


def readfile(file):
    with file.open(newline="") as fh:
        return list(csv.DictReader(fh))


def writefile(file, data):
    file.parent.mkdir(exist_ok=True, parents=True)
    with file.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted(set().union(*(r.keys() for r in data))))
        w.writeheader()
        w.writerows(data)


def census(o, raw, points):
    content = gzip.decompress((o / "portable/capsule_full.json.gz").read_bytes())
    doc = json.loads(content)
    POS["validate"](doc, raw, None)
    require(
        doc["scope"] == "full"
        and doc["source"] == digest((o / "frozen.csv").read_bytes()),
        "frozen binding",
    )
    frozen = readfile(o / "frozen.csv")
    entries = readfile(o / "bracket_audit.csv")
    full = {t["uid"]: t for t in entries}
    require(
        len(set(t["uid"] for t in frozen)) == len(frozen) == 3850
        and len(full) == len(entries) == 3295,
        "task cardinalities",
    )
    require(
        {r["uid"] for r in frozen if r["front"] == "repair"} == set(doc["tasks"]),
        "repair set",
    )
    require(
        {r["uid"] for r in frozen if r["front"] != "endpoint"} == set(full), "valid set"
    )
    groups = defaultdict(list)
    for r in frozen:
        groups[r["dataset"] + "/" + r["map"]].append(r)
    base, nav = raw_tasks(raw, points)
    require(groups.keys() == base.keys(), "map set")
    for g, items in groups.items():
        name, pairs = base[g]
        require(len(items) == len(pairs), "tasks per map")
        for t in items:
            uid = t["uid"]
            num = int(t["id"])
            require(
                uid == g.replace("/", ".") + "." + str(num) and t["name"] == name,
                "frozen ids",
            )
            require(
                [rc(t[k]) for k in ("src", "dst")] == pairs[num],
                "unmatched endpoints " + uid,
            )
            if uid in full:
                require(
                    full[uid]["name"] == name and full[uid]["front"] == t["front"],
                    "route row",
                )
            if uid in doc["tasks"]:
                q = doc["tasks"][uid]
                require(
                    q["grid"] == g and q["name"] == name and q["init"] == t["init_sha"],
                    "splice identity",
                )
    return doc, groups, nav, full


@lru_cache(maxsize=256)
def pieces(name, heading):
    c, s, e = orient(Q(heading))
    require(e * U < 1, "trig precision")
    return [
        [(round((x * c - y * s) * U), round((x * s + y * c) * U)) for x, y in part]
        for part in POS["split"](name)
    ]


def nearer(poly, r):
    """Origin inside convex hull, or closer than r to one edge. Integer ticks."""
    require(r > 0 and len(poly) >= 3, "polygon")
    internal = True
    for (x, y), (a, b) in zip(poly, poly[1:] + poly[:1]):
        d = x * b - y * a
        internal &= d >= 0
        dx, dy = a - x, b - y
        s = -(x * dx + y * dy)
        if x * x + y * y < r * r or (
            0 < s < dx * dx + dy * dy and d * d < r * r * (dx * dx + dy * dy)
        ):
            return True
    return internal


def witness(g, name, q):
    rows, r, w, h, discs, o = g
    x, y = [round(U * (Q(t) - v)) for t, v in zip(q[:2], o)]
    for j, p in enumerate(pieces(name, q[2])):
        for a, b in p:
            if min(x + a, y + b, w - x - a, h - y - b) < CLEAR:
                return "wall", j
        # A cylinder is contained in its closed tile. Any strict witness
        # must overlap the rectangle after isotropic expansion by CLEAR.
        xs, ys = zip(*p)
        for i in range(
            max(0, (y + min(ys) - CLEAR) // r),
            min(len(rows), 1 + (y + max(ys) + CLEAR) // r),
        ):
            for k in range(
                max(0, (x + min(xs) - CLEAR) // r),
                min(len(rows[0]), 1 + (x + max(xs) + CLEAR) // r),
            ):
                if not rows[i][k]:
                    continue
                dx = x - k * r
                dy = y - i * r
                if discs:
                    z = hull([(a + dx - r // 2, b + dy - r // 2) for a, b in p])
                else:
                    z = hull(
                        [
                            (a + dx - u, b + dy - v)
                            for a, b in p
                            for u in (0, r)
                            for v in (0, r)
                        ]
                    )
                if nearer(z, CLEAR + (r // 2 if discs else 0)):
                    return i * len(rows[0]) + k, j
    return None


def winding_cells(poses):
    pair = []
    for q in poses:
        xy = []
        for z in q[:2]:
            v = (Q(z) + 10) / NAV["PITCH"] - Q(1, 2)
            require(abs(v - round(v)) < Q(1, 10**9), "nav cell offset")
            xy.append(round(v))
        pair.append(tuple(xy))
    return pair


def selftest():
    unit = [(0, 0), (6, 0), (6, 5), (0, 5)]
    for x, y, r, ok in [
        (0, 0, 1, True),
        (0, -3, 3, False),
        (0, -3, 4, True),
        (-3, -4, 5, False),
        (-3, -4, 6, True),
        (-2, -2, 1, False),
        (1, 2, 1, True),
    ]:
        require(
            nearer([(u - x, v - y) for u, v in unit], r) == ok,
            "edge boundary or vertex distance",
        )
    require(len(pieces("L", 0.0)) == 2 and len(pieces("U", 1.0)) == 3, "decomposition")
    require(index(4, 10) == [0, 3, 6, 9], "linspace identity")


def run(o, raw, points):
    doc, groups, nav, full = census(o, raw, points)
    rings = json.loads((HERE / "rings11.json").read_text())
    require(NAV["SPEC"]["footprint"] == B["circle"], "nav robot")
    route = NAV["verify"](*nav, rings, emit=False)
    first = [
        (
            int(t["id"]),
            *winding_cells([doc["tasks"][t["uid"]][k] for k in ("start", "goal")]),
        )
        for t in groups["nav/0"]
    ]
    window = NAV["verify"](nav[0], first, rings, emit=False)
    rows = []
    for name, items in groups.items():
        g = grid_data(raw, doc, name, nav)
        for t in items:
            uid = t["uid"]
            row = dict(uid=uid, grid=name, body=t["name"], front=t["front"])
            for kind in ["route", "window"]:
                if kind == "window" and t["front"] != "repair":
                    continue
                if kind == "window":
                    task = doc["tasks"][uid]
                    poses = [task[k] for k in ("start", "goal")]
                    flag = task["closure"][0]
                else:
                    poses = endpoints(t, g)
                    flag = full[uid]["certificate"] if uid in full else "fixed_endpoint"
                hit = [witness(g, t["name"], q) for q in poses]
                bad = any(h is not None for h in hit)
                require(
                    bad == (flag == "fixed_endpoint"),
                    ("fixed witness", uid, poses, hit, flag),
                )
                require((flag == "nav_ball") == (name == "nav/0"), "nav scope")
                row[kind] = "fixed" if bad else "pending"
                row[kind + "_src"], row[kind + "_dst"] = [
                    repr(h) if h is not None else "" for h in hit
                ]
                if flag == "nav_ball":
                    w = (route if kind == "route" else window)[int(t["id"])]
                    row[kind] = "chain"
                    row[kind + "_ring"] = str(w)
            rows.append(row)
    stats = {
        s: dict(Counter(r[s] for r in rows if s in r)) for s in ("route", "window")
    }
    require(
        stats["route"]["fixed"] == 555 and stats["window"]["fixed"] == 284,
        "historical count drift",
    )
    folder = o / "portable" / "scope"
    writefile(folder / "checks.csv", rows)
    stats.update(
        raw=len(rows),
        maps=len(groups),
        manifest=doc["source"],
        checker=digest(Path(__file__).read_bytes()),
    )
    (folder / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/mf11"))
    p.add_argument("--raw", type=Path, default=Path("results/mf10/raw"))
    p.add_argument("--table", type=Path, default=Path("results/mf10/points.csv"))
    p.add_argument("--test", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    opt = args()
    selftest()
    if not opt.test:
        run(opt.root, opt.raw, opt.table)
    else:
        print("endpoint checks passed")
