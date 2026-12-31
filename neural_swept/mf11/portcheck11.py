"""Independent global travel-distance obstruction (no SciPy, A*, native solver or stored potentials)."""

from fractions import Fraction as Q
from pathlib import Path
from functools import lru_cache
import json, runpy, time, math, heapq, sys

HERE = Path(__file__).resolve().parent
T = json.loads((HERE / "portcheck11.json").read_text())
M = runpy.run_path(str(HERE / "cutset11.py"))
Cover, require, scope = M["Cover"], M["require"], M["scope"]
UNIT = T["ticks"]
METRES = T["ceiling_m"] * UNIT
DIRECTIONS = [(1, 0), (0, 1), (-1, 0), (0, -1)]


def distance(a, b):
    x = max(0, a[0] - b[2], b[0] - a[2])
    y = max(0, a[1] - b[3], b[1] - a[3])
    return math.isqrt(x * x + y * y)


def terminal(p):
    x, y = [UNIT * Q(v) for v in p[:2]]
    return math.floor(x) - 1, math.floor(y) - 1, math.ceil(x) + 1, math.ceil(y) + 1


def portals(atlas, bins):
    # A bin contains f/bins consecutive subcells on a square face. Include
    # every yaw and all possible reference point offsets from the marker.
    f, k = atlas.f, atlas.k
    require(f % bins == 0 and UNIT % bins == 0, "portal grid")
    pad = math.ceil(UNIT * sum(map(abs, atlas.anchor))) + 1
    faces = {}
    for axis in range(2):
        line = sum(1 << (i * f * f) for i in range(k))
        mask = sum(1 << (j * (f if axis == 0 else 1)) for j in range(f // bins)) * line
        faces[axis] = [
            mask << ((f // bins) * i * (f if axis == 0 else 1)) for i in range(bins)
        ]
        require(sum(faces[axis]) == atlas.face[axis], "face coverage")

    @lru_cache(maxsize=65536)
    def template(a, b, dir, comp):
        axis = dir % 2
        low = dir >= 2
        start = atlas.labels(a)[comp]
        arr = []
        for j, v in enumerate(atlas.labels(b)):
            span = (
                (start & (v >> atlas.shift[axis]))
                if low
                else ((start >> atlas.shift[axis]) & v)
            )
            if not span & atlas.face[axis]:
                continue
            edge = 0 if low else UNIT
            for i, mask in enumerate(faces[axis]):
                if not span & mask:
                    continue
                mn = UNIT * i // bins
                mx = mn + UNIT // bins
                x, y, u, v0 = (
                    (edge, mn, edge, mx) if axis == 0 else (mn, edge, mx, edge)
                )
                arr.append((j, x - pad, y - pad, u + pad, v0 + pad))
        return arr

    return template


def graph(words, atlas, poses, bins, max_length):
    """Dijkstra on an implicit directed portal graph.

    Entering a tile component from X and going back to X may be skipped
    because erasing loops on the true path retains an ordered subsequence
    of crossings. No distance estimate can be used as an executable path.
    """
    template = portals(atlas, bins)
    pre, post = map(terminal, poses)
    start, goal = [atlas.locate(words, p) for p in poses]
    origin = (*start, -1, -1, pre)
    queue = [(0, origin)]
    best = {origin: 0}
    pops = 0
    edges = 0
    answer = max_length
    while queue:
        score, state = heapq.heappop(queue)
        if score != best[state]:
            continue
        if score >= answer:
            break
        x, y, c, prev, pc, at = state
        pops += 1
        # Admissible lower bound on the *physical suffix*, even if a
        # contracted portal graph underestimates the cost of that suffix.
        if score + distance(at, post) >= answer:
            continue
        if (x, y, c) == goal:
            answer = min(answer, score + distance(at, post))
            continue
        a = words[y][x]
        ox = x * UNIT
        oy = y * UNIT
        for direction, (dx, dy) in enumerate(DIRECTIONS):
            i, j = x + dx, y + dy
            if i < 0 or j < 0 or i >= len(words[0]) or j >= len(words):
                continue
            b = words[j][i]
            if b is None:
                continue
            for d, u, v, r, t in template(a, b, direction, c):
                if direction == prev and pc == d:
                    continue
                box = (ox + u, oy + v, ox + r, oy + t)
                cost = score + distance(box, at)
                edges += 1
                next_state = i, j, d, direction ^ 2, c, box
                if cost < best.get(next_state, answer) and cost < answer:
                    best[next_state] = cost
                    heapq.heappush(queue, (cost, next_state))
    # Relaxed transitions can move from one end of a portal box to its
    # other end for free.  The independent end-to-end chord bound remains
    # necessary.  Preserve both values even when the chord dominates.
    chord = distance(pre, post)
    physical = max(chord, answer)
    return dict(
        ticks=physical,
        graph_m=answer / UNIT,
        chord_m=chord / UNIT,
        limit=max_length,
        popped=pops,
        states=len(best),
        edges=edges,
        lower_m=physical / UNIT,
    )


def allowance(task):
    t = sum(map(Q, task["times"]))
    require(t > 0 and all(Q(x) > 0 for x in task["times"]), "time")
    return math.ceil(
        UNIT
        * (
            Q(T["max_speed_ceil_per_100000"], 100000) * t
            + Q(T["padding_micrometres"], 10**6)
        )
    )


def test():
    atlas = Cover("L", 8, 64)
    poses = [[1.5, 1.5, 0], [9.5, 1.5, 0]]
    for row, word in enumerate((0, 1)):
        a = [bytes(5) + bytes([word]) + bytes(6) for _ in range(12)]
        z = graph(M["region"](a), atlas, poses, 4, 12 * UNIT)
        require(
            (7.99 < z["lower_m"] <= 8 if not row else z["lower_m"] == 12),
            "known length control",
        )
    open_map = M["region"]([bytes(12) for _ in range(12)])
    loose = graph(open_map, atlas, poses, 4, 12 * UNIT)
    require(
        loose["graph_m"] < loose["chord_m"],
        "a loose portal is not an exact path length",
    )
    require(distance((0, 0, 1, 1), (4, 5, 6, 6)) == 5, "integer rounding")
    require(distance((0, 0, 1, 1), (1, 1, 3, 3)) == 0, "touch")
    require(distance((0, 0, 1, 1), (4, 2, 6, 5)) == 3, "directed tick")
    # A small detour may be missed by a coarse bound, but an explicit
    # checked axis route always bounds the result from above.
    a = [bytes(5) + bytes([int(j < 5)]) + bytes(6) for j in range(12)]
    z = graph(M["region"](a), atlas, poses, 4, 32 * UNIT)
    require(8 < z["lower_m"] <= 18, "wall detour")


def run(o, raw, points):
    doc, groups, nav, full = scope["census"](o, raw, points)
    cases = {uid: t for uid, t in doc["tasks"].items() if t["closure"][0] == "duration"}
    require(len(cases) == 4, "unexpected cohort")
    answers = []
    for name in sorted({t["grid"] for t in cases.values()}):
        raster = scope["grid_data"](raw, doc, name, nav)
        require(raster[1] == scope["U"] and not any(raster[-1]), "unit raster")
        words = M["region"](raster[0])
        body = groups[name][0]["name"]
        atlas = Cover(
            body,
            T["xy_bins"],
            T["heading_bins"],
            T["marker_U"] if body == "U" else [0.0, 0.0],
        )
        for uid, t in doc["tasks"].items():
            if t["grid"] != name or t["closure"][0] not in ("duration", "feasible"):
                continue
            allowed = allowance(t)
            tic = time.perf_counter()
            require(allowed < METRES, "increase analysis cap")
            bound = graph(
                words, atlas, [t["start"], t["goal"]], T["portal_bins"], METRES
            )
            row = dict(
                uid=uid,
                grid=name,
                body=body,
                allowance_m=allowed / UNIT,
                seconds=time.perf_counter() - tic,
                excluded=int(bound["ticks"] > allowed),
                label=t["closure"][0],
                **bound
            )
            require(not row["excluded"] or uid in cases, ("contradiction", row))
            answers.append(row)
            if uid in cases:
                print(row, flush=True)
    folder = o / "portable" / "portals"
    scope["writefile"](folder / "checks.csv", answers)
    result = dict(
        source=doc["source"],
        checker=scope["digest"](Path(__file__).read_bytes()),
        n=len(answers),
        terms=sum(t["edges"] for t in answers),
        excluded=sum(t["excluded"] for t in answers),
    )
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
    require(result["excluded"] == len(cases), "incomplete exclusion")


if __name__ == "__main__":
    a = scope["args"]()
    test()
    if not a.test:
        run(a.root, a.raw, a.table)
    else:
        print("portal controls passed")
