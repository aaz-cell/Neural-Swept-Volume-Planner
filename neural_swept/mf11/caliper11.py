"""Find a closed walk separating endpoint centres mod 2.
Candidate edges are not treated as occupied cells. Their topological
validity for this body is checked separately by caliper_check11.py.
"""

from pathlib import Path
import json, hashlib, sys, time
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, breadth_first_order
from protocol import OUT, write, read, dump, partition
from bonn11 import lock, make_grid, data, grid_hash, shapes

S = json.loads(Path(__file__).with_suffix(".json").read_text())
dest = OUT / "caliper"


def links(a, r, width, inner):
    z = np.pad(a.astype(np.int8), 1, constant_values=1)
    count = z[1:, 1:] + z[1:, :-1] + z[:-1, 1:] + z[:-1, :-1]
    v = np.argwhere((count > 0) & (count < 4))[:, ::-1].astype(np.int32)
    e = (
        cKDTree(v)
        .query_pairs((width + 2 * S["clearance"] - 1.0e-7) / r, output_type="ndarray")
        .astype(np.int32)
    )
    d = v[e[:, 0]] - v[e[:, 1]]
    s = np.sum(d * d, axis=1)
    long = np.where(s * r * r >= (2 * (inner + S["clearance"]) - 1.0e-7) ** 2)[0]
    return v, e, long


def parity(v, q):
    x, y = q[::-1] * 2 + 1
    return v * 2 - [x, y]


def label(v, e, long, reach, ends, r):
    # Cull long links if the endpoint might be crossed during a deformation.
    # A rejected link here is not evidence of feasibility.
    odd = np.zeros(len(e), bool)
    use = np.ones(len(e), bool)
    for q in ends:
        d = parity(v, q)
        flips = np.flatnonzero((d[e[:, 0], 1] > 0) != (d[e[:, 1], 1] > 0))
        c = d[e[flips, 0]]
        b = d[e[flips, 1]]
        sign = c[:, 0] * b[:, 1] - b[:, 0] * c[:, 1]
        odd[flips] ^= (sign != 0) & ((sign > 0) == (b[:, 1] > 0))
        a = d[e[long, 0]]
        u = d[e[long, 1]] - a
        t = np.clip(-np.sum(a * u, axis=1) / np.sum(u * u, axis=1), 0, 1)
        use[long] &= (
            np.linalg.norm(a + t[:, None] * u, axis=1) * r / 2
            > reach + S["clearance"] + 1.0e-6
        )
    return odd, use


def separate(v, e, long, reach, ends, r):
    if not len(e):
        return []
    odd, use = label(v, e, long, reach, ends, r)
    # Seek a cycle with just one ray parity change. It suffices, never
    # a necessary condition. Only output a positive result with a witness.
    link = e[use & ~odd]
    G = csr_matrix((np.ones(len(link), dtype=np.uint8), link.T), shape=(len(v), len(v)))
    _, regions = connected_components(G, directed=False)
    crossing = e[odd & use]
    loop = crossing[regions[crossing[:, 0]] == regions[crossing[:, 1]]]
    if not len(loop):
        return []
    a, b = loop[len(loop) // 2]
    _, prev = breadth_first_order(G, a, directed=False, return_predecessors=True)
    ids = [b]
    while b != a:
        b = int(prev[b])
        if b < 0 or len(ids) > len(v):
            raise RuntimeError("lost connector")
        ids.append(b)
    return v[ids].tolist()


def solve():
    shapes()
    key = S["map"]
    name = S["footprint"]
    h = lock()
    assert h["tasks"] == S["tasks"]
    g = make_grid(key)
    b = partition(name)[0]
    assert (
        h["grids"][key] == grid_hash(g)
        and h["bodies"][name] == hashlib.sha256(b.tobytes()).hexdigest()
    )
    items, pairs = data(key, g, name)
    out = []
    for mode, width in [("disc", 2 * S["inner"]), ("difference", S["diameter"])]:
        v, e, long = links(g.a, g.r, width, S["inner"])
        print(mode, "points", len(v), "pairs", len(e), "bridges", len(long), flush=True)
        for (m, _), (task, _) in zip(items, pairs, strict=True):
            if m["front"] == "endpoint":
                continue
            ck = dest / mode / (m["uid"] + ".json")
            if not ck.exists():
                start = time.perf_counter()
                cycle = separate(v, e, long, S["reach"], task[1:3], g.r)
                dump(
                    ck,
                    dict(
                        uid=m["uid"],
                        mode=mode,
                        cycle=cycle,
                        seconds=time.perf_counter() - start,
                    ),
                )
            rec = json.loads(ck.read_text())
            path = rec.pop("cycle")
            if path:
                print(mode, rec["uid"], len(path), flush=True)
            out.append(dict(**rec, links=len(path)))
    write(OUT / "caliper.csv", out)


if __name__ == "__main__":
    solve()
