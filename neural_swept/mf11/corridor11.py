"""Offline only. Necessary translational gates under a finite duration.
Every admissible ordered crossing path induces a loop-erased path in the
relaxed graph. Each of its vertices must be reachable from source and sink
in the length budget. A dominator of that subgraph (also after contracting
all visits to a directed gate) is compulsory. The contraction may add spurious
routes, so missing a dominator is harmless. Only use gates that dominate.
"""

from fiber11 import CutAtlas, relaxed, OUT, write, load, old, key, read, np
from scipy.sparse.csgraph import dijkstra
import networkx as nx
import sys


def shrink(box, src, sink, pair, length, n, reverse):
    valid = length + reverse <= n
    r = np.flatnonzero(valid)
    nodes, idx = np.unique(pair[r], axis=0, return_inverse=True)
    q = idx.ravel()
    label = np.full(len(length), -1)
    label[r] = q
    lo = np.full((len(nodes), 2), np.inf)
    hi = -lo
    np.minimum.at(lo, q, box[r % len(box), :2])
    np.maximum.at(hi, q, box[r % len(box), 2:])
    return nodes, label, np.c_[lo, hi]


def gate_chain(z, arr, components, graph, dist, pred, budget):
    n = len(z)
    back = dijkstra(graph.T.tocsr(), indices=n + 1, directed=True)
    if dist[n + 1] > budget:
        return None
    pair = np.vstack([arr.T[:, ::-1], arr.T])
    nodes, idx, box = shrink(z, 0, n + 1, pair, dist, budget, back)
    h = graph.tocoo()
    include = dist[h.row] + h.data + back[h.col] <= budget
    a, b = idx[h.row[include]], idx[h.col[include]]
    assert a.min() >= 0 and b.min() >= 0
    graph1 = nx.DiGraph(np.unique(np.c_[a, b], axis=0).tolist())
    gates = nx.immediate_dominators(graph1, int(idx[0]))
    seq = [int(idx[n + 1])]
    while seq[-1] != idx[0]:
        seq.append(gates[seq[-1]])
    seq = seq[::-1]
    mapping = list(components) + [(-1, -1, -1), (-1, -1, -1)]
    print(
        "lower",
        dist[n + 1],
        "possible",
        int(include.sum()),
        "doors",
        len(nodes),
        "compulsory",
        len(seq),
    )
    return [
        dict(
            order=i,
            depart="|".join(map(str, mapping[nodes[j, 0]])),
            arrive="|".join(map(str, mapping[nodes[j, 1]])),
            x=box[j, 0],
            y=box[j, 1],
            xhi=box[j, 2],
            yhi=box[j, 3],
        )
        for i, j in enumerate(seq)
    ]


def run(f=48, k=256, parts=16):
    selected = {
        r["uid"]
        for r in read(OUT / "within_summary.csv")
        if r["original"] == "0" and r["name"] == "U"
    }
    proved = {r["uid"] for r in read(OUT / "overlap.csv") if r["status"] == "proved"}
    # Use only the gap between feasible witnesses and external obstructions.
    blocked = {
        r["uid"] for r in read(OUT / "kin_bound_48_256.csv") if r["incompatible"] == "1"
    }
    tasks = selected - (proved | blocked)
    atlas = CutAtlas("U", f, k)
    cache = {}
    report = []
    for job in old.spec():
        if not any(uid.startswith(f"{job[0]}.{job[1]}.") for uid in tasks):
            continue
        g, data = load(job)
        for m, s in data:
            uid = key(m)
            if uid not in tasks:
                continue
            ep = s[1][[0, -1]]
            T = s[2].sum()

            def collect(*args):
                rows = gate_chain(*args, float(T) * 1.250003 + 0.001)
                if rows:
                    report.extend(dict(r, uid=uid, duration=T) for r in rows)

            relaxed(atlas, g, ep, T, parts, cache, analyse=collect)
    write(OUT / f"gates_{f}_{k}_{parts}.csv", report)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
