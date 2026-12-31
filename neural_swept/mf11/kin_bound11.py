"""An optimistic portal-length lower bound for a fixed-time local window.

This module cannot grant success. Any verified plan must be consistent with
the necessary conditions. No precomputed result enters a planner.
"""

from fractions import Fraction as F
from scipy.sparse.csgraph import dijkstra
from turn_bound11 import possible
from atlas11 import Atlas, neighborhood
from protocol import *
from scipy.sparse import csr_matrix


def quadrature():
    # Projection onto 9 moment equations. Small exact arithmetic, one time only.
    x = [F(i, 32) for i in range(-32, 33)]
    a = [
        [sum(v ** (i + j) for v in x) for j in range(9)] + [F((i + 1) % 2, i + 1)]
        for i in range(9)
    ]
    for i in range(9):
        a[i] = [v / a[i][i] for v in a[i]]
        for j in range(9):
            if j != i:
                a[j] = [v - a[j][i] * w for v, w in zip(a[j], a[i])]
    w = [sum(a[j][-1] * v**j for j in range(9)) for v in x]
    assert min(w) > 0
    for j in range(9):
        assert sum(k * t**j for k, t in zip(w, x)) == F((j + 1) % 2, j + 1)
    return w


def position(A, words, pose):
    p = pose[:2] + old.rot(pose[2]) @ A.marker
    y, x = np.floor(p[::-1] * A.f).astype(int)
    k = int(np.rint(pose[2] * A.k / (2 * np.pi))) % A.k
    i, j = y // A.f, x // A.f
    code = A.pattern(words[i, j])[y % A.f, x % A.f, k]
    assert code > 0
    return (i, j, int(code))


def rectangular_norm(x):
    # x_i = [lower x, lower y, upper x, upper y].
    e = x[:, :2, None] - x[:, 2:].T
    dx = np.maximum(0, np.maximum(e, e.transpose(2, 1, 0)))
    return np.maximum(np.hypot(dx[:, 0, :], dx[:, 1, :]) - 2.0e-7, 0.0)


def gluing(A, d, u, v, k):
    # At a tile crossing, both adjacent voxels have to remain possible.
    # Return a rectangle enclosing each *position origin*, not a marker.
    L = A.ports[u][2 + 2 * d]
    R = A.ports[v][1 + 2 * d]
    y, w = np.nonzero((L != 0) & (R != 0))
    if not len(w):
        return []
    alpha = w * 2 * np.pi / A.k
    shift = -(old.rot(alpha) @ A.marker)
    e = 2 * np.linalg.norm(A.marker) * np.sin(np.pi / (2 * A.k)) + 1e-6
    m = np.full((len(w), 2), 1.0)
    m[:, d] = y / A.f
    # d=0 gives a horizontal face with a variable x.
    lo = m + shift - e
    hi = m + shift + e
    hi[:, d] += 1.0 / A.f
    ids = np.stack((L[y, w], R[y, w], y * k // A.f), 1)
    groups, out = np.unique(ids, axis=0, return_inverse=True)
    out = out.ravel()
    b, c = np.full((len(groups), 2), np.inf), np.full((len(groups), 2), -np.inf)
    np.minimum.at(b, out, lo)
    np.maximum.at(c, out, hi)
    return [(a, z, p) for (a, z, _), p in zip(groups, np.column_stack([b, c]))]


def relaxed(A, g, ep, T, degree, cache, directed=True, trace=None, analyse=None):
    assert g.r == 1.0 and not g.discs and np.all(g.origin == 0)
    # The allowance includes the numerical gate for the 65-node speed test.
    vmax = 1.25 * (1 + 1e-6) + 1.0e-6
    region, _ = possible(g, A.marker, ep, T, vmax)
    words = neighborhood(g.a)
    for u in np.unique(words[region]):
        if u not in A.ports:
            A.pattern(u)
    components = collections.defaultdict(list)
    boxes = [np.r_[p[:2], p[:2]] for p in ep]
    for n, p in enumerate(ep):
        components[position(A, words, p)].append(n)
    for y, x in zip(*np.nonzero(region)):
        u = words[y, x]
        for d, (i, j) in enumerate(((y + 1, x), (y, x + 1))):
            if i >= g.a.shape[0] or j >= g.a.shape[1] or not region[i, j]:
                continue
            v = words[i, j]
            k = (d, u, v, degree)
            if k not in cache:
                cache[k] = gluing(A, *k)
            for a, b, p in cache[k]:
                components[y, x, a].append(len(boxes))
                components[i, j, b].append(len(boxes))
                boxes.append(p + np.array([x, y, x, y]))
    # Cooperatively dropping travel *within* a portal can only lower length.
    # Two different faces of the same cell never belong to the same pair
    # of cells. Multiple links between only the same portals need special
    # handling: duplicate directed edges must be minimized, never summed.
    z = np.array(boxes)
    if directed:
        return directed_length(z, components, trace, analyse)
    starts = []
    ends = []
    weights = []
    for q in components.values():
        if len(q) < 2:
            continue
        ii = np.array(q)
        i, j = np.triu_indices(len(q), 1)
        starts.append(ii[i])
        ends.append(ii[j])
        weights.append(rectangular_norm(z[ii])[i, j])
    if not starts:
        return 0.0, 0, 0
    lhs, rhs, cost = map(np.concatenate, (starts, ends, weights))
    c = np.minimum(lhs, rhs) * len(z) + np.maximum(lhs, rhs)
    ix = np.argsort(c)
    first = np.where(np.r_[True, np.diff(c[ix]) != 0])[0]
    w = np.minimum.reduceat(cost[ix], first)
    idx = c[ix[first]]
    graph = csr_matrix((w, (idx // len(z), idx % len(z))), shape=(len(z), len(z)))
    length = dijkstra(graph, indices=0, directed=False)[1]
    return float(length), len(z), len(w)


def directed_length(z, components, trace=None, analyse=None):
    # A real route induces a walk through the cell components. Erase
    # loops between visits to the same component. Each remaining pair
    # of crossings costs at least the Euclidean distance between its
    # two boxes, even if some physical length was inside a removed loop.
    # We may therefore forbid u -> v -> u. In the undirected relaxation
    # it cost zero to slide across an entire subdivided face by bouncing
    # between a pair of cells. Every state has a specific arrival side now.
    arr = np.empty((2, len(z)), int)
    arr.fill(-1)
    for i, boxes in enumerate(components.values()):
        for j in boxes:
            arr[int(arr[0, j] >= 0), j] = i
    assert (arr[:, 2:] >= 0).all()
    # Arrive from a special source and exit directly to sink.
    arr[1, 0] = -2
    a = []
    b = []
    w = []
    count = len(z)
    for comp, boxes in enumerate(components.values()):
        if len(boxes) < 2:
            continue
        ids = np.array(boxes)
        other = arr[0, ids] + arr[1, ids] - comp
        enters = ids + count * (arr[0, ids] != comp)
        leaves = (enters + count) % (2 * count)
        i, j = np.nonzero((other[:, None] != other) & (ids[:, None] != 1) & (ids != 0))
        if not len(i):
            continue
        a.append(enters[i])
        b.append(leaves[j])
        w.append(rectangular_norm(z[ids])[i, j])
    if not a:
        return np.inf, 2 * count, 0
    x, y, v = map(np.concatenate, (a, b, w))
    graph = csr_matrix((v, (x, y)), shape=(2 * count, 2 * count))
    assert graph.nnz == len(v)
    dist, pred = dijkstra(graph, indices=0, directed=True, return_predecessors=True)
    if analyse is not None:
        analyse(z, arr, components, graph, dist, pred)
    if trace is not None and np.isfinite(dist[1 + count]):
        i = 1 + count
        while i >= 0:
            trace.append(z[i % count])
            i = pred[i]
        trace.reverse()
    return dist[1 + count], 2 * count, len(v)


def main(f=24, k=128, directed=1):
    q = quadrature()
    path = OUT / "speed_moments.csv"
    write(
        path,
        [
            dict(i=i, numerator=w.numerator, denominator=w.denominator)
            for i, w in enumerate(q)
        ],
    )
    unknown = {r["uid"]: r for r in read(OUT / "within_summary.csv")}
    rows = []
    for name in sorted({r["name"] for r in unknown.values()}):
        bank = {}
        atlas = Atlas(name, f, k)
        for job in old.spec():
            if job[2] != name or not any(
                uid.startswith(f"{job[0]}.{job[1]}.") for uid in unknown
            ):
                continue
            g, tasks = load(job)
            for m, sc in tasks:
                uid = key(m)
                if uid not in unknown:
                    continue
                t = sc[2]
                q0 = sc[1][[0, -1]]
                T = t.sum()
                # PVA contours are continuous. Allow extra guard on length.
                maximum = T * (1.25 * (1 + 1.0e-6) + 1.0e-6)
                for degree in [1, 6]:
                    tic = time.perf_counter()
                    length, n, e = relaxed(atlas, g, q0, T, degree, bank, directed)
                    incompatible = bool(length > maximum + 1.0e-5)
                    assert not (incompatible and unknown[uid]["original"] == "1")
                    row = dict(
                        uid=uid,
                        name=name,
                        map=job[1],
                        phase=f,
                        yaw=k,
                        bins=degree,
                        nodes=n,
                        edges=e,
                        lower=length,
                        upper=maximum,
                        incompatible=int(incompatible),
                        ms=1000 * (time.perf_counter() - tic),
                    )
                    rows.append(row)
                    print(
                        uid,
                        degree,
                        round(length, 2),
                        round(maximum, 2),
                        incompatible,
                        flush=True,
                    )
    assert len(rows) == 2 * len(unknown)
    stem = "kin_bound" if directed else "kin_loose"
    write(OUT / f"{stem}_{f}_{k}.csv", rows)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
