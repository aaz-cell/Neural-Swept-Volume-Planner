"""Fixed-time obstruction by integer portal potentials. Analysis only."""

from outer_int11 import *
from atlas11 import neighborhood
import math
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from kin_bound11 import quadrature
from fractions import Fraction
from protocol import load

# One tick = 1/2^18 m. All portal boxes rounded out, costs rounded down.
S = 2**18


def enclose(p):
    u = arr(p[:2]) * S
    assert abs(u).max() < 2**30
    return np.r_[np.floor(u), np.ceil(u)].astype(np.int64)


def floor_norm(v):
    assert abs(v).max(initial=0) < 2**30
    square = (v * v).sum(axis=-1)
    d = np.sqrt(square).astype(np.int64)
    # Directed correction with exact products even at a rounded square root.
    d -= d * d > square
    assert np.all(d * d <= square) and np.all((d + 1) * (d + 1) > square)
    return d


def metric(bounds):
    b, c = bounds[:, :2], bounds[:, 2:]
    d = b[:, None, :] - c[None, :, :]
    return floor_norm(np.maximum(0, np.maximum(d, d.transpose(1, 0, 2))))


def portals(A, axis, u, v, bins):
    left = A.ports[u][2 + 2 * axis]
    right = A.ports[v][1 + 2 * axis]
    h, w = np.nonzero((left > 0) & (right > 0))
    if not len(h):
        return []
    # Allow *every* marker angle in each crossing.
    rad = math.ceil(sum(abs(Fraction(x)) for x in A.marker) * S)
    boxes = np.full((len(h), 4), S, np.int64)
    boxes[:, axis] = h * S // A.f
    boxes[:, axis + 2] = ((h + 1) * S + A.f - 1) // A.f
    boxes[:, :2] -= rad + 1
    boxes[:, 2:] += rad + 1
    code = np.c_[left[h, w], right[h, w], h * bins // A.f]
    groups, ix = np.unique(code, axis=0, return_inverse=True)
    ix = ix.ravel()
    lo = np.full((len(groups), 2), 2 * S, np.int64)
    hi = -lo
    np.minimum.at(lo, ix, boxes[:, :2])
    np.maximum.at(hi, ix, boxes[:, 2:])
    return [(int(a), int(b), box) for (a, b, h), box in zip(groups, np.c_[lo, hi])]


def graph(A, g, ep, T, bins):
    assert not g.discs and g.r == 1.0 and np.all(g.origin == 0)
    assert max(g.a.shape) <= 1024
    # Include more than the maximal published velocity allowance. An extra
    # centimetre and enlarged marker extent protect this retrospective bound.
    cap = math.ceil((T * Fraction(125001, 100000) + Fraction(1, 100)) * S)
    allowance = cap + math.ceil(
        (2 * sum(abs(Fraction(x)) for x in A.marker) + Fraction(1415, 1000)) * S
    )
    yy, xx = np.nonzero(~g.a)
    centres = np.c_[xx, yy] * S + S // 2
    boxes = [enclose(q) for q in ep]
    lower = sum(
        floor_norm(np.maximum(0, np.maximum(b[:2] - centres, centres - b[2:])))
        for b in boxes
    )
    region = np.zeros_like(g.a)
    region[yy[lower <= allowance], xx[lower <= allowance]] = True
    words = neighborhood(g.a)
    for u in np.unique(words[region]):
        if u not in A.ports:
            A.pattern(u)
    components = collections.defaultdict(list)
    for i, p in enumerate(ep):
        yy, xx, a = A.validate_index(p)
        y, x = yy // A.f, xx // A.f
        assert region[y, x]
        z = int(A.pattern(words[y, x])[yy % A.f, xx % A.f, a])
        assert z > 0
        components[y, x, z].append(i)
    table = {}
    for y, x in zip(*np.nonzero(region)):
        for ax, (r, t) in enumerate([(y + 1, x), (y, x + 1)]):
            if r >= g.a.shape[0] or t >= g.a.shape[1] or not region[r, t]:
                continue
            k = ax, int(words[y, x]), int(words[r, t]), bins
            if k not in table:
                table[k] = portals(A, *k)
            for m, n, b in table[k]:
                components[y, x, m].append(len(boxes))
                components[r, t, n].append(len(boxes))
                boxes.append(b + np.array([x, y, x, y]) * S)
    # Each portal has separate directed states for its two incident
    # components. A shortest simple component sequence never needs an
    # immediate return to the previous component.
    boxes = np.asarray(boxes)
    p = len(boxes)
    ends = np.full((p, 2), -1, np.int64)
    for side, ids in enumerate(components.values()):
        for a in ids:
            j = int(ends[a, 0] >= 0)
            assert ends[a, j] < 0
            ends[a, j] = side
    ends[1, 1] = -2
    assert (ends[2:] >= 0).all()
    chunks = []
    for side, ids in enumerate(components.values()):
        if len(ids) < 2:
            continue
        ids = np.asarray(ids)
        other = ends[ids].sum(axis=1) - side
        a, b = np.nonzero(
            (other[:, None] != other[None, :])
            & (ids[:, None] != 1)
            & (ids[None, :] != 0)
        )
        if not len(a):
            continue
        first = (ends[ids, 0] != side).astype(int)
        chunks.append(
            np.c_[
                2 * ids[a] + first[a],
                2 * ids[b] + 1 - first[b],
                metric(boxes[ids])[a, b],
            ]
        )
    u, v, w = np.vstack(chunks).T
    return cap, boxes, ends, u, v, w


def prove(g, sc, A, bins):
    n, z, d, u, v, w = graph(A, g, sc[1][[0, -1]], sum(map(Fraction, sc[2])), bins)
    # Dijkstra generates a certificate. Verification uses integer inequalities only.
    G = csr_matrix((w, (u, v)), shape=(2 * len(z),) * 2)
    assert G.nnz == len(w)
    dists = dijkstra(G, directed=True, indices=0)
    cap = max(int(dists[3]) if np.isfinite(dists[3]) else 0, n + 1)
    y = np.minimum(cap, dists).astype(np.int64)
    assert y[0] == 0 and np.all(y[v] <= y[u] + w)
    result = dict(
        cap=n,
        lower=int(y[3]),
        excluded=int(y[3] > n),
        connected=int(np.isfinite(dists[3])),
        metric_min=y[3] / S,
        metric_limit=n / S,
        nodes=len(y),
        edges=len(v),
        unit=S,
    )
    return result, dict(z=z, incidence=d, u=u, v=v, w=w, potential=y, cap=n)


def run():
    pin()
    assert min(quadrature()) > 0
    target = {r["uid"]: r["outcome"] for r in read(OUT / "closure.csv")}
    focus = {r["uid"] for r in read(OUT / "within_summary.csv")}
    ref = {k for k, v in target.items() if v == "duration"}
    candidates = [
        j for j in old.spec() if any(t.startswith(f"{j[0]}.{j[1]}.") for t in focus)
    ]
    rows = []
    saved = {}
    for j in candidates:
        g, items = load(j)
        for m, sc in items:
            uid = key(m)
            if uid not in focus:
                continue
            if sc[0] not in saved:
                saved[sc[0]] = IntegerCover(sc[0], 24, 128)
            A = saved[sc[0]]
            tic = time.perf_counter()
            r, record = prove(g, sc, A, 6)
            r.update(uid=uid, shape=sc[0], seconds=time.perf_counter() - tic)
            rows.append(r)
            if r["excluded"]:
                fp = io.BytesIO()
                np.savez_compressed(fp, **record)
                atomic(OUT / "exclusions" / (uid + ".npz"), fp.getvalue())
            print(uid, r["metric_min"], r["metric_limit"], r["excluded"], flush=True)
    write(OUT / "exclusion_times.csv", rows)
    assert {r["uid"] for r in rows} == focus
    assert {r["uid"] for r in rows if r["excluded"]} == ref


if __name__ == "__main__":
    run()
