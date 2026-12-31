"""Necessary open paths under a fixed duration, not a decision procedure.

An interior marker may use only cells where its centre-distance sum to both
endpoints can be at most vmax*T. We check the connected component of a
conservative spatial cover, with and without forgetting one full turn in yaw.
All terms enlarge the optimistic set. They may only support negative results.
"""

from atlas11 import *
from residual11 import negative


def possible(g, body_marker, ep, T, vmax=1.25):
    # A marker at p+R(theta)v lies within |v| of p at every time.
    # The centre may be at most half a cell diagonal from the cell centre.
    # Extra guard is measured in metres. No assumption on angular speed.
    R = float(np.linalg.norm(body_marker))
    cap = vmax * T + 2 * R + np.sqrt(2) * g.r + 1e-6
    y, x = np.nonzero(~g.a)
    centres = g.world(np.column_stack((y, x)))
    norms = np.linalg.norm(centres[:, None, :] - ep[None, :, :2], axis=2).sum(1)
    reach = np.zeros(g.a.shape, bool)
    reach[y[norms <= cap], x[norms <= cap]] = True
    return reach, cap


def solve(A, g, ep, T):
    # Lift yaw along the graph paths in the universal covering space.
    # Spatial pruning must not turn pruned cells into *new obstacles*.
    # Keep the masks of the original physical map when assembling graph.
    subset, bound = possible(g, A.marker, ep, T)
    words = neighborhood(g.a)
    H, W = g.a.shape
    labels = {}
    key = {}
    nodes = 0
    for y, x in zip(*np.nonzero(subset)):
        m = int(words[y, x])
        labels[(y, x)] = (nodes, m)
        if m not in key:
            b, n = label((A.masks & m) == 0)
            u = b[:, :, 0].ravel()
            v = b[:, :, -1].ravel()
            ix = (u > 0) & (v > 0)
            ww = [
                (int(w // (n + 1)) - 1, int(w % (n + 1)) - 1, 1)
                for w in np.unique(v[ix].astype("int64") * (n + 1) + u[ix])
            ]
            key[m] = (
                n,
                [b[0].copy(), b[-1].copy(), b[:, 0].copy(), b[:, -1].copy()],
                ww,
            )
        nodes += key[m][0]
    assert nodes > 0
    graph = [[] for i in range(nodes)]

    def connect(i, j, w):
        graph[i].append((j, w))
        graph[j].append((i, -w))

    pair = {}
    for (y, x), (offset, m) in labels.items():
        for i, j, u in key[m][2]:
            connect(i + offset, j + offset, u)
        for ax, dest in enumerate(((y + 1, x), (y, x + 1))):
            if dest not in labels:
                continue
            offset2, m2 = labels[dest]
            triple = ax, m, m2
            if triple not in pair:
                a, b = key[m][1][2 * ax + 1], key[m2][1][2 * ax]
                valid = (a > 0) & (b > 0)
                stride = 1 + key[m2][0]
                pair[triple] = [
                    (int(w // stride) - 1, int(w % stride) - 1)
                    for w in np.unique(a[valid].astype("int64") * stride + b[valid])
                ]
            for i, j in pair[triple]:
                connect(offset + i, offset2 + j, 0)

    def locate(q):
        pos = g.local((q[:2] + old.rot(q[2]) @ A.marker)[None, :])[0] / g.r
        i, j = np.floor(pos[::-1] * A.f).astype(int)
        bin0 = int(np.rint((q[2] - g.origin[2]) * A.k / (2 * np.pi)))
        off, m = labels[i // A.f, j // A.f]
        b, _ = label((A.masks & m) == 0)
        c = b[i % A.f, j % A.f, bin0 % A.k]
        assert c > 0
        return off + c - 1, bin0 // A.k

    u, a = locate(ep[0])
    v, b = locate(ep[1])
    # An integer-valued potential on a spanning tree, with all winding
    # increments reduced modulo the gcd of cycles in the start component.
    lifts = {u: a}
    todo = [u]
    gcd = 0
    import math

    while todo:
        i = todo.pop()
        for j, w in graph[i]:
            q = lifts[i] + w
            if j not in lifts:
                lifts[j] = q
                todo.append(j)
            else:
                gcd = math.gcd(gcd, q - lifts[j])
    winding = int(
        v in lifts and (lifts[v] != b if gcd == 0 else (lifts[v] - b) % gcd != 0)
    )
    return dict(
        phase=A.f,
        angles=A.k,
        nodes=nodes,
        tiles=len(labels),
        patterns=len(key),
        visited=len(lifts),
        length_upper=T * 1.25,
        bound=bound,
        blocked=int(v not in lifts),
        gcd=gcd,
        winding=winding,
        error=(lifts[v] - b) if v in lifts else None,
    )


def sample(tag, f, k):
    rows = []
    neg = negative()
    rest = {
        r["uid"]
        for r in read(OUT / (tag + ".csv"))
        if r["method"] == "screen" and not int(r["success"]) and r["uid"] not in neg
    }
    for name in sorted(
        {x["name"] for x in read(OUT / "frozen.csv") if x["uid"] in rest}
    ):
        A = Atlas(name, f, k)
        for j in old.spec():
            if (
                j[2] != name
                or not any(x.startswith(f"{j[0]}.{j[1]}.") for x in rest)
                or j[0] == "barn"
            ):
                continue
            g, records = load(j)
            for m, sc in records:
                v = key(m)
                if v not in rest:
                    continue
                print(v, flush=True)
                r = solve(A, g, sc[1][[0, -1]], sc[2].sum())
                print(r, flush=True)
                rows.append(dict(uid=v, dataset=j[0], map=j[1], name=name, **r))
    write(OUT / f"turn_{tag}_{f}_{k}.csv", rows)


if __name__ == "__main__":
    sample(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
