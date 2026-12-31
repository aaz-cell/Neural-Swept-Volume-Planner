"""Independent check of the negative side of the route bracket.

No C++ distances, no Atlas instance or component cache. A half-bin angular
phase, GEOS, a larger adjacency and different ordered cell patterns are used.
The graph intentionally admits contacts at edges and corners. Only different
connected-component labels are evidence.
"""

from protocol import *
from scipy.ndimage import label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from route11 import prepare
import shapely as sh

MODE = os.getenv("MF11_OUTER", "open")
assert MODE in ("open", "wall", "refine")
DIR = [(r, c) for c in [1, 0, -1] for r in [-1, 0, 1] if c or r]


def unify(n, u, v):
    if len(u) == 0:
        return np.arange(n, dtype=np.int64)
    # Explicit graph on components. The values simply denote edges.
    return connected_components(
        coo_matrix((np.ones(len(u), bool), (u, v)), shape=(n, n)), directed=False
    )[1]


def proximity(x, y, dyaw=True):
    # Index 0 traverses the edge, index 1 is yaw (periodic).
    pairs = set()
    for k in [-1, 0, 1]:
        b = (
            np.roll(y, k, axis=1)
            if dyaw
            else np.pad(y, ((0, 0), (1, 1)))[:, 1 + k : 1 + k + y.shape[1]]
        )
        for j in [-1, 0, 1]:
            a = x[max(0, -j) : len(x) - max(0, j)]
            c = b[max(0, j) : len(x) - max(0, -j)]
            keep = (a != 0) & (c != 0)
            if keep.any():
                code = a[keep].astype("int64") * (1 << 32) + c[keep]
                pairs.update(map(int, np.unique(code)))
    return [(v >> 32, v & 0xFFFFFFFF) for v in sorted(pairs)]


def regions(mask):
    labels, n = label(mask, structure=np.ones((3, 3, 3), bool))
    if n <= 1:
        return labels, n
    cross = proximity(labels[:, :, 0], labels[:, :, -1], False)
    if not cross:
        return labels, n
    u, v = zip(*cross)
    rep = unify(n + 1, u, v)
    assert rep[0] == 0
    return rep[labels], int(rep.max())


def voxel_codes(name, f, k):
    b = partition(name)[0]
    mark = np.array([0.0, -0.12 if name == "U" else 0.0])
    assert sh.Polygon(b).contains(sh.Point(mark))
    vertices = b - mark
    # Regular grid phase shifted by half an angular bin from atlas11.
    th = 2 * np.pi * (np.arange(k) + 0.5) / k
    coord = (np.arange(f) + 0.5) / f
    yy, xx = np.meshgrid(coord, coord, indexing="ij")
    center = np.stack([xx, yy], axis=-1)
    grid = np.zeros((f, f, k), np.uint8)
    # Triangle bound; ceil up slightly in case of floating point ties.
    guard = (
        np.hypot(0.5, 0.5) / f
        + np.pi * np.linalg.norm(vertices, axis=1).max() / k
        + 1.0e-6
    )
    assert guard < SAFE
    for i in range(0, k, 12):
        a = th[i : i + 12]
        body = np.stack(
            [
                np.cos(a)[:, None] * vertices[:, 0]
                - np.sin(a)[:, None] * vertices[:, 1],
                np.sin(a)[:, None] * vertices[:, 0]
                + np.cos(a)[:, None] * vertices[:, 1],
            ],
            axis=-1,
        )
        geom = sh.polygons(center[:, :, None, None, :] + body)
        for bit, (dy, dx) in enumerate(DIR):
            d = sh.distance(geom, sh.box(dx, dy, dx + 1, dy + 1))
            grid[:, :, i : i + len(a)] |= ((d + guard) < SAFE).astype(np.uint8) << bit
    return grid, mark, guard


def graph(g, codes, mark, anchors):
    assert not g.discs and g.r == 1.0 and g.origin[2] == 0.0
    f = codes.shape[0]
    k = codes.shape[-1]
    # The open ablation ignores footprint protrusion. The marker still stays inside.
    a = g.a
    h, w = a.shape
    p = np.pad(a, 1, constant_values=(MODE != "open"))
    words = sum(
        (p[1 + i : 1 + i + h, 1 + j : 1 + j + w].astype(int) << j0)
        for j0, (i, j) in enumerate(DIR)
    )
    # Marker's yaw-dependent location in local coordinates.
    loc = {}
    for tag, pose in anchors.items():
        yaw = pose[2]
        mx, my = (
            pose[:2] - g.origin[:2] + mark[1] * np.array([-np.sin(yaw), np.cos(yaw)])
        )
        yy, xx = int(np.floor(my * f)), int(np.floor(mx * f))
        r, c = yy // f, xx // f
        assert 0 <= r < h and 0 <= c < w and not a[r, c]
        pos = (r, c, yy % f, xx % f, int(np.floor(yaw * k / (2 * np.pi))) % k)
        loc.setdefault(words[r, c], []).append((tag, pos))
    size = np.zeros(256, dtype=np.int64)
    ports = {}
    index = {}
    for m in np.unique(words[~a]):
        lab, n = regions((m & codes) == 0)
        size[m] = n
        # horizontal / vertical / both diagonal faces
        ports[m] = [
            lab[-1].copy(),
            lab[0].copy(),
            lab[:, -1].copy(),
            lab[:, 0].copy(),
            lab[-1, -1:].copy(),
            lab[0, 0:1].copy(),
            lab[-1, 0:1].copy(),
            lab[0, -1:].copy(),
        ]
        for tag, (r, c, i, j, b) in loc.get(m, []):
            z = lab[i, j, b]
            assert z > 0
            index[tag] = (r, c, z - 1)
    sizes = np.where(a, 0, size[words])
    offset = sizes.cumsum().reshape(h, w) - sizes
    edges = [[], []]
    count = int(sizes.sum())
    for step, (di, dj) in enumerate([(1, 0), (0, 1), (1, 1), (1, -1)]):
        r, c = np.nonzero((sizes > 0) & (np.roll(sizes, (-di, -dj), axis=(0, 1)) > 0))
        ok = (r + di < h) & (c + dj < w) & (c + dj >= 0)
        r, c = r[ok], c[ok]
        s = words[r, c] * 256 + words[r + di, c + dj]
        u = offset[r, c]
        v = offset[r + di, c + dj]
        order = np.argsort(s)
        kinds, first = np.unique(s[order], return_index=True)
        for word, l, last in zip(kinds, first, np.r_[first[1:], len(order)]):
            left, right = divmod(int(word), 256)
            pairs = proximity(ports[left][step * 2], ports[right][step * 2 + 1])
            ids = order[l:last]
            for p1, p2 in pairs:
                edges[0].append(u[ids] + p1 - 1)
                edges[1].append(v[ids] + p2 - 1)
    links = [np.concatenate(edge) if edge else [] for edge in edges]
    comps = unify(count, *links)
    return {tag: comps[offset[r, c] + x] for tag, (r, c, x) in index.items()}, dict(
        components=len(np.unique(comps)), nodes=count, links=len(links[0])
    )


def work(job):
    g, tasks = prepare(job)
    ds, ma, name = job
    f, k = (24, 128) if name == "L" and MODE != "refine" else (48, 256)
    begin = time.perf_counter()
    codes, mark, guard = voxel_codes(name, f, k)
    keys = {}
    cases = []
    for (m, sc), t in zip(original(job), tasks):
        if m["front"] == "endpoint":
            continue
        v = key(m)
        q = np.c_[g.world(t[1:3]), np.zeros(2)]
        for i in (0, 1):
            keys[(v, "route", i)] = q[i]
        if sc is not None:
            p = sc[1][[0, -1]]
            if g.distances(partition(name)[0], p).min() >= SAFE:
                for i in (0, 1):
                    keys[(v, "local", i)] = p[i]
        cases.append(v)
    groups, stats = graph(g, codes, mark, keys)
    out = []
    for uid in cases:
        r = dict(
            uid=uid, map=ma, name=name, dataset=ds, f=f, k=k, margin=guard, **stats
        )
        for label in ["route", "local"]:
            if (uid, label, 0) in keys:
                r[label] = int(groups[uid, label, 0] != groups[uid, label, 1])
                r[label + "_a"] = groups[uid, label, 0]
                r[label + "_b"] = groups[uid, label, 1]
        out.append(r)
    print(
        ma,
        len(out),
        sum(r["route"] for r in out),
        sum(r.get("local", 0) for r in out),
        time.perf_counter() - begin,
        flush=True,
    )
    return out


def run():
    # Check every map for which the prior test made any square-grid exclusion.
    jobs0 = set()
    for f, k in [(24, 128), (48, 256)]:
        for r in read(OUT / f"atlas_{f}_{k}.csv"):
            if r["blocked"] == "1" or r["local_blocked"] == "1":
                jobs0.add((r["dataset"], r["map"], r["name"]))
    rows = sum(parallel(work, sorted(jobs0), 4), [])
    write(
        OUT / ("outer_independent.csv" if MODE == "open" else f"outer_{MODE}.csv"), rows
    )
    positive = {
        r["uid"] for r in read(OUT / "joint_original.csv") if r["success"] == "1"
    }
    assert not positive & {r["uid"] for r in rows if r["route"]}
    print(
        "replicated negatives",
        sum(r["route"] for r in rows),
        sum(r.get("local", 0) for r in rows),
    )


if __name__ == "__main__":
    run()
