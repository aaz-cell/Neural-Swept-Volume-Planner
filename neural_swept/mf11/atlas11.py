"""Negative certificates for square obstacle fields. Static offline analysis.

An interior marker, not necessarily the kinematic origin, cannot be inside
any occupied cell. Each free cell has one of 256 local patterns. Connected
components of an optimistic subcell/angle cover are reused by pattern.
Touching parameter boxes count as adjacent through their shared faces.
Any real path through a grid edge or vertex would also make every intervening
incident box possible, so face adjacency suffices. No connectivity result is
ever taken as a positive certificate or a network feature.
"""

from solid11 import *
from route11 import prepare
from scipy.ndimage import label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from collections import OrderedDict
import shapely as sh

NEAR = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]


def components(mask):
    parts, n = label(mask)
    if n <= 1:
        return parts, n
    # The two faces of the angular coordinate are identical.
    keep = (parts[:, :, 0] > 0) & (parts[:, :, -1] > 0)
    x, y = parts[:, :, 0][keep], parts[:, :, -1][keep]
    z, rep = connected_components(
        coo_matrix((np.ones(len(x)), (x, y)), (n + 1, n + 1)), directed=False
    )
    assert rep[0] == 0
    return rep[parts], z - 1


def neighborhood(a):
    h, w = a.shape
    u = np.pad(a, 1, constant_values=True)
    result = np.zeros((h, w), np.uint8)
    for bit, (i, j) in enumerate(NEAR):
        result |= u[i + 1 : i + 1 + h, j + 1 : j + 1 + w].astype(np.uint8) << bit
    return result


class Atlas:
    def __init__(self, name, f, k, r=1.0, *, origin_marker=False):
        self.name = name
        self.f = f
        self.k = k
        self.r = r
        body = partition(name)[0]
        marker = np.array(
            {"U": [0.0, -0.12], "hook": [0.0, -0.10]}.get(name, [0.0, 0.0])
        )
        if origin_marker:
            marker = np.zeros(2)
        elif not sh.Polygon(body).contains(sh.Point(marker)):
            raise ValueError("need interior point")
        self.marker = marker
        R = np.linalg.norm(body - marker, axis=1).max()
        self.pad = np.sqrt(0.5) * r / f + 2 * R * np.sin(np.pi / (2 * k)) + 1.0e-7
        if self.pad >= SAFE:
            raise ValueError("coarse bins cannot prove obstruction")
        self.masks = np.zeros((f, f, k), np.uint8)
        self.ports = {}
        self.recent = OrderedDict()
        p = np.zeros((7, 7), bool)
        p[3, 3] = True
        g = Grid(p, r).setup()
        s = Solid(body - marker, g, gate=1)
        rng = np.random.default_rng(112900)
        # A reference point need not belong to the body if we can separately
        # exclude *every* marker pose inside a closed occupied tile. Re-evaluate
        # all possible intra-tile locations, including the full orientation range.
        work = NEAR + ([(0, 0)] if origin_marker else [])
        self.self_upper = 0.0
        for bit, (i, j) in enumerate(work):
            for z in range(0, k, 32):
                zz = min(k - z, 32)
                y, x, a = np.indices((f, f, zz))
                q = np.stack(
                    [
                        (x + 0.5) * r / f + (3 - j) * r,
                        (y + 0.5) * r / f + (3 - i) * r,
                        (a + z) * 2 * np.pi / k,
                    ],
                    axis=-1,
                ).reshape(-1, 3)
                D = s.query(q, 0.2, only=24)[:, 0].clip(min=0.0)
                chk = rng.integers(len(D), size=12)
                err = abs(
                    g.distances(body - marker, q[chk]).clip(max=0.2) - D[chk]
                ).max()
                assert err < 1.0e-9, err
                if (i, j) == (0, 0):
                    self.self_upper = max(self.self_upper, D.max() + self.pad)
                    if self.self_upper >= SAFE:
                        raise ValueError("reference body may enter the central tile")
                    continue
                self.masks[:, :, z : z + zz] |= (
                    (D.reshape(f, f, zz) + self.pad) < SAFE
                ).astype(np.uint8) << bit

    def pattern(self, i):
        i = int(i)
        if i not in self.recent:
            lab, n = components((self.masks & i) == 0)
            self.recent[i] = lab
            if len(self.recent) > min(40, max(2, 15_000_000 // lab.size)):
                self.recent.popitem(last=False)
            if i not in self.ports:
                self.ports[i] = (
                    n,
                    lab[0].copy(),
                    lab[-1].copy(),
                    lab[:, 0].copy(),
                    lab[:, -1].copy(),
                )
        return self.recent[i]

    @functools.lru_cache(100000)
    def glue(self, key):
        axis = key // 65536
        a, b = int(key // 256) % 256, int(key % 256)
        x = self.ports[a][2 + axis * 2]
        y = self.ports[b][1 + axis * 2]
        ok = (x != 0) & (y != 0)
        if not ok.any():
            return []
        stride = self.ports[b][0] + 1
        idx = np.unique(x[ok].astype(np.int64) * stride + y[ok])
        return [(int(i // stride) - 1, int(i % stride) - 1) for i in idx]

    def solve(self, g):
        assert not g.discs and g.r == self.r
        a = np.asarray(g.a, bool)
        m = neighborhood(a)
        sizes = np.zeros(256, dtype=np.int32)
        for i in np.unique(m[~a]):
            if i not in self.ports:
                self.pattern(i)
            sizes[i] = self.ports[i][0]
        counts = np.where(a, 0, sizes[m])
        offsets = np.cumsum(counts.ravel()).reshape(a.shape) - counts
        u = []
        v = []
        for ax in range(2):
            left = (
                (slice(None, -1), slice(None))
                if ax == 0
                else (slice(None), slice(None, -1))
            )
            right = (
                (slice(1, None), slice(None))
                if ax == 0
                else (slice(None), slice(1, None))
            )
            ok = (counts[left] > 0) & (counts[right] > 0)
            x = offsets[left][ok]
            y = offsets[right][ok]
            codes = ax * 65536 + 256 * m[left][ok].astype(np.int32) + m[right][ok]
            order = codes.argsort()
            ids, ind = np.unique(codes[order], return_index=True)
            for c, l, h in zip(ids, ind, np.r_[ind[1:], len(codes)]):
                for p, q in self.glue(int(c)):
                    j = order[l:h]
                    u.append(x[j] + p)
                    v.append(y[j] + q)
        n = int(counts.sum())
        u = np.concatenate(u) if u else np.empty(0, int)
        v = np.concatenate(v) if v else np.empty(0, int)
        num, lab = connected_components(
            coo_matrix((np.ones(len(u)), (u, v)), (n, n)), directed=False
        )

        def component(q):
            q = np.asarray(q)
            pos = g.local(q[:, :2] + old.rot(q[:, 2]) @ self.marker) / self.r
            a0 = (
                np.rint((q[:, 2] - g.origin[2]) * self.k / (2 * np.pi)).astype(int)
                % self.k
            )
            u = np.floor(pos * self.f).astype(int)
            groups = []
            for (x, y), w in zip(u, a0):
                i = y // self.f
                j = x // self.f
                assert 0 <= i < a.shape[0] and 0 <= j < a.shape[1] and not a[i, j], (
                    self.name,
                    pos,
                )
                t = self.pattern(m[i, j])[y % self.f, x % self.f, w]
                assert t > 0, (self.name, pos)
                groups.append(lab[offsets[i, j] + t - 1])
            return np.asarray(groups)

        return component, (num, n, len(u))


def test():
    rng = np.random.default_rng(119382)
    tested = 0
    for name in ("U", "long", "L"):
        A = Atlas(name, 16, 96)
        for _ in range(4):
            a = rng.random((7, 8)) < 0.27
            g = Grid(a, 1.0, [-2.1, 0.84, 0.73]).setup()
            classify, info = A.solve(g)
            m = neighborhood(a)
            f, k = A.f, A.k
            big = np.zeros((a.shape[0] * f, a.shape[1] * f, k), bool)
            for i, j in np.argwhere(~a):
                big[i * f : (i + 1) * f, j * f : (j + 1) * f] = (A.masks & m[i, j]) == 0
            lab, count = components(big)
            assert count == info[0]
            pos = np.argwhere(big)
            ix = pos[rng.choice(len(pos), 200)]
            p = (ix[:, [1, 0]] + 0.5) / f
            ang = ix[:, 2] * 2 * np.pi / k + g.origin[2]
            q = np.column_stack(
                (
                    p @ old.rot(g.origin[2]).T + g.origin[:2] - old.rot(ang) @ A.marker,
                    ang,
                )
            )
            x = classify(q)
            y = lab[tuple(ix.T)]
            assert np.array_equal(x[:, None] == x, y[:, None] == y)
            # Every independently checked feasible pose must have a possible voxel.
            z = rng.uniform([0.0, 0.0, -4], [8.0, 7.0, 4], size=(1000, 3))
            z[:, :2] = z[:, :2] @ old.rot(g.origin[2]).T + g.origin[:2]
            q = z[g.distances(partition(name)[0], z) >= SAFE]
            classify(q)
            tested += len(q)
        A.glue.cache_clear()
    print("12 explicit vs compressed covers, verified feasible poses", tested)


def run(f, k, names=None):
    rows = []
    for name in names or ["L", "U", "long", "rect", "hook", "asym", "circle"]:
        stamp = time.perf_counter()
        A = Atlas(name, f, k)
        for job in old.spec():
            ds, ma, n = job
            if n != name or ds not in ["room", "maze", "street", "random"]:
                continue
            g, tasks = prepare(job)
            classify, (num, size, edges) = A.solve(g)
            for (m, sc), task in zip(original(job), tasks):
                if m["front"] not in ("repair", "direct"):
                    continue
                q = np.c_[g.world(np.asarray(task[1:3])), np.full(2, g.origin[2])]
                p = classify(q)
                v = dict(
                    uid=key(m),
                    name=n,
                    map=ma,
                    dataset=ds,
                    blocked=int(p[0] != p[1]),
                    components=num,
                    nodes=size,
                    links=edges,
                    sub=f,
                    angles=k,
                    pad=A.pad,
                )
                if sc is not None:
                    q = sc[1][[0, -1]]
                    if min(g.distances(partition(n)[0], q)) >= SAFE:
                        p = classify(q)
                        v.update(local_blocked=int(p[0] != p[1]))
                    else:
                        v["fixed"] = 1
                rows.append(v)
        r = [x for x in rows if x["name"] == name]
        print(
            f,
            k,
            name,
            len(r),
            len(A.ports),
            sum(x["blocked"] for x in r),
            sum(x.get("local_blocked", 0) for x in r),
            round(time.perf_counter() - stamp, 2),
            flush=True,
        )
        A.glue.cache_clear()
    t = f"atlas_{f}_{k}"
    write(OUT / (t + ".csv"), rows)
    for tag, field in [
        ("route_front", "blocked"),
        ("route_original", "blocked"),
        ("regression", "local_blocked"),
        ("extra_original", "local_blocked"),
    ]:
        blocked = {r["uid"] for r in rows if r.get(field)}
        assert not blocked & {
            r["uid"] for r in read(OUT / (tag + ".csv")) if r["success"] == "1"
        }


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test()
    else:
        run(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:])
