"""A necessary condition for traversing a cylinder field in continuous SE(2).
Neither search failure nor 'connected' is used as a proof of infeasibility.
"""

from solid11 import *
from confirm11 import setup, jobs, generate, shapes
import shapely as sh
from scipy.ndimage import label

native = define("reach11", I, P, I, I, I, I, P, I, P, P, P)


@functools.lru_cache(maxsize=12)
def stencil(name, r, sub, k):
    if k not in (64, 128, 256):
        raise ValueError("yaw count")
    body = partition(name)[0]
    R = np.linalg.norm(body, axis=1).max()
    pad = np.sqrt(0.5) * r / sub + 2 * R * np.sin(np.pi / (2 * k)) + 1.0e-7
    if pad >= 0.09:
        raise ValueError("resolution too coarse")
    # For each yaw rasterize the configuration-space disks. Do not rely on
    # signed penetration for obstructions; any strict overlap has distance 0.
    b = int(np.ceil((R + 0.5 * r + 0.09) * sub / r)) + 1
    a = np.arange(-b, b + 1)
    y, x = np.meshgrid(a, a, indexing="ij")
    center = (np.stack((x, y), axis=-1).reshape(-1, 2) + 0.5 + sub // 2 - sub * 0.5) * (
        r / sub
    )
    s = Solid(body, dots=np.array([[0.0, 0.0, 0.5 * r]]), gate=1)
    block = np.empty((len(center), k // 8), np.uint8)
    q = np.empty((len(center) * 8, 3))
    q[:, :2] = np.repeat(center, 8, axis=0)
    rng = np.random.default_rng(111275)
    for j in range(0, k, 8):
        q[:, 2] = np.tile((np.arange(8) + j) * (2 * np.pi / k), len(center))
        distance = np.maximum(0.0, s.query(q, SAFE + 0.01)[:, 0])
        # Independently verify a deterministic subsample of each angular group.
        ix = rng.integers(len(q), size=25)
        u = q[ix]
        ref = sh.polygons(body @ old.rot(u[:, 2]).transpose(0, 2, 1) + u[:, None, :2])
        actual = np.maximum(0.0, sh.distance(ref, sh.Point(0.0, 0.0)) - r * 0.5).clip(
            max=SAFE + 0.01
        )
        assert np.max(abs(actual - distance[ix])) < 1.0e-9
        block[:, j // 8] = np.packbits(
            (distance.reshape(-1, 8) + pad < SAFE), axis=1, bitorder="little"
        )[:, 0]
    blocked = block.view("<u8").astype(np.uint64, order="C", copy=True)
    return blocked, b, pad


def assess(g, name, q, sub=8, k=64):
    if not g.discs:
        raise ValueError("cylinders only")
    q = np.asarray(q)
    assert q.shape == (2, 3)
    block, b, pad = stencil(name, g.r, sub, k)
    a = np.ascontiguousarray(g.a, dtype=np.uint8)
    yx = np.floor(g.local(q[:, :2])[:, ::-1] * sub / g.r)
    yaw = np.rint((q[:, 2] - g.origin[2]) * k / (2 * np.pi)) % k
    ids = np.ascontiguousarray(np.c_[yx, yaw], np.int32)
    info = np.zeros(1)
    rc = native(
        ptr(a),
        *a.shape,
        sub,
        b,
        ptr(block),
        k // 64,
        ptr(ids[0]),
        ptr(ids[1]),
        ptr(info),
    )
    if rc < 0:
        raise ValueError((rc, ids))
    return dict(sub=sub, angles=k, pad=pad, visits=int(info[0]), blocked=int(rc == 0))


def check():
    # Independent check of wraparound and diagonal adjacency against a
    # fully materialized tiny array of poses. Yaw periods -1, 0, +1 tiled.
    rng = np.random.default_rng(118127)
    outcomes = []
    for k in (64, 128, 256):
        for j in range(12):
            h, w = 8, 9
            g = Grid(
                rng.uniform(size=(h, w)) < 0.1, 0.18, [-1.1, 0.4, 0.7], True
            ).setup()
            name = "jackal"
            f = 4
            q = np.zeros((h * f, w * f, k, 3))
            y, x, t = np.indices(q.shape[:3])
            q[:, :, :, :2] = (
                np.stack((x + 0.5, y + 0.5), axis=3) * g.r / f @ old.rot(g.origin[2]).T
                + g.origin[:2]
            )
            q[:, :, :, 2] = t * 2 * np.pi / k + g.origin[2]
            block, b, pad = stencil(name, g.r, f, k)
            # No borders, same optimistic domain as the proof.
            points = g.world(g.ij)
            s = Solid(
                partition(name)[0], dots=np.c_[points, np.full(len(points), g.r / 2)]
            )
            ok = s.query(q, 0.2)[:, 0].reshape(q.shape[:3]) + pad >= 0.09
            indices = np.argwhere(ok)
            if len(indices) < 2:
                continue
            idx = indices[rng.choice(len(indices), 2, replace=False)]
            selected = q[tuple(idx.T)]
            # Union-find over the two yaw faces, no bound on number of turns.
            lab, n = label(ok, structure=np.ones((3, 3, 3), int))
            parents = np.arange(n + 1)

            def root(a):
                while parents[a] != a:
                    a = parents[a]
                return a

            for i, l in np.argwhere(ok[:, :, 0]):
                a = root(lab[i, l, 0])
                for c in lab[max(0, i - 1) : i + 2, max(0, l - 1) : l + 2, -1].ravel():
                    if c:
                        parents[root(c)] = a
            truth = int(root(lab[tuple(idx[0])]) != root(lab[tuple(idx[1])]))
            res = assess(g, name, selected, f, k)
            assert res["blocked"] == truth
            outcomes.append(res)
    print(
        "native / explicit cover agreement",
        len(outcomes),
        "disconnected",
        sum(v["blocked"] for v in outcomes),
    )
    assert len(outcomes) >= 20


def run(which, sub, k):
    shapes()
    results = []
    for i in range(300):
        j = (
            ("barn", i, "jackal")
            if which == "original"
            else ("barn", i, "chisel11" if i % 2 else "recess11", 0.15)
        )
        if which == "original":
            g, entries = load(j)
            tasks = old.barn(i)[1]
        else:
            g, tasks = setup(j)
            entries = generate(j)
        m, sc = entries[0]
        n = j[2]
        if m["front"] == "endpoint":
            continue
        args = dict(map=i, name=n, uid=key(m) if which == "original" else m["uid"])
        p = np.c_[g.world(np.array(tasks[0][1:3])), np.full(2, np.pi * 0.5)]
        assert g.distances(partition(n)[0], p).min() >= SAFE
        a = assess(g, n, p, sub, k)
        r = dict(args, **a)
        if sc is not None:
            q = sc[1][[0, -1]]
            if g.distances(partition(n)[0], q).min() < SAFE:
                r.update(fixed=1)
            else:
                w = assess(g, n, q, sub, k)
                r.update(local_blocked=w["blocked"], local_visits=w["visits"])
        results.append(r)
        if i % 50 == 0:
            print(i, len(results), flush=True)
    tag = f"cylinder_cover_{which}_{sub}_{k}"
    write(OUT / (tag + ".csv"), results)
    print(
        tag,
        len(results),
        sum(v["blocked"] for v in results),
        sum(v.get("local_blocked", 0) for v in results),
    )
    for field, tags in [
        (
            "blocked",
            (
                ["route_front", "route_original"]
                if which == "original"
                else ["route_barnshape"]
            ),
        ),
        (
            "local_blocked",
            (
                ["regression", "extra_original"]
                if which == "original"
                else ["eval_barnshape", "extra_barnshape"]
            ),
        ),
    ]:
        invalid = {v["uid"] for v in results if v.get(field)}
        for t in tags:
            p = OUT / (t + ".csv")
            if not p.exists():
                continue
            positives = {r["uid"] for r in read(p) if r["success"] == "1"}
            assert not invalid & positives, (tag, t, invalid & positives)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        check()
    else:
        run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
