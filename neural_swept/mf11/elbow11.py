"""Map-independent elbow templates in a one-cell corridor (diagnostic only)."""

from bend11 import *
from maps2 import shapes
import math

elbow = ct.CDLL(str(OUT / "bend11.so")).elbow11
elbow.argtypes = [P, P, I, I, I, P, I, P]
elbow.restype = I


def template(s, start, end, sub=16, k=96):
    # From the west face to the north face of a single right-angle elbow.
    p = np.empty((1024, 3))
    info = np.zeros(2)
    q = np.array([[2.0, 2.5, start], [2.5, 3.0, end]])
    tick = now()
    code = elbow(s.handle, ptr(q), sub, k, 2000000, ptr(p), len(p), ptr(info))
    if code == -1:
        raise RuntimeError("elbow limit")
    r = dict(
        code=code, expanded=int(info[0]), checks=int(info[1]), ms=ms(tick), sub=sub, k=k
    )
    return r, p[:code].copy() if code > 1 else None


from collections import deque
import itertools
from protocol import read

H = math.pi / 2
DIRECTIONS = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])


def stencil(extra):
    grid = np.ones((5, 5), bool)
    grid[2, 2] = False
    for d in (2, 1) + tuple(i for i in (0, 3) if extra & (1 << i)):
        x, y = DIRECTIONS[d] + 2
        grid[y, x] = False
    return Grid(grid, 1.0).setup()


def support_turn(b, angle):
    # Move the footprint toward the two outside walls to free its
    # inside corner. This is a proposed curve. Sampling alone never
    # establishes clearance, even if the support contacts are exact.
    a = np.linspace(angle, angle + H, 13)
    x = np.cos(a[:, None]) * b[:, 0] - np.sin(a[:, None]) * b[:, 1]
    y = np.sin(a[:, None]) * b[:, 0] + np.cos(a[:, None]) * b[:, 1]
    q = np.c_[2.90 - x.max(1), 2.10 - y.min(1), a]
    return np.vstack([[2.0, 2.5, angle], q, [2.5, 3.0, angle + H]])


def elbows(name, sub, k, support):
    poses = {}
    tests = []
    for extra in [0, 1, 8, 9]:
        g = stencil(extra)
        s = Solid(partition(name)[0], g, gate=1)
        for i, j in itertools.product(range(2), repeat=2):
            a = i * math.pi
            e = (0.5 + j) * math.pi
            if e - a > math.pi:
                e -= 2 * math.pi
            r, p = template(s, a, e, sub, k)
            use = p is None and i == j and support
            if use:
                p = support_turn(partition(name)[0], a)
            r.update(
                extra=extra,
                i=i,
                j=j,
                name=name,
                valid=0,
                support=int(support),
                new=int(use),
            )
            if p is not None:
                assert (
                    np.max(abs(p[[0, -1]] - [[2.0, 2.5, a], [2.5, 3.0, e]])) < 1.0e-10
                )
                c, t = ramps(p)
                ok, l = check(g, (name, p, t, np.empty((0, 2))), c, t)
                if ok:
                    r.update(valid=1, lower=l["lower"])
                    poses[extra, i, j] = p
            tests.append(r)
    return poses, tests


def path(g, ep, lookup):
    if g.r != 1.0 or not (np.asarray(g.origin) == 0.0).all():
        raise ValueError("local stencil needs unit grid")
    if not (np.round(ep[:, :2]) != ep[:, :2]).all() or not (ep[:, 2] == 0.0).all():
        raise ValueError("endpoints")
    source, end = (tuple(z) for z in (ep * 2).astype(int))
    moves = {}

    def link(p):
        (x, y, h), (u, v, w) = p[[0, -1]]

        def key(x, y, h):
            return int(round(2 * x)), int(round(2 * y)), int(round(h / H)) % 4

        a, b = key(x, y, h), key(u, v, w)
        moves.setdefault(a, {})[b] = p
        moves.setdefault(b, {})[a] = p[::-1]

    for center in ep:
        for d in (-1, 1):
            link(np.array([center, center + [0.5 * d, 0.0, 0.0]]))
    m = np.pad(g.a, 1, constant_values=True)
    for y, x in zip(*np.nonzero(~g.a)):
        free = {
            i for i, (dx, dy) in enumerate(DIRECTIONS) if not m[y + 1 + dy, x + 1 + dx]
        }
        if len(free) < 2:
            continue
        mid = np.array([x + 0.5, y + 0.5])
        for i in [0, 1]:
            if i in free and i + 2 in free:
                for h in [i, i + 2]:
                    link(
                        np.c_[
                            mid + np.array([-0.5, 0.5])[:, None] * DIRECTIONS[i],
                            np.full(2, h * H),
                        ]
                    )
        for turn in range(4):
            directions = {(i - turn) % 4 for i in free}
            if 2 not in directions or 1 not in directions:
                continue
            extra = sum(1 << d for d in directions - {1, 2})
            mat = DIRECTIONS[[turn, (turn + 1) % 4]]
            for i, j in itertools.product(range(2), repeat=2):
                p = lookup.get((extra, i, j))
                if p is None:
                    continue
                link(np.c_[mid + (p[:, :2] - 2.5) @ mat, p[:, 2] + turn * H])
    via = {source: None}
    todo = deque([source])
    while todo:
        a = todo.popleft()
        if a == end:
            break
        for b in moves.get(a, {}):
            if b in via:
                continue
            via[b] = a
            todo.append(b)
    r = dict(open_nodes=len(moves), reachable=len(via))
    if end not in via:
        return None, r
    p = []
    b = end
    while via[b] is not None:
        a = via[b]
        p.append(moves[a][b])
        b = a
    full = [ep[:1]]
    for step in p[::-1]:
        z = step.copy()
        z[:, 2] += round((full[-1][-1, 2] - z[0, 2]) / (math.pi * 2)) * (math.pi * 2)
        assert np.max(abs(z[0] - full[-1][-1])) < 1.0e-10
        full.append(z[1:])
    return np.vstack(full), r


def run(support):
    memo = {}
    stats = []
    alltests = []
    for i, g, selected in problems():
        for v, e, sc in selected:
            if v["kind"] != "route":
                continue
            name = v["name"]
            start = now()
            if name not in memo:
                lut, tests = elbows(name, 16, 96, support)
                memo[name] = lut
                alltests.extend(tests)
            route, r = path(g, e, memo[name])
            r.update(
                uid=v["uid"],
                name=name,
                search_ms=ms(start),
                reason="graph",
                support=int(support),
            )
            if route is not None:
                wind = round(route[-1, 2] / (2 * math.pi))
                end = e.copy()
                end[-1, 2] += wind * 2 * math.pi
                assert abs(end[-1, 2] - route[-1, 2]) < 1.0e-10
                c, t = ramps(route)
                ok, detail = check(g, (name, end, t, np.empty((0, 2))), c, t)
                r.update(detail)
                r.update(
                    winding=wind,
                    knots=len(route),
                    reason="verified" if ok else "verification",
                )
                if ok:
                    file = (
                        "elbow_"
                        + hashlib.sha256((v["uid"] + str(support)).encode()).hexdigest()
                        + ".npz"
                    )
                    data = io.BytesIO()
                    np.savez_compressed(data, path=route, c=c, t=t)
                    atomic(folder / file, data.getvalue())
                    r.update(file=file, sha=sha(folder / file))
            stats.append(r)
            print(r, flush=True)
    if alltests:
        label = "support" if support else "elbow"
        write(folder / (label + "_patterns.csv"), alltests)
        write(folder / (label + ".csv"), stats)


if __name__ == "__main__":
    pin()
    for enabled in [False, True]:
        run(enabled)
