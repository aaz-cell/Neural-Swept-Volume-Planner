"""Independent Nav2 obstruction proof. Exact fraction comparisons, no SciPy/GEOS
distance or floating point raster transform. The raster is an *outer* set.
"""

from protocol import *
from fractions import Fraction as Rat
from math import isqrt


def radial_cert(vertices, r):
    # A convex polygon contains the disk iff the center is in every
    # inward half space offset by r. Check orientation and convexity first.
    v = [tuple(Rat(float(x)) for x in a) for a in vertices]
    area = sum(x * b - y * a for (x, y), (a, b) in zip(v, v[1:] + v[:1]))
    if area < 0:
        v = v[::-1]
    for (x, y), (a, b) in zip(v, v[1:] + v[:1]):
        u = a - x
        w = b - y
        for i, j in v:
            assert u * (j - y) - w * (i - x) >= 0
        c = x * b - y * a
        assert c > 0 and c * c >= r * r * (u * u + w * w)


def upper(a, f):
    # In units 1/(2*f) cells. For each subcell choose one obstacle whose
    # *worst* squared distance on the full closed subcell is smallest.
    # Rectangles are Cartesian products so the maximum separates in x,y.
    # Only the axis-wise differences of small indices enter arithmetic.
    h, w = a.shape
    assert 1 <= f <= 64 and 2 * max(h, w) * f < 30000

    def axis(n):
        t = (2 * np.arange(n * f, dtype=np.int32) + 1)[:, None]
        centers = (2 * np.arange(n, dtype=np.int32) + 1) * f
        return np.maximum(abs(t - centers) + 1 - f, 0) ** 2

    x = axis(w)
    y = axis(h)
    costs = np.zeros((h, w * f), np.int32)
    for i, row in enumerate(a):
        costs[i] = x[:, row].min(1) if row.any() else 10**9
    bound = np.full((h * f, w * f), 10**9, np.int32)
    for j in range(h):
        np.minimum(bound, y[:, j, None] + costs[j], out=bound)
    return bound


def components(mask):
    # Run-length union of successive rows, retaining even corner adjacency.
    parent = [0]
    spans = []
    prev = []

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for row in mask:
        line = np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)
        j = 0
        cur = []
        for a, b in line:
            k = len(parent)
            parent.append(k)
            cur.append((a, b, k))
            while j < len(prev) and prev[j][1] < a:
                j += 1
            m = j
            while m < len(prev) and prev[m][0] <= b:
                parent[root(prev[m][2])] = root(k)
                m += 1
        spans.append(cur)
        prev = cur
    labels = np.zeros_like(mask, dtype=np.int32)
    for i, line in enumerate(spans):
        for a, b, k in line:
            labels[i, a:b] = root(k)
    return labels


def test():
    from scipy.ndimage import label

    rng = np.random.default_rng(115701)
    for i in range(60):
        a = rng.random((11, 13)) < 0.35
        l, n = label(a, np.ones((3, 3)))
        labels = components(a)
        assert np.array_equal(l > 0, labels > 0)
        v = a.nonzero()
        assert np.array_equal(l[v][:, None] == l[v], labels[v][:, None] == labels[v])
        f = 1 + i % 4
        upper2 = upper(a, f)
        for _ in range(50):
            y, x = rng.integers(0, upper2.shape)
            # Independent brute-force four-corner calculation.
            corners = 2 * np.array([[y, x], [y + 1, x], [y, x + 1], [y + 1, x + 1]])
            v = 2 * f * np.argwhere(a)[:, None]
            e = corners - v
            q = (np.maximum(np.maximum(e - 2 * f, -e), 0) ** 2).sum(2).max(1).min()
            assert q == upper2[y, x]
    print("60 masks and 3000 exact corner checks passed", flush=True)


def run():
    grid, items = load(("nav", 0, "circle"))
    assert grid.origin[2] == 0 and not grid.discs
    R = Rat(2942, 10000)
    safe = Rat(9, 100)
    pitch = Rat(grid.r)
    radial_cert(partition("circle")[0], R)
    # Drop obstacles outside the bounding rectangle. All omitted cells
    # themselves are occupied, hence cannot host a feasible center.
    ij = np.argwhere(~grid.a)
    start = ij.min(0) - 1
    end = ij.max(0) + 2
    assert np.all(start >= 0) and np.all(end <= grid.a.shape)
    mask = grid.a[start[0] : end[0], start[1] : end[1]]
    assert (
        np.sum(~mask) == np.sum(~grid.a)
        and mask[[0, -1]].all()
        and mask[:, [0, -1]].all()
    )
    out = []
    for f in [1, 2, 4, 8, 16, 32]:
        d = upper(mask, f)
        unit = pitch / (2 * f)
        # A box is excluded only for a strict rational violation.
        threshold = ((safe + R) / unit) ** 2
        k = -(-threshold.numerator // threshold.denominator)
        candidates = d >= k
        clusters = components(candidates)

        def positions(x):
            result = []
            for j in [1, 0]:
                u = (Rat(float(x[j])) - Rat(float(grid.origin[j]))) / pitch * f - int(
                    start[1 - j]
                ) * f
                # Enclose either adjacent closed cell even if x is on a boundary.
                l = u - Rat(1, 10**7) / pitch * f
                h = u + Rat(1, 10**7) / pitch * f
                result.append(
                    slice(
                        l.numerator // l.denominator, 1 + h.numerator // h.denominator
                    )
                )
            return tuple(result)

        pairs = []
        for m, sc in items:
            assert sc is not None
            a = grid.world(np.array([json.loads(m["src"]), json.loads(m["dst"])]))
            for domain, q in [("route", a), ("window", sc[1][[0, -1], :2])]:
                pairs.append((m, domain, positions(q[0]), positions(q[1])))

        def connected(c, one):
            a, b = one[-2:]
            A = set(c[a].ravel()) - {0}
            B = set(c[b].ravel()) - {0}
            return bool(A & B)

        # Retain a common cut, including cells in every orientation. Lower
        # the bottleneck in the *diagnostic inequality* via an integer search.
        # No candidate trajectory is generated, evaluated or released here.
        needed = 1
        if not any(connected(clusters, p) for p in pairs):
            lo, hi = 1, k
            while lo + 1 < hi:
                middle = (lo + hi) // 2
                if any(connected(components(d >= middle), p) for p in pairs):
                    lo = middle
                else:
                    hi = middle
            needed = hi
        else:
            needed = None
        upper_mm = None
        if needed is not None:
            # round the upper estimate toward +infinity at 1 micrometre precision
            top = (unit * 1000000) ** 2 * (needed - 1)
            raw = isqrt(top.numerator // top.denominator) + 1
            upper_mm = (raw - int(R * 1000000)) / 1000.0
        for p in pairs:
            m, which, one, two = p
            out.append(
                dict(
                    uid=key(m),
                    domain=which,
                    f=f,
                    clearance_upper_mm=upper_mm,
                    disconnected=int(not connected(clusters, p)),
                    radius=float(R),
                    keep=int(candidates.sum()),
                    limit=k,
                    cut=needed,
                )
            )
        print(
            f,
            len(pairs),
            sum(not connected(clusters, p) for p in pairs),
            upper_mm,
            flush=True,
        )
        if f in (8, 32):
            data = io.BytesIO()
            np.savez_compressed(
                data,
                clusters=clusters,
                upper2=d,
                start=start,
                cell_m=grid.r,
                source=mask,
                limit=k,
            )
            atomic(OUT / f"navcut_{f}.npz", data.getvalue())
    assert len(out) == 600
    write(OUT / "navcut.csv", out)


if __name__ == "__main__":
    test()
    run()
