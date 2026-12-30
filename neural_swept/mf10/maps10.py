from base10 import *
from download10 import raw
from PIL import Image
import io, yaml, zipfile, re
from math import comb
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from scipy.interpolate import interp1d


class Grid:
    def __init__(self, a, r, origin=(0, 0, 0), discs=False):
        self.a = np.asarray(a, bool)
        self.r = float(r)
        self.origin = np.asarray(origin, float)
        self.discs = discs
        assert self.r > 0 and self.a.ndim == 2 and len(self.origin) == 3
        self.size = np.array(self.a.shape[::-1]) * self.r

    def world(self, ij):
        return (np.asarray(ij)[..., ::-1] + 0.5) * self.r @ rot(
            self.origin[2]
        ).T + self.origin[:2]

    def local(self, u):
        return (np.asarray(u) - self.origin[:2]) @ rot(self.origin[2])

    def index(self, u):
        return np.floor(self.local(u) / self.r).astype(int)[..., ::-1]

    def setup(self):
        self.ij = np.argwhere(self.a)
        v = self.ij[:, ::-1] * self.r
        self.tree = sh.STRtree(
            sh.points(v + self.r / 2)
            if self.discs
            else sh.box(v[:, 0], v[:, 1], v[:, 0] + self.r, v[:, 1] + self.r)
        )
        self.wall = sh.box(0, 0, *self.size)
        return self

    def distances(self, body, p):
        xy = self.local(p[:, :2])
        v = body @ rot(p[:, 2] - self.origin[2]).transpose(0, 2, 1) + xy[:, None]
        polys = sh.polygons(v)
        boundary = np.minimum(v.min((1, 2)), (self.size - v).min((1, 2)))
        if not len(self.ij):
            return boundary
        ix, dist = self.tree.query_nearest(
            polys, return_distance=True, all_matches=False
        )
        boundary[ix[0]] = np.minimum(
            boundary[ix[0]], dist - (0.5 * self.r if self.discs else 0)
        )
        return boundary

    def cloud(self, q):
        # Optimization witnesses only. Complete occupancy is tested by certify().
        r = self.r
        a = self.a
        u = self.index(q[:, :2])
        pad = int(np.ceil(2 / r)) + 1
        lo = np.maximum(0, u.min(0) - pad)
        hi = np.minimum(a.shape, u.max(0) + pad + 1)
        sub = a[lo[0] : hi[0], lo[1] : hi[1]]
        pts = []
        m = max(1, int(np.ceil(r / 0.15)))
        for i, j in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            y = np.argwhere(sub) + lo
            z = y + [i, j]
            keep = np.all((z >= 0) & (z < a.shape), 1)
            y = y[keep]
            z = z[keep]
            y = y[~a[tuple(z.T)]]
            if len(y):
                mid = self.world(y)
                offset = np.array(
                    [
                        [j / 2, i / 2] + np.array([i, j]) * ((k + 0.5) / m - 0.5)
                        for k in range(m)
                    ]
                )
                if self.discs:
                    offset /= np.maximum(
                        1, 2 * np.linalg.norm(offset, axis=1, keepdims=True)
                    )
                pts.append(
                    (mid[:, None] + r * offset @ rot(self.origin[2]).T).reshape(-1, 2)
                )
        if not pts:
            return np.array([[1e5, 1e5]])
        w = np.vstack(pts)
        return (
            np.ascontiguousarray(w[cKDTree(q[:, :2]).query(w)[0] < 2.0], float)
            if len(w) and (cKDTree(q[:, :2]).query(w)[0] < 2.0).any()
            else np.array([[1e5, 1e5]])
        )


def occupancy(grid, resolution, origin, unknown=True, threshold=65):
    a = np.array(grid)
    return Grid((a >= threshold) | ((a < 0) & unknown), resolution, origin)


def ros(path, unknown=True):
    y = yaml.safe_load(Path(path).read_text())
    a = (
        np.array(Image.open(Path(path).parent / y["image"]).convert("L"), float)[::-1]
        / 255
    )
    p = a if y["negate"] else 1 - a
    return Grid(
        (p > y["occupied_thresh"]) | ((p >= y["free_thresh"]) & unknown),
        y["resolution"],
        y["origin"],
    )


Bmat = np.array(
    [[comb(i, j) / comb(5, j) if i >= j else 0 for j in range(6)] for i in range(6)]
)


def certify(grid, body, c, t, depth=11):
    # de Casteljau: all poses lie in convex hull. Use midpoint displacement to all controls.
    a = Bmat @ (c * t[:, None, None] ** np.arange(6)[None, :, None])
    radius = np.linalg.norm(body, axis=1).max()
    lower = upper = np.inf
    calls = 0
    for j in range(depth + 1):
        levels = [a]
        for _ in range(5):
            levels.append((levels[-1][:, :-1] + levels[-1][:, 1:]) * 0.5)
        p = levels[-1][:, 0]
        d = grid.distances(body, p)
        calls += len(d)
        if not np.isfinite(d).all():
            return "invalid", -np.inf, upper, calls
        upper = min(upper, d.min())
        if upper < 0.09:
            return "witness", -np.inf, upper, calls
        diff = a - p[:, None]
        lb = (
            d
            - (
                np.linalg.norm(diff[:, :, :2], axis=2) + radius * abs(diff[:, :, 2])
            ).max(1)
            - 1e-8
        )
        keep = lb < 0.09
        lower = min(lower, lb[~keep].min(initial=np.inf))
        if not keep.any():
            return "ok", lower, upper, calls
        if j == depth or calls > 30000:
            return "unresolved", min(lower, lb.min()), upper, calls
        a = np.concatenate(
            [
                np.stack([x[keep, 0] for x in levels], 1),
                np.stack([x[keep, -1] for x in levels[::-1]], 1),
            ]
        )


def moving(d, name):
    with zipfile.ZipFile(raw / (d + "-map.zip")) as z:
        txt = z.read(name).splitlines()
        a = np.array([list(row) for row in txt[4:] if row], np.uint8)
        assert a.shape == tuple(int(row.split()[1]) for row in txt[1:3])
    with zipfile.ZipFile(raw / (d + "-scen.zip")) as z:
        lines = z.read(name + ".scen").decode().splitlines()
        start = [l.split() for l in lines[1:] if l.strip()]
        assert len(start) >= 100 and all(
            v[1] == name and (int(v[3]), int(v[2])) == a.shape for v in start
        )
    # Retain the official pairs, with a fixed stratified index across difficulty buckets.
    tasks = []
    for k in np.linspace(0, len(start) - 1, 100, dtype=int):
        b = start[k]
        x, y, X, Y = map(int, b[4:8])
        tasks.append((int(k), [len(a) - 1 - y, x], [len(a) - 1 - Y, X], float(b[8])))
    return Grid(~np.isin(a[::-1], [46, 71, 83]), 1.0), tasks


def barn(i):
    with zipfile.ZipFile(raw / "BARN_dataset.zip") as z:

        def load(key):
            return np.load(
                io.BytesIO(z.read(f"BARN_dataset/{key}_files/{key}_{i}.npy")),
                allow_pickle=False,
            )

        g, path, metrics = map(load, ("grid", "path", "metrics"))
        w = z.read(f"BARN_dataset/world_files/world_{i}.world").decode()
        pos = re.findall(
            r"<model name='unit_cylinder_\d+'>\s*<static>1</static>\s*<pose frame=''>([-.0-9]+) ([.0-9]+)",
            w,
        )
        assert len(pos) == w.count("<cylinder>") // 2 and set(
            re.findall("<radius>(.*?)</radius>", w)
        ) == {"0.075000"}
        xy = np.array(pos, float)
        ij = np.rint((xy + [4.5, 0]) / 0.15 - 0.5).astype(int)[:, ::-1]
        a = np.zeros((70, 30), bool)
        a[tuple(ij.T)] = 1
        mismatch = int(np.sum(a[34:64] != g.T))
        grid = Grid(a, 0.15, [-4.5, 0, 0], True)
        assert np.allclose(grid.world(ij), xy)
        grid.mismatch = mismatch
        grid.metrics = metrics.tolist()
        start, end = path[[0, -1], ::-1] + [34, 0]
        return grid, [(i, start, end, float(metrics[0]))]


def maps():
    yield "barn", list(range(300))
    for d in ("room", "maze", "random", "street"):
        with zipfile.ZipFile(raw / (d + "-map.zip")) as z:
            files = sorted(
                x
                for x in z.namelist()
                if x.endswith(".map") and (d != "street" or "_256." in x)
            )
            yield d, [
                files[i]
                for i in np.linspace(
                    0, len(files) - 1, 5 if d == "street" else 10, dtype=int
                )
            ]


def config(path):
    p = Path(path)
    cfg = yaml.safe_load(p.read_text())
    grid = ros(p.parent / cfg["map"], cfg.get("unknown", True))
    return grid, cfg


if __name__ == "__main__":
    rows = []
    for d, files in maps():
        for f in files:
            g, t = barn(f) if d == "barn" else moving(d, f)
            for id, a, b, metric in t:
                rows.append(
                    dict(
                        dataset=d,
                        map=f,
                        id=id,
                        src=list(map(int, a)),
                        dst=list(map(int, b)),
                        difficulty=metric,
                        res=g.r,
                        mismatch=getattr(g, "mismatch", None),
                        metrics=getattr(g, "metrics", None),
                    )
                )
    write("public_manifest", rows)
    print(len(rows))
