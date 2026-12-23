"""分组生成四种几何下的双标签，保留内部点的扫掠并集数值参考。"""

import argparse, multiprocessing as mp
from geometry import *
import shapely as sh

names = ["t_shape", "long_rectangle", "l_shape", "circle"]
polys = [
    np.array(
        yaml.safe_load(
            (root / f"planner_experiments/config/robot_shapes/{name}.yaml").read_text()
        )["footprint"],
        float,
    )
    for name in names
]


def swept(p, x, n):
    # 各小区间的边端点凸包覆盖直线扫过的边，旋转弧用弦逼近。
    q = poses(x[:1], np.linspace(0, 1, n + 1))[0]
    return swept_poses(p, q, x[:, 8:])


def swept_poses(p, q, points):
    c, s = np.cos(q[:, 2]), np.sin(q[:, 2])
    verts = p @ np.stack([c, s, -s, c], 1).reshape(-1, 2, 2) + q[:, None, :2]
    edges = np.stack([verts, np.roll(verts, -1, axis=1)], 2)
    hull = sh.convex_hull(
        sh.multipoints(np.concatenate([edges[:-1], edges[1:]], 2).reshape(-1, 4, 2))
    )
    region = sh.union_all(
        np.concatenate([sh.polygons(verts), hull[sh.area(hull) > 1e-14]]),
        grid_size=1e-9,
    )
    pt = sh.points(points)
    return sh.distance(sh.boundary(region), pt) * np.where(
        sh.contains(region, pt), -1, 1
    )


def generate(args):
    i, cfg = args
    rng = np.random.default_rng(cfg["seed"] + i)
    sid = (i // 6 + i % 6) % 4
    p = polys[sid]
    n = cfg["points"]
    dx, dy, r = rng.uniform([-0.25, -0.32, -0.85], [0.45, 0.32, 0.85])
    k = i % 6
    if k in (0, 5):
        dy = r = 0.0
    if k == 1:
        dx, dy = 0.48 * np.sin(abs(r)), 0.48 * np.sign(r) * (1 - np.cos(r))
    if k == 2:
        dx = dy = 0.0
    if k == 4:
        r *= 1.5
    l, h = rng.choice([[0, 1], [0, 0.5], [0.5, 1], [0.33, 0.67]])
    x = np.tile([0.0, 0.0, 0.0, dx, dy, r, l, h, 0.0, 0.0], (n, 1))
    edge = rng.integers(len(p), size=n)
    a = p[edge]
    v = p[(edge + 1) % len(p)] - a
    local = a + v * rng.random((n, 1))
    local[: n // 5] = a[: n // 5]
    normal = np.stack([v[:, 1], -v[:, 0]], 1) / np.linalg.norm(v, axis=1)[:, None]
    local += normal * (
        rng.choice([0.0, 0.09, -0.05], (n, 1)) + rng.normal(0, 0.038, (n, 1))
    )
    local[-n // 4 :] = rng.uniform(-0.6, 0.6, (len(local[-n // 4 :]), 2))
    q = poses(x, rng.random((n, 1)))[:, 0]
    co, si = np.cos(q[:, 2]), np.sin(q[:, 2])
    x[:, 8:] = q[:, :2] + np.stack(
        [co * local[:, 0] - si * local[:, 1], si * local[:, 0] + co * local[:, 1]], 1
    )
    y = query(x, cfg["samples"], p)
    alt = query(x, cfg["samples"] // 2, p)
    # 每个时刻的局部位置、距离与梯度，网络共享同一编码。
    z = features(x).reshape(-1, 2)
    static = np.zeros((len(z), 10))
    static[:, 8:] = z
    sdf = query(static, 1, p)
    inp = np.column_stack(
        [np.c_[z, sdf[:, 0]].reshape(n, 15), np.tile(np.r_[p.min(0), p.max(0)], (n, 1))]
    )
    union = swept(p, x, cfg["union_steps"])
    delta = (
        np.max(abs(union - swept(p, x, 2 * cfg["union_steps"])))
        if i % 53 == 0
        else np.nan
    )
    return (
        x,
        y,
        inp,
        sdf[:, 2:4].reshape(n, 5, 2),
        union,
        sid,
        delta,
        np.linalg.norm(y[:, 2:4] - alt[:, 2:4], axis=1) < 0.04,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--config", type=Path, default=Path(__file__).with_name("v2.yaml"))
    a = ap.parse_args()
    c = yaml.safe_load(a.config.read_text())
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "config.yaml").write_text(yaml.safe_dump(c))
    with mp.Pool(a.workers) as pool:
        rows = pool.map(generate, [(i, c) for i in range(c["groups"])], chunksize=24)
    x, y, z, g, u, s, delta, valid = zip(*rows)
    group = np.repeat(np.arange(len(rows)), c["points"])
    split = np.searchsorted([0.8, 0.9], group / len(rows), side="right")
    np.savez(
        a.out / "dual.npz",
        x=np.vstack(x),
        y=np.vstack(y),
        z=np.vstack(z),
        g=np.vstack(g),
        union=np.concatenate(u),
        shape=np.repeat(s, c["points"]),
        group=group,
        split=split,
        valid=np.concatenate(valid),
        delta=delta,
    )
    print(
        "samples, split, union convergence (max group error: median/max)",
        len(group),
        np.bincount(split),
        np.nanmedian(delta),
        np.nanmax(delta),
    )
