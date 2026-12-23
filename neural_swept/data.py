"""合成运动族和实测轨迹。每个轨迹组的查询只属于一个 split。"""

from geometry import *
import argparse


def generate(c, trace, out):
    rng = np.random.default_rng(c["seed"])
    rows = []
    ids = []
    splits = []
    kinds = []

    def add(i, w, kind, split):
        n = c["points"]
        x = np.tile([*w, 0.0, 0.0], (n, 1))
        # 边界、角点、通道壁和正负扰动，另保留全域随机点
        edge = rng.integers(len(T), size=n)
        a, b = T[edge], T[(edge + 1) % len(T)]
        local = a + (b - a) * rng.random((n, 1))
        local[: n // 6] = a[: n // 6]
        v = b - a
        normal = np.stack([v[:, 1], -v[:, 0]], 1) / np.linalg.norm(v, axis=1)[:, None]
        local += normal * (
            rng.choice([0.0, 0.09, -0.05], (n, 1)) + rng.normal(0, 0.036, (n, 1))
        )
        local[-n // 4 :] = rng.uniform(-0.45, 0.45, (len(local[-n // 4 :]), 2))
        if kind == 5:
            local[: n // 3, 1] = rng.choice([-1, 1], n // 3) * rng.uniform(
                0.25, 0.38, n // 3
            )
        q = poses(x, rng.random((n, 1)))[:, 0]
        co, si = np.cos(q[:, 2]), np.sin(q[:, 2])
        x[:, 8:] = q[:, :2] + np.stack(
            [co * local[:, 0] - si * local[:, 1], si * local[:, 0] + co * local[:, 1]],
            1,
        )
        rows.extend(x)
        ids.extend([i] * n)
        splits.extend([split] * n)
        kinds.extend([kind] * n)

    for i in range(c["groups"]):
        k = i % 6
        dx, dy, r = rng.uniform([-0.1, -0.3, -0.85], [0.45, 0.3, 0.85])
        if k in (0, 5):
            dy = r = 0
        if k == 1:
            dx, dy = 0.48 * np.sin(abs(r)), 0.48 * np.sign(r) * (
                1 - np.cos(r)
            )  # 圆弧的局部弦
        if k == 2:
            dx = dy = 0
        if k == 4:
            r *= 1.6
        l, h = rng.choice([[0, 1], [0, 0.5], [0.5, 1], [0.33, 0.67]])
        add(
            i,
            [0, 0, 0, dx, dy, r, l, h],
            k,
            min(2, int(i / c["groups"] * 10) - 7) if i >= 0.8 * c["groups"] else 0,
        )
    if trace:
        # 全部实测窗口随地图进入训练，测试规划使用另一张地图
        pieces = {}
        for line in trace.read_text().splitlines():
            v = line.split()
            if v[0] == "piece":
                pieces[v[1], v[2]] = list(map(float, v[5:11]))
            if v[0] == "window":
                i += 1
                add(i, pieces[v[1], v[3]] + list(map(float, v[4:6])), 6, 0)
    x = np.array(rows)
    y = query(x, c["samples"])
    # 双分辨率梯度一致且有限差分稳定才监督，排除中轴/角点
    alt = query(x, max(8, c["samples"] // 2))
    fd = np.stack(
        [
            (query(x + e, c["samples"])[:, 0] - query(x - e, c["samples"])[:, 0])
            / 0.0002
            for e in np.eye(10)[8:] * 0.0001
        ],
        1,
    )
    valid = (np.linalg.norm(fd - y[:, 2:4], axis=1) < 0.06) & (
        np.linalg.norm(alt[:, 2:4] - y[:, 2:4], axis=1) < 0.06
    )
    print(
        "rows, reliable, max and mean resolution delta, screen misses",
        len(x),
        valid.mean(),
        abs(alt[:, 0] - y[:, 0]).max(),
        abs(alt[:, 0] - y[:, 0]).mean(),
        sum((y[:, 0] <= 0.05) & (y[:, 10] == 0)),
    )
    np.savez(
        out / "data.npz",
        x=x,
        y=y,
        group=ids,
        kind=kinds,
        split=splits,
        valid=valid,
        polygon=T,
        source=str(trace),
        normalization="metres, five body points divided by 0.3",
    )
    (out / "config.yaml").write_text(yaml.safe_dump(c))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("smoke.yaml")
    )
    a.add_argument("--trace", type=Path)
    b = a.parse_args()
    b.out.mkdir(parents=True, exist_ok=False)
    generate(yaml.safe_load(b.config.read_text()), b.trace, b.out)
