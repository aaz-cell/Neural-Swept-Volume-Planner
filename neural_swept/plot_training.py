"""抽取四个训练窗口，显示原始查询点及其中一个点的瞬时距离曲线。"""

import sys
from pathlib import Path
import numpy as np
import yaml
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from geometry import poses, query, root

a = np.load(Path(sys.argv[1]) / "dual.npz")
x, y, group, shape, split = [a[k] for k in ("x", "y", "group", "shape", "split")]
plt.rcParams.update(
    {
        "font.family": "Noto Sans CJK JP",
        "axes.unicode_minus": False,
        "text.color": "#173047",
        "axes.labelcolor": "#173047",
    }
)
fig, axs = plt.subplots(2, 4, figsize=(15, 7.3), gridspec_kw={"height_ratios": [2, 1]})
fig.subplots_adjust(
    left=0.065, right=0.98, bottom=0.11, top=0.80, wspace=0.30, hspace=0.25
)
fig.text(
    0.055,
    0.925,
    "合成训练样本  /  一个运动窗口对应 32 个静止查询点",
    fontsize=21,
    weight="bold",
)
fig.text(
    0.055,
    0.865,
    "浅蓝轮廓表示运动过程，深蓝轮廓对应星标点的最小距离时刻。下方曲线只跟踪该星标点，负值表示穿入车体。",
    fontsize=12,
)
for j, (name, label) in enumerate(
    zip(
        ["t_shape", "long_rectangle", "l_shape", "circle"],
        ["T 形", "长矩形", "L 形", "近似圆形"],
    )
):
    p = np.array(
        yaml.safe_load(
            (root / f"planner_experiments/config/robot_shapes/{name}.yaml").read_text()
        )["footprint"]
    )
    i = np.flatnonzero(
        (shape == j)
        & (split == 0)
        & (x[:, 6] == 0)
        & (x[:, 7] == 1)
        & (y[:, 1] > 0.18)
        & (y[:, 1] < 0.82)
        & (y[:, 0] < -0.01)
        & (abs(x[:, 5]) > 0.5)
        & (x[:, 3] > 0.2)
    )[0]
    pts = x[group == group[i], 8:]
    t = y[i, 1]
    ax = axs[0, j]
    for k, (u, v, theta) in enumerate(
        poses(x[i : i + 1], np.r_[np.linspace(0, 1, 7), t])[0]
    ):
        c, s = np.cos(theta), np.sin(theta)
        b = p @ np.array([[c, s], [-s, c]]) + [u, v]
        ax.fill(
            *b.T,
            facecolor="none",
            edgecolor="#16455f" if k == 7 else "#95c6d4",
            lw=2 if k == 7 else 0.9,
        )
    ax.scatter(*pts.T, s=16, color="#45758c")
    ax.scatter(*x[i, 8:], s=190, marker="*", color="#dd552f", zorder=5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"{label}   ·   组 {group[i]}", fontsize=13)
    ax.set_xticks([])
    ax.set_yticks([])
    ax = axs[1, j]
    u = np.linspace(0, 1, 201)
    states = poses(x[i : i + 1], u)[0]
    static = np.zeros((len(u), 10))
    static[:, :3] = static[:, 3:6] = states
    static[:, 8:] = x[i, 8:]
    ax.plot(u, query(static, 1, p)[:, 0] * 1000, color="#116b78", lw=2)
    ax.axhline(0, color="#8da3af", ls="--")
    ax.scatter(t, y[i, 0] * 1000, color="#dd552f", zorder=5)
    ax.set_title(f"最小值 {y[i,0]*1000:.1f} mm   ·   窗口 {t:.0%}", fontsize=11)
    ax.set_xlabel("归一化时间")
    if j == 0:
        ax.set_ylabel("瞬时距离 (mm)")
for ax in axs.flat:
    for spine in ax.spines.values():
        spine.set_color("#ccdae0")
fig.savefig(sys.argv[2], dpi=145)
