"""Draw the three independently checked Nav2 barriers. No planner inputs."""

from pathlib import Path
import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.colors import ListedColormap
import numpy as np

from barrier11 import tasks, verify, winding, W, PITCH, RADIUS, E


def draw(raw, table, dest):
    filled, pairs = tasks(raw, table)
    rings = json.loads(Path(__file__).with_name("rings11.json").read_text())
    covered = verify(filled, pairs, rings)
    colors = ["#00796f", "#be461a", "#2f55a4"]
    d = "#132a3a"
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": d,
            "axes.labelcolor": d,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(figsize=(10, 5.3))
    ax = fig.add_axes([0.055, 0.095, 0.43, 0.815])
    raster = np.zeros((W, W))
    for x, y in filled:
        raster[y, x] = 1
    ax.imshow(
        raster,
        extent=(0, W, 0, W),
        origin="lower",
        interpolation="none",
        cmap=ListedColormap(["#ffffff", "#cbd5dc"]),
    )
    ax.set(xlim=(138, 257), ylim=(141, 260))
    ticks = [140, 160, 180, 200, 220, 240]
    vals = [str(round(float(PITCH) * c - 10)) for c in ticks]
    ax.set_xticks(ticks[1:], vals[1:])
    ax.set_yticks(ticks[1:], vals[1:])
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)", labelpad=-2)
    ax.set_title(
        "A   Occupied cells and forbidden chains",
        loc="left",
        weight="bold",
        pad=11,
        fontsize=12,
    )
    for i, r in enumerate(rings):
        pts = np.array(r + [r[0]])
        ax.plot(*pts.T, marker="o", ms=4, linewidth=2, color=colors[i], alpha=0.96)
        location = np.mean(r, axis=0)
        ax.text(
            *location,
            str(i + 1),
            ha="center",
            va="center",
            color=colors[i],
            size=16,
            weight="bold",
            bbox={"fc": "white", "lw": 0, "pad": 1},
        )
    j, a, b = pairs[0]
    for pos, tag in zip([a, b], ["S", "G"]):
        x, y = np.array(pos) + 0.5
        ax.scatter(x, y, marker="*", s=150, color=d, zorder=5, edgecolor="white")
        ax.annotate(
            tag,
            (x, y),
            xytext=(-11, 4),
            textcoords="offset points",
            color=d,
            weight="bold",
            fontsize=11,
        )
    ax.text(
        0.50, 0.034, "S, G    query 0", ha="center", transform=ax.transAxes, fontsize=9
    )
    ax = fig.add_axes([0.545, 0.505, 0.43, 0.394])
    ax.set_title(
        "B   Why crossing violates the 90 mm margin",
        loc="left",
        weight="bold",
        fontsize=12,
        pad=13,
    )
    longest = max(
        sum((x - y) ** 2 for x, y in zip(a, b))
        for r in rings
        for a, b in zip(r, r[1:] + r[:1])
    )
    assert longest == E**2
    h = float(PITCH) * E / 2
    radius = float(RADIUS)
    ax.set(xlim=(-0.614, 0.614), ylim=(-0.292, 0.31), aspect="equal")
    ax.add_patch(Circle((0, 0), radius, ec=colors[0], lw=1.3, fc="#ddf0ea"))
    ax.plot([-h, h], [0, 0], lw=1, color=d, ls="--")
    ax.scatter([-h, h], [0, 0], marker="s", s=48, color=colors[1])
    ax.scatter([0], [0], marker="+", s=60, color=d)
    for x in [-h, h]:
        ax.text(x, 0.044, "corner", ha="center", fontsize=9)
    ax.annotate(
        "gap\n< 80.765 mm",
        xy=((radius + h) / 2, 0),
        xytext=(0.432, -0.19),
        fontsize=9,
        color=colors[1],
        ha="center",
        arrowprops=dict(arrowstyle="->", color=colors[1]),
    )
    ax.text(0, 0.126, "inscribed disc", ha="center", color=colors[0], weight="bold")
    ax.text(0, -0.093, "r ≥ 294.2356 mm", ha="center", fontsize=9)
    ax.text(0, -0.214, "at midpoint", ha="center", fontsize=8)
    ax.annotate(
        "",
        xy=(-h, 0.236),
        xytext=(h, 0.236),
        arrowprops=dict(arrowstyle="<->", color=d),
    )
    ax.text(
        0,
        0.24,
        "750 mm",
        ha="center",
        va="center",
        bbox=dict(fc="white", lw=0, pad=1.6),
        fontsize=9,
    )
    ax.axis("off")
    ax = fig.add_axes([0.56, 0.182, 0.40, 0.182])
    ax.set_title(
        "C   Endpoint winding numbers differ",
        loc="left",
        weight="bold",
        fontsize=12,
        pad=13,
    )
    ax.set_facecolor("#eef1f4")
    out = []
    for k, r in enumerate(rings):
        n = 0
        for j, p, q in pairs:
            a, b = winding(r, p), winding(r, q)
            out.append(
                dict(query=j, chain=k + 1, start=a, goal=b, separated=int(a != b))
            )
            if a != b:
                n += 1
                ax.fill_between([j, j + 0.9], k + 0.08, k + 0.92, color=colors[k], lw=0)
        ax.text(
            50.7,
            k + 0.5,
            str(n),
            ha="left",
            va="center",
            color=colors[k],
            weight="bold",
        )
    ax.set(xlim=(0, 50), ylim=(3, 0))
    ax.set_yticks([0.5, 1.5, 2.5], ["1", "2", "3"])
    ax.set_xticks([i + 0.45 for i in [0, 10, 20, 30, 40, 49]], [0, 10, 20, 30, 40, 49])
    ax.set_xlabel(
        f"Query ID    /    {len(covered)} of 50 separated by at least one chain",
        labelpad=6,
    )
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    dest.mkdir(parents=True, exist_ok=True)
    for ext in ["svg", "pdf", "png"]:
        fig.savefig(dest / ("18_barrier." + ext), dpi=300)
    with (dest / "18_barrier.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=out[0])
        w.writeheader()
        w.writerows(out)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=Path("results/mf10/raw"))
    ap.add_argument("--table", type=Path, default=Path("results/mf10/points.csv"))
    ap.add_argument(
        "--dest",
        type=Path,
        default=Path(os.environ.get("MF11_OUT", "results/mf11")) / "figures",
    )
    args = ap.parse_args()
    draw(args.raw, args.table, args.dest)
