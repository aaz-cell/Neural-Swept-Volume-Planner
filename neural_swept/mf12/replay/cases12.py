"""Display three actual first windows, never infer safety from these samples."""

import hashlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle
from matplotlib.collections import PatchCollection

from protocol import old, load, key, basis, write
from replay12 import OUT, SAFE, coeff, partition, read, check_lock

ROOT = OUT / "figures"
ARM = OUT / "gate_joint_original"
RED, BLUE, GREY = "#b44224", "#146a80", "#c6cfd5"


def sample(c, t, n=1501):
    x = np.linspace(0, np.sum(t), n)
    b = np.r_[0, t.cumsum()]
    i = np.searchsorted(b[1:], x).clip(0, len(t) - 1)
    pose = np.einsum("ij,ijk->ik", basis(x - b[i]), c[i])
    return x, pose


def rotate(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def render(ax, chart, r, title, lookup, specs):
    j = lookup[r["dataset"], r["map"], r["name"]]
    g, records = load(specs[j])
    _, sc = next(v for v in records if key(v[0]) == r["uid"])
    name, q, t, o = sc
    digest = hashlib.sha256(name.encode() + q.tobytes() + t.tobytes() + o.tobytes()).hexdigest()
    if digest != r["init_sha"]:
        raise ValueError(r["uid"])
    body = partition(name)[0]
    u, p = sample(coeff(q, t), t)
    dist = g.distances(body, p)
    center = int(np.argmin(dist))
    low = g.local(p[center, :2])
    span = 1.35 if g.discs else 2.3
    # Render full occupied cells/discs in local map coordinates, cropped at the viewport.
    boxes = []
    for y, x in g.ij[np.max(abs((g.ij[:, ::-1] + .5) * g.r - low), axis=1) < span + g.r]:
        if g.discs:
            boxes.append(Circle(((x + .5) * g.r, (y + .5) * g.r), .5 * g.r))
        else:
            boxes.append(Rectangle((x * g.r, y * g.r), g.r, g.r))
    ax.add_collection(PatchCollection(boxes, facecolor=GREY, edgecolor="#f5f9fb", linewidth=.3))
    ax.add_patch(Rectangle((0, 0), *g.size, fill=False, edgecolor="#283844"))
    clips = [("initial", p, dist, RED)]
    if r["success"] == "1":
        with np.load(ARM / r["archive"], allow_pickle=False) as a:
            c, dt = a[r["record"] + "_c"], a[r["record"] + "_t"]
        if hashlib.sha256(c.tobytes() + dt.tobytes()).hexdigest() != r["coef_sha"]:
            raise ValueError(r["record"])
        u2, p2 = sample(c, dt)
        if np.max(abs(u - u2)) > 1e-7:
            raise ValueError("duration changed")
        clips.append(("released", p2, g.distances(body, p2), BLUE))
    data = []
    for label, poses, clearance, color in clips:
        xy = g.local(poses[:, :2])
        ax.plot(*xy.T, color=color, lw=1.5, ls="--" if label == "initial" else "-")
        angle = poses[center, 2] - g.origin[2]
        outline = body @ rotate(angle).T + xy[center]
        ax.add_patch(Polygon(outline, facecolor=color + "26", edgecolor=color, lw=1.5))
        ax.scatter(*xy[center], color=color, s=10, zorder=6)
        chart.plot(u, 1000 * clearance, color=color, label=label, lw=1.4)
        for i, (s, pose, d) in enumerate(zip(u, poses, clearance)):
            data.append(dict(uid=r["uid"], curve=label, t=s, x=pose[0], y=pose[1], yaw=pose[2],
                             grid_distance_m=d, snapshot=int(i == center)))
    chart.axhline(1000 * SAFE, color="#46515f", lw=.9, ls=":")
    chart.axvline(u[center], lw=.8, color="#a1afbb")
    chart.set_xlim(0, u[-1])
    chart.set_ylim(min(-12, dist.min() * 1000 - 20), 380)
    chart.grid(alpha=.14)
    chart.set_xlabel("Time (s)")
    chart.legend(fontsize=8, loc="upper right", framealpha=.9)
    ax.set_xlim(low[0] - span, low[0] + span)
    ax.set_ylim(low[1] - span, low[1] + span)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10.6, fontweight="bold", loc="left", pad=18)
    ax.text(0., 1.008, f"{r['uid']}  /  {name}", transform=ax.transAxes, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    return data


def main():
    check_lock()
    ROOT.mkdir(exist_ok=True)
    base = {r["uid"]: r for r in read(OUT / "base_joint_original.csv")}
    h = {r["uid"]: r for r in read(OUT / "frozen.csv")}
    g = read(OUT / "gate_joint_original.csv")
    gain = [r for r in g if base[r["uid"]]["success"] == "0" and r["success"] == "1"]
    selected = [
        (next(r for r in gain if r["repair_front"] == "0" and r["name"] == "U"),
         "A   Local insertion · accepted"),
        (next(r for r in gain if r["repair_front"] == "1" and r["dataset"] == "barn"),
         "B   Reconstruction · accepted"),
        (next(r for r in g if r["reason"] == "endpoint" and r["dataset"] == "barn"),
         "C   Fixed boundary · rejected"),
    ]
    specs = list(old.spec())
    lookup = {(d, str(m), n): i for i, (d, m, n) in enumerate(specs)}
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), height_ratios=[2.7, 1.3],
                             layout="constrained")
    data = []
    for i, (record, title) in enumerate(selected):
        record["init_sha"] = h[record["uid"]]["init_sha"]
        data += render(axes[0, i], axes[1, i], record, title, lookup, specs)
    axes[1, 0].set_ylabel("Grid distance (mm)")
    fig.suptitle("MF11  /  Matched first windows   ·   footprint at minimum sampled initial clearance",
                 fontsize=12, fontweight="bold")
    for ext in ("svg", "pdf", "png"):
        fig.savefig(ROOT / ("matched_windows." + ext), dpi=240)
    write(ROOT / "matched_windows.csv", data)
    print([r["uid"] for r, label in selected], flush=True)


if __name__ == "__main__":
    main()
