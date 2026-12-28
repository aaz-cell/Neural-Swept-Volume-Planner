"""Plots from raw trajectory, contact, timing and convergence records."""

import csv, json, sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from regions2 import partition, np
from engine import F, evaluate
from solver import sample
from run import dump

d = Path(sys.argv[1])
figs = d / "figures"
figs.mkdir(exist_ok=True)
s = json.loads((d / "summary.json").read_text())
runs = list(csv.DictReader((d / "runs.csv").open()))
blue = "#345c98"
red = "#c64632"
green = "#008472"
gold = "#da952e"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "font.size": 10,
        "axes.labelcolor": "#344051",
        "axes.titlecolor": "#132b4b",
        "figure.dpi": 120,
    }
)


def save(f, name):
    f.tight_layout()
    f.savefig(figs / (name + ".png"), dpi=160, bbox_inches="tight")
    plt.close(f)


def axes(a):
    a.set_aspect("equal")
    a.autoscale()
    a.set_xlabel("x (m)")
    a.set_ylabel("y (m)")


def draw(a, name, selected=None, miss=None):
    p, b, parts, _ = partition(name)
    for k, loops in enumerate(parts):
        color = (
            plt.cm.tab10(k)
            if selected is None
            else (red if miss[k] else green if selected[k] else "#d8e1ec")
        )
        for poly in loops:
            a.add_patch(Polygon(poly, facecolor=color, alpha=0.56, edgecolor="white"))
        x, y, r = b[k]
        if selected is None:
            a.add_patch(Circle((x, y), r, fill=False, color=color, lw=1.2))
        a.text(
            x,
            y,
            str(k),
            ha="center",
            va="center",
            fontsize=9,
            bbox=dict(fc="white", ec="none", alpha=0.72, pad=0.5),
        )
    a.add_patch(Polygon(p, fill=False, color="#293953", lw=1.1))
    axes(a)


def world(q, p):
    x, y, t = q
    c, h = np.cos(t), np.sin(t)
    return p @ np.array([[c, h], [-h, c]]) + [x, y]


f, axs = plt.subplots(1, 3, figsize=(12, 4.6))
for a, name in zip(axs, ["L", "T", "comb"]):
    draw(a, name)
    a.set_title(name + "  |  cells and bounding circles")
save(f, "01_footprints")
# Choose a recorded witness and keep its exact sample identifiers.
examples = {}
curves = {}
best = -1
change = -1
fallback = None
for file in sorted((d / "raw").glob("*.json")):
    z = json.loads(file.read_text())
    name = z["name"]
    for k, t in z["runs"].items():
        if k.startswith("long") and t["history"]:
            curves.setdefault(k[4:], []).append(
                [h[1] for h in t["history"] if h[0] == 0]
            )
    with np.load(file.with_suffix(".npz")) as data:
        u = data["adaptive"]
        top = data["top2"]
        a = u[:, :, :8]
        missed = (top[:, :, :8, F.selected] == 0) & (a[:, :, :, F.d] <= 0.09)
        score = (
            missed.sum(2)
            + ((a[:, :, :, F.factor] != 0).sum(2) >= 2) * 2
            + (name == "L") * 0.25
        )
        if missed.any() and score[missed.any(2)].max() > best:
            val = np.where(missed.any(2), score, -1)
            i, j = np.unravel_index(val.argmax(), val.shape)
            best = val[i, j]
            example = (
                file.stem,
                z,
                i,
                j,
                a[i, j],
                top[i, j, :8],
                missed[i, j],
                data["coeff"],
            )
        if fallback is None:
            fallback = (file.stem, z)
        if (
            name in ["L", "T", "long"]
            and u[:, :, 8, F.d].min() <= 0
            and not z["runs"]["longE8"]["failures"]
        ):
            delta = np.linalg.norm(np.array(z["q"]) - z["runs"]["longE8"]["q"])
            if delta > change:
                change = delta
                trajectory = (file.stem, z)
key, z, i, j, a, top, miss, c = example
name = z["name"]
o = np.array(z["obstacles"])[j]
dt = z["dt"][i // 2]
examples.update(
    case=key, window=int(i), obstacle=int(j), missed=np.flatnonzero(miss).tolist()
)
t = np.linspace(i % 2 * dt / 2, (i % 2 + 1) * dt / 2, 81)
poses = np.vander(t, 6, increasing=True) @ c[i // 2]
cs = np.cos(poses[:, 2])
sn = np.sin(poses[:, 2])
dx, dy = (o - poses[:, :2]).T
path = np.c_[cs * dx + sn * dy, cs * dy - sn * dx]
f, axs = plt.subplots(1, 2, figsize=(9, 4.6))
for ax, m, title in zip(axs, [top, a], ["Top-2", "Adaptive"]):
    draw(
        ax, name, m[:, F.selected] > 0, miss if title == "Top-2" else np.zeros(8, bool)
    )
    ax.plot(*path.T, color="#121c2e", lw=2)
    ax.scatter(*path[-1], marker="x", c="black")
    ax.set_title(f"{title}  |  {int(m[:,F.selected].sum())} selected")
f.suptitle(
    f"{key}  /  window {i}, point {j}     Green = selected    Red = missed danger"
)
save(f, "02_selection_miss")
f, ax = plt.subplots(figsize=(6.6, 4.6))
ax.bar(
    np.arange(8) - 0.18,
    a[:, F.d],
    width=0.36,
    color=np.where(miss, red, blue),
    label="Numerical local minimum",
)
ax.bar(
    np.arange(8) + 0.18,
    a[:, F.lower],
    width=0.36,
    color=gold,
    label="Circle lower bound",
)
ax.axhline(0.09, color=green, ls="--", label="90 mm target")
ax.set(
    xlabel="Region ID",
    ylabel="Distance (m)",
    title=key + "   |   Top-2 omissions in red",
)
ax.legend(fontsize=8)
save(f, "03_witness")
f, ax = plt.subplots(figsize=(5.5, 5))
idx = np.flatnonzero(a[:, F.factor] != 0)
vectors = a[idx, F.x : F.y + 1] * a[idx, F.factor, None]
for k, g in zip(idx, vectors):
    ax.quiver(
        0,
        0,
        *g,
        angles="xy",
        scale_units="xy",
        scale=1,
        color=plt.cm.tab10(k),
        label=f"Cell {k} at {a[k,F.t]:.3f} s",
    )
total = vectors.sum(0)
ax.quiver(
    0,
    0,
    *total,
    angles="xy",
    scale_units="xy",
    scale=1,
    color="black",
    label="Sum",
    width=0.012,
)
lim = 1.35 * np.max(np.abs(np.vstack([vectors, total]))) + 1e-6
ax.set(
    xlim=(-lim, lim),
    ylim=(-lim, lim),
    xlabel="x component",
    ylabel="y component",
    title="Translation descent contributions",
)
ax.legend(fontsize=8)
ax.set_aspect("equal")
ax.grid(alpha=0.2)
save(f, "04_descent")
key, z = trajectory if change >= 0 else fallback
examples["sweep_case"] = key
dump(figs / "sources.json", examples)
f, axs = plt.subplots(2, 1, figsize=(8, 7), sharex=True, sharey=True)
for ax, q, label, color in zip(
    axs, [z["q"], z["runs"]["longE8"]["q"]], ["Initial", "Multi-active"], [blue, green]
):
    body = partition(z["name"])[0]
    v = evaluate(
        z["name"], q, z["dt"], z["obstacles"], "all", "hard_min", "verify", steps=128
    )
    poses = sample(v.c, np.array(z["dt"]), 33).reshape(-1, 3)
    for point in poses:
        ax.add_patch(Polygon(world(point, body), fc=color, ec="none", alpha=0.045))
    for point in poses[::24]:
        ax.add_patch(Polygon(world(point, body), fill=False, ec=color, alpha=0.75))
    ax.plot(*poses[:, :2].T, color=color)
    ax.scatter(*np.array(z["obstacles"]).T, marker="x", c=red, s=45)
    ax.set_title(f"{key}   |   {label}    min = {v.r[:,:,8,F.d].min()*1000:.1f} mm")
    axes(ax)
save(f, "05_sweep")
f, ax = plt.subplots(figsize=(6, 4))
a = s["selection"][-1]
ax.bar(range(9), [a["k" + str(i)] for i in range(9)], color=green)
ax.set(
    title="Adaptive routing on initial trajectories",
    xlabel="K",
    ylabel="Window-point pairs",
)
save(f, "06_histogram")
f, ax = plt.subplots(figsize=(6, 4))
for v in s["selection"]:
    x, y = v["mean_k"], 100 * v["recall"]
    ax.scatter(x, y, s=70, c=green if v["mode"] == "adaptive" else blue)
    ax.annotate(v["mode"], (x, y), xytext=(3, -13), textcoords="offset points")
ax.set(
    title="Danger recall vs. routed regions",
    xlabel="Mean K",
    ylabel="Recall (%)",
    ylim=(45, 104),
    xlim=(0.5, 8.8),
)
save(f, "07_recall")
f, axs = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, b in zip(axs, ["fixed", "long"]):
    for i, v in enumerate(x for x in s["planner"] if x["budget"] == b):
        x, y = v["total_ms"], v["success"] * 100
        ax.scatter(x, y, c=green if i == 8 else blue)
        ax.annotate(
            v["method"],
            (x, y),
            xytext=(3, 5 if i % 2 else -10),
            textcoords="offset points",
            fontsize=8,
        )
    ax.margins(0.12, 0.2)
    ax.set(xlabel="Mean elapsed (ms)", ylabel="Success (%)", title=b + " budget")
save(f, "08_success")
methods = [v["method"] for v in s["planner"] if v["budget"] == "long"]
f, ax = plt.subplots(figsize=(9, 4))
ax.boxplot(
    [
        [
            float(v["clearance"]) * 1000
            for v in runs
            if v["method"] == m and v["budget"] == "long"
        ]
        for m in methods
    ],
    showfliers=False,
)
ax.set_xticks(range(1, len(methods) + 1), methods)
ax.axhline(0, color=red, ls="--")
ax.axhline(90, color=green, ls=":")
ax.set(
    title="Full-body clearance, including failed trials (outlier markers hidden)",
    ylabel="Distance (mm)",
)
save(f, "09_clearance")
f, ax = plt.subplots(figsize=(8, 4.5))
for k in methods:
    seq = [v for v in curves[k] if v]
    v = np.array([np.pad(x, (0, 60 - len(x)), mode="edge") for x in seq])
    ax.plot(np.median(v, 0), label=k, alpha=0.85)
ax.set(
    title="First L-BFGS solve | last accepted cost carried forward",
    yscale="log",
    xlabel="Accepted iteration (zero indexed)",
    ylabel="Median objective within method",
)
ax.legend(ncol=5, fontsize=8)
save(f, "10_convergence")
f, ax = plt.subplots(figsize=(10, 5))
base = np.zeros(len(methods))
for i, key in enumerate(
    "mask bound routing minco net exact fallback backward verify diagnostic other".split()
):
    v = np.array([x[key + "_ms"] for x in s["planner"] if x["budget"] == "long"])
    ax.bar(methods, v, bottom=base, label=key, color=plt.cm.tab20(i))
    base += v
ax.legend(ncol=3, fontsize=8)
ax.set(title="Mean elapsed time, long budget", ylabel="ms")
save(f, "11_timing")
