"""Regenerate figures exclusively from measured rows and stored traces."""

from base import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig = OUT / "figures"
fig.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "figure.figsize": (7, 4.4),
        "axes.axisbelow": True,
    }
)


def save(name, x, y, legend=True):
    plt.xlabel(x)
    plt.ylabel(y)
    if legend:
        plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(fig / (name + ".png"), dpi=165)
    plt.close()


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def ecdf(x, k):
    plt.plot(np.sort(x), np.arange(1, len(x) + 1) / len(x), label=k)


a = np.load(OUT / "data/split3.npz")
p = np.load(OUT / "prediction.npz")
m = p["in_grid"]
y = a["y"][:, 0]
plt.hexbin(y[m], p["E"][m, 0], gridsize=100, bins="log", mincnt=1, cmap="viridis")
plt.colorbar(label="Samples")
plt.plot([-0.2, 1], [-0.2, 1], "r--", lw=1)
save("distance", "Local teacher (m)", "E prediction (m)", False)
for key in ["Top2", "Grid", "E"]:
    m = p["equal_target"]
    ecdf(1e3 * abs(p[key][m, 0] - y[m]), key)
plt.xscale("log")
save("errors", "Absolute error (mm), common target", "Empirical CDF")
for key in ["Top2", "Grid", "E"]:
    m = p["equal_target"] & a["valid"]
    g = p[key][m, 3:5]
    u = a["y"][m, 4:6]
    n = np.linalg.norm(g, axis=1) * np.linalg.norm(u, axis=1)
    j = n > 1e-7
    ecdf(np.degrees(np.arccos(np.clip((g * u).sum(1)[j] / n[j], -1, 1))), key)
plt.xscale("log")
save("angle", "Spatial gradient error (deg), common target", "Empirical CDF")
tm = read("timing")
for src, k in [("cpu", "net"), ("cpu", "geometry"), ("gpu", "gpu_us")]:
    v = sorted(
        (int(r["batch"]), float(r["p50"]))
        for r in tm
        if r["source"] == src and r["metric"] == k
    )
    if v:
        plt.loglog(
            *zip(*v), "o-", label=k if src == "cpu" else "GPU (prepared features)"
        )
save("crossover", "Batch size", "Median time per batch (µs)")
rs = read("raw")
for k in ["E0", "E8", "M2", "Local", "M8", "QGeom"]:
    x, y1 = zip(
        *sorted(
            (int(float(r["vertices"])), float(r["total_ms"]))
            for r in rs
            if r["suite"] == "scale" and r["method"] == k
        )
    )
    plt.loglog(x[::2], np.mean(np.reshape(y1, (-1, 2)), 1), ".-", label=k)
save("complexity", "Polygon vertices (two tasks each)", "Mean planning time (ms)")
summary = {
    (r["method"], r["budget"]): r for r in read("summary") if r["suite"] == "clear"
}
keys = "E0 E2 E8 Local M2 M5 M6 M7 M8 QGeom".split()


def get(k, col, b="long"):
    return float(summary[k, b][col])


for k in keys:
    plt.semilogx(
        [35, 100, 3000],
        [100 * get(k, "success", b) for b in ["fixed", "medium", "long"]],
        ".-",
        label=k,
    )
plt.xticks([35, 100, 3000], ["35", "100", "3000"])
save("budget", "Deadline (ms)", "Passed by deadline (%)")
for i, k in enumerate(keys):
    x = get(k, "mean")
    y1 = get(k, "lower_clearance") * 1000
    plt.scatter(x, y1)
    plt.annotate(
        k,
        (x, y1),
        xytext=(3, 4 if i % 2 else -10),
        textcoords="offset points",
        fontsize=8,
    )
plt.margins(0.15)
save(
    "pareto",
    "Mean planning time (ms)",
    "Mean lower clearance incl. failures (mm)",
    False,
)
keys2 = "Local Grid M2 M5 M6 M7 M8 QGeom".split()
bottom = np.zeros(len(keys2))
for fields, label in [
    ("mask_ms", "Mask"),
    ("lower_ms cache_ms", "Screen"),
    ("feature_ms forward_ms reverse_ms", "Features + net"),
    ("geometry_ms fallback_ms", "Geometry"),
    ("agg_ms assembly_ms smooth_ms", "Objective"),
    ("qp_build_ms qp_solve_ms qp_check_ms", "QP + merit"),
    ("verify_ms", "Gate"),
    ("rest", "Other + repairs"),
]:
    v = (
        np.array([sum(get(k, c) for c in fields.split()) for k in keys2])
        if fields != "rest"
        else np.array([get(k, "mean") for k in keys2]) - bottom
    )
    assert min(v) > -0.01
    plt.bar(keys2, v, bottom=bottom, label=label)
    bottom += v
plt.ylim(0, bottom.max() * 1.65)
save("modules", "Method", "Mean planning time (ms)")
for file in sorted((OUT / "study").glob("*.json")):
    z = json.loads(file.read_text())
    tr = z["trace"]["longM6"]
    if (
        tr["updates"]
        and tr["updates"][0]["accepted"]
        and len(tr["linearization"]["rows"]) >= 3
        and z["name"] in ["L", "T", "U"]
    ):
        break
L = tr["linearization"]
rows = np.array(L["rows"])
q = np.array(L["q"])
o = np.array(z["obs"])
c = evaluate(z["name"], q, np.array(z["dt"]), [], "all", "hard_min", "global").c
poly, b, parts, _ = partition(z["name"])
for i, r in enumerate(rows):
    j = int(r[18]) // 2
    t = r[1] - sum(z["dt"][:j])
    x, y1, h = (t ** np.arange(6)) @ c[j]
    R = np.array([[np.cos(h), np.sin(h)], [-np.sin(h), np.cos(h)]])
    plt.fill(*(poly @ R + [x, y1]).T, alpha=0.12, color="steelblue")
    if r[3] >= 0:
        for loop in parts[int(r[3])]:
            plt.fill(*(loop @ R + [x, y1]).T, alpha=0.24, color="orange")
    plt.arrow(*r[5:7], *(0.12 * r[7:9]), width=0.004, color="darkgreen")
plt.scatter(*o.T, marker="x", color="red", label="Obstacle")
plt.axis("equal")
plt.title(file.stem + " / active contacts at individual times")
save("contacts", "World x (m)", "World y (m)")
step = np.array(tr["updates"][0]["delta"])
_, axes = plt.subplots(1, 2)
for j, ax in enumerate(axes):
    g = rows[:, 9 + j * 3 : 11 + j * 3]
    scale = 0.08 / max(1e-10, np.linalg.norm(g, axis=1).max())
    for v in g:
        ax.arrow(0, 0, *(v * scale), color="steelblue", width=0.001, alpha=0.7)
    ax.arrow(0, 0, *step[3 * j : 3 * j + 2], color="orangered", width=0.002)
    ax.set(xlim=(-0.1, 0.1), ylim=(-0.1, 0.1), aspect="equal", title=f"Support {j+1}")
plt.suptitle(file.stem + " / distance gradients (scaled blue), accepted QP step (red)")
save("directions", "x", "y", False)
for k in keys2:
    v = np.array(z["trace"]["long" + k]["history"])
    if len(v):
        h = v[v[:, 0] == 0, 1]
        if len(h):
            plt.semilogy(np.arange(len(h)) + 1, h, ".-", label=k)
save("convergence", file.stem + " / L-BFGS-B iteration", "Own objective before repair")
print(file.stem)
for k in ["E0", "E8", "Local", "Grid", "M2", "M2cap"]:
    v = sorted(
        (int(float(r["vertices"])), float(r["mean"]))
        for r in read("transfer_summary")
        if r["method"] == k and r["suite"] == "size"
    )
    plt.loglog(*zip(*v), ".-", label=k)
save(
    "size30",
    "Regular polygon vertices (30 paired tasks per size)",
    "Mean planning time (ms)",
)
for b in ["fixed", "long"]:
    data = [r for r in read("holdout_summary") if r["budget"] == b]
    for i, r in enumerate(data):
        plt.scatter(
            float(r["mean"]),
            int(r["won"]),
            marker="o" if b == "fixed" else "^",
            color="teal" if b == "fixed" else "darkorange",
        )
        plt.annotate(
            r["method"],
            (float(r["mean"]), int(r["won"])),
            xytext=(
                {"E8cap": (4, 8), "Gridcap": (4, -13), "Localcap": (5, -1)}.get(
                    r["method"], (3, 4)
                )
                if b == "long"
                else (3, -10 if i % 2 else 4)
            ),
            textcoords="offset points",
            fontsize=8,
        )
plt.margins(0.15)
save(
    "holdout",
    "Mean time (ms), teal 35 ms / orange 3 s",
    "Passed on 420 fresh tasks",
    False,
)
