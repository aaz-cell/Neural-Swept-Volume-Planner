"""All numerical panels use stored runs. Vector PDF plus PNG preview."""

from block import *
from stats4 import rows, vec
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.backends.backend_pdf import PdfPages

F = R4 / "figures"
F.mkdir(exist_ok=True)
pdf = PdfPages(F / "mf4.pdf")
colors = ["#165176", "#df7135", "#008574", "#8b5a96", "#b98b23", "#5786aa", "#2d3443"]
plt.rcParams.update(
    {
        "figure.figsize": (7.8, 4.4),
        "axes.prop_cycle": plt.cycler(color=colors),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "axes.axisbelow": True,
        "font.size": 10,
        "pdf.fonttype": 42,
    }
)


def done(name, title, x="", y="", legend=True):
    ax = plt.gca()
    ax.set(title=title, xlabel=x, ylabel=y)
    if legend:
        ax.legend(fontsize=8, frameon=False, ncol=2)
    plt.tight_layout()
    plt.savefig(F / (name + ".png"), dpi=180)
    pdf.savefig()
    plt.close()


fig, ax = plt.subplots(figsize=(9, 4.4))
ax.axis("off")
labels = [
    "01  Bernstein bounds\nObstacle · time · region",
    "02  Seed the minima\nQuadratic or neural",
    "03  Exact witnesses\nWhole polygon + Brent",
    "06  Independent gate\nClearance + dynamics",
    "05  Joint step\nRelinearize or enlarge",
    "04  Local MINCO\nClamp endpoint PVA",
]
for i, label in enumerate(labels):
    x = 0.02 + i % 3 * 0.33
    y = 0.58 if i < 3 else 0.16
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            0.274,
            0.21,
            boxstyle="round,pad=.012",
            facecolor=colors[[0, 1, 0, 2, 0, 0][i]],
            edgecolor="none",
        )
    )
    ax.text(
        x + 0.137,
        y + 0.105,
        label,
        ha="center",
        va="center",
        color="white",
        fontsize=10,
        linespacing=1.6,
    )
for x in [0.309, 0.639]:
    ax.annotate("", (x + 0.027, 0.685), (x, 0.685), arrowprops=dict(arrowstyle="->"))
    ax.annotate("", (x, 0.265), (x + 0.027, 0.265), arrowprops=dict(arrowstyle="->"))
ax.annotate("", (0.818, 0.39), (0.818, 0.56), arrowprops=dict(arrowstyle="->"))
ax.annotate(
    "Re-evaluate changes",
    (0.165, 0.565),
    (0.165, 0.391),
    ha="center",
    arrowprops=dict(arrowstyle="->"),
)
done(
    "01_pipeline",
    "MF4    /    From static obstacles to verified trajectories",
    legend=False,
)
a = data(3)
pred = np.load(R4 / "search.npz")
z = pred["z"]
loss = z[1, :, 0] - a["d"]
ix = np.flatnonzero(
    (loss > 0.007) & (z[8, :, 0] - a["d"] < 1e-5) & (a["u"] > 0.16) & (a["u"] < 0.84)
)[0]
x = a["x"][ix]
name = NAMES[a["info"][ix, 1]]
u = np.linspace(0, 1, 1001)
p = basis(x[19] + u * (x[20] - x[19])) @ x[:18].reshape(6, 3)
co, sn = np.cos(p[:, 2]), np.sin(p[:, 2])
dx, dy = (x[21:23] - p[:, :2]).T
P = sh.Polygon(partition(name)[0])
pts = sh.points(dx * co + dy * sn, dy * co - dx * sn)
d = 1000 * sh.distance(P.boundary, pts) * np.where(sh.contains(P, pts), -1, 1)
for i, which in enumerate([[7, 8], [1, 2]]):
    plt.plot(u, d, label="GEOS body SDF")
    for k in which:
        v = z[k, ix]
        plt.scatter(v[1], 1000 * v[0], s=65, label="T" + str(k), zorder=5)
    plt.scatter(
        u[::125], d[::125], facecolor="none", edgecolor="k", label="Nine samples"
    )
    done(
        ["02_time", "03_discrete"][i],
        f"{name}  /  test query {ix}",
        "Normalized time",
        "Signed distance (mm)",
    )
v = rows("times")
keys = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
plt.bar(
    [f"T{k}" for k in keys],
    [float(v[k]["err_mm"]) for k in keys],
    color=[colors[1] if 6 <= k <= 9 else colors[0] for k in keys],
)
plt.yscale("log")
done(
    "04_correction",
    "Exact distance penalty at the selected time",
    "Method",
    "Mean absolute gap (mm)",
    False,
)
poly, b, parts, _ = partition("L")
for i, l in enumerate(parts):
    for ring in l:
        plt.fill(*ring.T, alpha=0.23, edgecolor="none", color=colors[i % 7])
        plt.plot(*np.vstack([ring, ring[0]]).T, "--", lw=1, color="grey")
plt.plot(
    *np.vstack([poly, poly[0]]).T, lw=2, color=colors[0], label="Physical boundary"
)
plt.scatter(*b[:, :2].T, color=colors[1], label="FPS anchors")
plt.axis("equal")
done("05_contour", "Voronoi cuts and physical contour", "Body x (m)", "Body y (m)")
L = rows("windows")
source = json.loads((R4 / "paired/clear_S_000.json").read_text())
for r in L:
    t = sum(source["t"][: int(float(r["segment"]))])
    plt.plot(
        [t + float(r["start"]), t + float(r["end"])],
        [float(r["obstacle"]) + 0.06 * float(r["region"])] * 2,
        lw=2,
        color=colors[int(float(r["region"])) % 7],
    )
done(
    "06_windows",
    "S_000  /  unresolved leaves by obstacle and region",
    "Time (s)",
    "Obstacle index + region offset",
    False,
)
d = json.loads((R4 / "length/long_20_20_0.json").read_text())
t = np.array(d["t"])
q = np.array(d["q"])
o = np.array(d["o"])
c, j, _ = spline(t, bc0(q), q[1:-1])
a = events(d["name"], c, t, o, 10)
G = jacobian(a, j)
plt.imshow(
    np.linalg.norm(G.reshape(len(a), -1, 3), axis=2),
    aspect="auto",
    cmap="viridis",
    interpolation="nearest",
)
plt.colorbar(label="Row block norm")
done(
    "07_sensitivity",
    "20 segments  /  sensitivity before variable selection",
    "Interior support index",
    "Contact row",
    False,
)
loc = np.load(R4 / "locality.npz")
for key in ["c", "full", "local"]:
    path = (basis(np.linspace(0, 1, 101)) @ loc[key]).reshape(-1, 3)
    plt.plot(
        path[:, 0],
        path[:, 1] * 1e3,
        label={"c": "Original", "full": "Frozen supports", "local": "Clamped PVA"}[key],
    )
plt.axvspan(1.5, 3, alpha=0.07, color=colors[0])
done(
    "08_local",
    "Influence of one 50 mm support displacement",
    "World x (m)",
    "World y (mm)",
)
for row in d["tr"]["E8"]["trace"]:
    plt.barh(
        row["round"],
        row["h"] - row["l"],
        left=row["l"],
        color=colors[row["round"] % 7],
        height=0.55,
    )
done(
    "09_expand",
    "long_20_20_0  /  expansion to global recovery",
    "Segment interval",
    "Round",
    False,
)
raw = rows("last")
methods = "Screen E2 FullFast Fast FastN FastQ".split()


def values(k, col):
    return vec([r for r in raw if r["key"] == k], col)


plt.boxplot(
    [values(k, "ms") for k in methods],
    tick_labels=methods,
    showfliers=True,
    flierprops=dict(markersize=2),
)
done(
    "10_latency",
    "360 fresh long trajectories  /  all attempts",
    "Method",
    "Planning time (ms)",
    False,
)
bottom = np.zeros(len(methods))
for fields, label in [
    ("screen_ms", "Screening"),
    ("features_ms net_ms", "Grid + model"),
    ("search_ms grad_ms", "Exact geometry"),
    ("setup_ms minco_ms chain_ms", "Spline + derivatives"),
    ("qp_ms", "Joint solve"),
    ("verify_ms", "Gate"),
    ("other", "Other incl. optimizer"),
]:
    val = (
        np.array([sum(values(k, j).mean() for j in fields.split()) for k in methods])
        if fields != "other"
        else np.array([values(k, "ms").mean() for k in methods]) - bottom
    )
    assert min(val) > -0.01
    plt.bar(methods, val, bottom=bottom, label=label)
    bottom += val
plt.ylim(0, bottom.max() * 1.58)
done(
    "11_modules",
    "Wall time by module  /  final long-trajectory cohort",
    "Method",
    "Mean time (ms)",
)
for k in methods:
    budgets = np.arange(0, 152, 2)
    plt.plot(
        budgets,
        [
            100 * np.mean((values(k, "ms") <= b) & (values(k, "success") > 0))
            for b in budgets
        ],
        label=k,
    )
done(
    "12_budgets",
    "Post-hoc completion curves  /  all 360 attempts",
    "Time threshold (ms)",
    "Accepted (%)",
)
for k in ["E2", "FullFast", "Fast", "FastQ"]:
    l = values(k, "length")
    dt = values(k, "ms")
    v = [l < 25, (l >= 25) & (l < 50), l >= 50]
    plt.plot([l[i].mean() for i in v], [dt[i].mean() for i in v], ".-", label=k)
done(
    "13_length",
    "Length groups  /  20, 50, 100 segments",
    "Mean trajectory length (m)",
    "Mean time (ms)",
)
for k in ["FullFast", "Fast", "FastN", "FastQ"]:
    ds = [1, 5, 20, 60]

    def avg(key, d):
        return np.mean(
            [
                float(r["ms"])
                for r in raw
                if r["key"] == key and int(r["id"].split("_")[2]) == d
            ]
        )

    plt.plot(ds, [avg("E2", d) / avg(k, d) for d in ds], "o-", label=k)
plt.axhline(1, color="grey", lw=1)
plt.xscale("log")
plt.xticks(ds, list(map(str, ds)))
done(
    "14_density",
    "Speedup relative to E2  /  90 pairs per density",
    "Nominal obstacle density (%)",
    "Time ratio",
)
v = rows("times")
for k in keys:
    r = v[k]
    x = float(r["us"])
    y = float(r["err_mm"])
    plt.scatter(x, y, color=colors[1] if 6 <= k <= 9 else colors[0])
    plt.annotate(
        "T" + str(k),
        (x, y),
        xytext=(3, [-13, 4, 12][k % 3]),
        textcoords="offset points",
        fontsize=8,
    )
plt.xscale("log")
plt.yscale("log")
plt.margins(0.15)
done(
    "15_pareto",
    "Timing versus exact distance error  /  34,344 queries",
    "Mean query time (µs)",
    "Mean absolute gap (mm)",
    False,
)
case = json.loads((R4 / "paired/hard_0.json").read_text())
q = np.array(case["q"])
o = np.array(case["o"])
for key in ["E0", "E11"]:
    path = (
        basis(np.linspace(0, 1.6, 41)) @ np.array(case["tr"][key]["coeff"])
    ).reshape(-1, 3)
    plt.plot(path[:, 0], path[:, 1], label=key)
poly = partition(case["name"])[0]
plt.fill(*poly.T, color=colors[0], alpha=0.12, label="Fixed start")
plt.scatter(*o.T, c="crimson", marker="x", label="Obstacle")
plt.xlim(-0.7, 2)
plt.ylim(-0.7, 0.75)
plt.gca().set_aspect("equal")
done(
    "16_failure",
    "hard_0  /  obstacle inside the fixed start",
    "World x (m)",
    "World y (m)",
)
pdf.close()
