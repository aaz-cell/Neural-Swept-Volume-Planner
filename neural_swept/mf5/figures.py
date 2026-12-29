from online import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from stats5 import v5

folder = O / "figures"
folder.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.grid": True,
        "grid.alpha": 0.14,
        "figure.figsize": (8, 4.4),
        "pdf.fonttype": 42,
    }
)
colors = ["#195779", "#d25730", "#158369", "#8751aa", "#97742a", "#3760ac", "#8f465a"]
plt.rcParams["axes.prop_cycle"] = matplotlib.cycler(color=colors)
book = PdfPages(folder / "mf5.pdf")


def panel(title, x="", y=""):
    f, ax = plt.subplots(layout="constrained")
    ax.set(title=title, xlabel=x, ylabel=y)
    return ax


def end(name, legend=False):
    if legend:
        plt.legend(frameon=False, fontsize=8)
    f = plt.gcf()
    book.savefig(f)
    f.savefig(folder / (name + ".png"), dpi=175)
    plt.close(f)


keys = ["R0", "Row", "B5", "L2", "L3", "L6", "Policy"]
summary = {(r["split"], r["key"]): r for r in read5("summary")}


def get(k, col, tag="test"):
    return float(summary[tag, k][col] or 0)


rows = [r for r in read5("bench") if r["id"].startswith("test_")]
ax = panel("MF5   /   Learning-guided local repair")
ax.axis("off")
for i, v in enumerate(
    [
        "Initial MINCO",
        "Continuous events",
        "Clamped blocks",
        "Verified output",
        "Whole-body gate",
        "Geometric repair",
    ]
):
    x = 0.17 + i % 3 * 0.33
    y = 0.78 - (i // 3) * 0.55
    ax.text(
        x,
        y,
        v,
        ha="center",
        va="center",
        transform=ax.transAxes,
        bbox=dict(boxstyle="round,pad=.7", fc=colors[0], ec="none"),
        color="white",
    )
ax.text(
    0.83,
    0.51,
    "Window / seed / action",
    bbox=dict(boxstyle="round,pad=.55", fc=colors[2], ec="none"),
    ha="center",
    color="white",
)
for x, y, dx, dy in [
    (0.31, 0.78, 0.04, 0),
    (0.64, 0.78, 0.04, 0),
    (0.83, 0.69, 0, -0.09),
    (0.83, 0.42, 0, -0.09),
    (0.69, 0.23, -0.04, 0),
    (0.36, 0.23, -0.04, 0),
    (0.5, 0.31, 0, 0.34),
]:
    ax.annotate("", (x + dx, y + dy), (x, y), arrowprops=dict(arrowstyle="->", lw=1.6))
ax.text(0.48, 0.49, "Retry on failure", ha="right")
end("01_pipeline")


def display(i):
    scene, _ = make5("test", i)
    name, q, t, o = scene
    c, a = initial(scene, Counter())
    rec = json.loads((O / "bench" / f"test_{i}.json").read_text())
    return scene, c, a, rec["traces"]


init_models()
scene, c, a, tr = display(4)
name, q, t, o = scene
l = Lift(t, windows(a, t, 1))
ctx = context(scene, c, a)
ax = panel("Contact–support graph   /   U shape", "Node order", "")
E = np.linalg.norm(l.grad(a).reshape(len(a), -1, 3), axis=2)
for i, j in zip(*np.where(E > 0.01)):
    ax.plot(
        [i / max(1, len(a) - 1), j / max(1, len(l.ids) - 1)],
        [1, 0],
        lw=0.2 + 1.6 * E[i, j],
        alpha=0.36,
        color=colors[0],
    )
for j, n in enumerate([len(l.ids), len(a)]):
    ax.scatter(np.linspace(0, 1, n), np.full(n, j), s=35, color=colors[1 + j], zorder=3)
ax.set_yticks([0, 1], ["Supports", "Events"])
end("02_graph")


def line(ax, z, t, label, **kw):
    p = (basis(t[:, None] * np.linspace(0, 1, 80)) @ z).reshape(-1, 3)
    ax.plot(*p[:, :2].T, label=label, **kw)


def trajectory(i, title, file):
    (name, q, t, o), c, a, tr = display(i)
    z = np.array(tr["L2"]["coeff"])
    ax = panel(title, "x (m)", "y (m)")
    line(ax, c, t, "Initial", ls="--")
    line(ax, z, t, "MLP + repair")
    r = a[a[:, 8].argmin()]
    i = int(r[22])
    for v, col in zip([c, z], colors):
        p = basis(r[7]) @ v[i]
        ax.fill(*(partition(name)[0] @ rot(-p[2]) + p[:2]).T, alpha=0.17, color=col)
    ax.scatter(*o.T, marker="x", color="black", label="Obstacle")
    ax.axis("equal")
    end(file, True)


trajectory(4, "Accepted repair   /   U shape", "03_repair")
ax = panel("Candidate ranges   /   clamped at knots", "Knot", "Window")
for w in range(10):
    for lo, hi in windows(a, t, w):
        ax.barh(w, hi - lo, left=lo, color=colors[w % 7])
ax.set_yticks(range(10), [f"W{i}" for i in range(10)])
end("04_blocks")
with torch.no_grad():
    one = proposal("one", scene, c, a, l, ctx, Counter())[0][0]
    many = proposal("three", scene, c, a, l, ctx, Counter())[0]
ax = panel(
    "Single-head warm start   /   support displacements", "Knot", "Change (m or rad)"
)
for u, label in zip(one.T, ["x", "y", "yaw"]):
    ax.plot(l.ids, u, "o-", label=label)
end("05_delta", True)
ax = panel("One versus three proposals   /   before correction", "x (m)", "y (m)")
for j, x in enumerate([one, *many]):
    line(
        ax,
        l.add(c, x),
        t,
        "Single" if not j else f"Head {j}",
        ls="--" if not j else "-",
    )
ax.scatter(*o.T, color="black", marker="x")
end("06_proposals", True)
oracle = read5("ceilings")
ax = panel(
    "Oracle study   /   96 scenes, 3 timing repeats",
    "Mean latency (ms)",
    "Strict success (%)",
)
for k in ["Fixed", "Window", "Warm", "Solver", "Joint", "Safe"]:
    rr = [r for r in oracle if r["family"] == k]
    x, y = v5(rr, "ms").mean(), v5(rr, "success").mean() * 100
    ax.scatter(x, y)
    ax.annotate(k, (x, y), xytext=(3, 5), textcoords="offset points")
ax.margins(0.2)
end("07_oracle")
ax = panel(
    "Independent gate history   /   test 1",
    "Verification index",
    "Clearance lower bound (mm)",
)
for k in ["R0", "L2", "L3", "Row", "L6"]:
    arr = np.array(display(1)[3][k]["trace"])
    ax.plot(np.arange(1, len(arr) + 1), 1000 * arr[:, 0], marker="o", label=k)
ax.axhline(90, ls="--", color="black")
end("08_convergence", True)
ax = panel(
    "Clearance and latency   /   all attempts", "Latency (ms)", "Lower bound (mm)"
)
for k in ["R0", "L2", "Policy"]:
    rr = [r for r in rows if r["key"] == k]
    ax.scatter(v5(rr, "ms"), 1000 * v5(rr, "lower"), s=10, alpha=0.45, label=k)
ax.axhline(90, ls="--", color="black")
end("09_clearance", True)
ax = panel("Post-hoc budget curve   /   test", "Budget (ms)", "Strict success (%)")
for k in keys:
    rr = [r for r in rows if r["key"] == k]
    ts = np.arange(1, 81)
    ax.plot(
        ts,
        [100 * np.mean((v5(rr, "ms") <= v) & (v5(rr, "success") > 0)) for v in ts],
        label=k,
    )
end("10_budget", True)
for col, metric, title, file in [
    ("n", "ms", "Mean latency (ms)", "11_length"),
    ("density", "success", "Strict success fraction", "12_density"),
]:
    ax = panel(
        "Test set   /   " + title,
        "Segments" if col == "n" else "Nominal obstacle density",
        title,
    )
    for k in keys:
        rr = [r for r in rows if r["key"] == k]
        x = np.unique(v5(rr, col))
        ax.plot(
            x, [v5(rr, metric)[v5(rr, col) == i].mean() for i in x], marker=".", label=k
        )
    end(file, True)
ax = panel("Wall time   /   non-overlapping components", "Method", "Mean latency (ms)")
bottom = np.zeros(len(keys))
for col, label in [
    ("verify_ms", "Verification"),
    ("network_ms", "Forward"),
    ("graph_ms", "Graph + encoding"),
    ("solve_ms", "MF5 projection"),
    ("ms", "Other incl. legacy solver"),
]:
    y = np.array([get(k, col) for k in keys])
    y = y - bottom if col == "ms" else y
    ax.bar(keys, y, bottom=bottom, label=label)
    bottom += y
ax.set_ylim(0, 18)
end("13_modules", True)
ax = panel(
    "Generalization   /   joint shifts in shape, length and density",
    "",
    "Strict success (%)",
)
for i, tag in enumerate(["test", "ood"]):
    ax.bar(
        np.arange(len(keys)) + 0.36 * i,
        [100 * get(k, "success", tag) for k in keys],
        width=0.36,
        label=tag,
    )
ax.set_xticks(np.arange(len(keys)) + 0.18, keys)
end("14_shift", True)
trajectory(1, "Rejected repair   /   opposing obstacles", "15_failure")
ax = panel(
    "Fresh seeds   /   intermediate verification ablation", "", "Mean latency (ms)"
)
raw = read5("confirm")
for i, sk in enumerate(["0", "1"]):
    ks = ["R0", "Row", "Greedy", "L2", "Blind", "Policy"]
    ax.bar(
        np.arange(len(ks)) + 0.38 * i,
        [
            np.mean(
                [
                    float(r["ms"])
                    for r in raw
                    if r["split"] == "ood" and r["key"] == k and r["skip"] == sk
                ]
            )
            for k in ks
        ],
        width=0.38,
        label=["Always verify", "Skip witnessed failures"][i],
    )
ax.set_xticks(np.arange(len(ks)) + 0.19, ks)
end("16_witness", True)
book.close()
