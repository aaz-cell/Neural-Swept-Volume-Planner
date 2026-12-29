from online8 import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

D = O / "figures"
D.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 105,
        "axes.prop_cycle": plt.cycler(
            color=["#16697a", "#db6539", "#559955", "#8059a5", "#138dc4"]
        ),
    }
)
pdf = PdfPages(D / "study.pdf")


def fig(title):
    f, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    ax.set_title(title, loc="left", fontweight="bold", pad=12)
    return ax


def savefig(name):
    f = plt.gcf()
    for suffix in ["svg", "png"]:
        f.savefig(D / (name + "." + suffix), dpi=190)
    pdf.savefig(f)
    plt.close(f)


def path(st):
    t = st.sc[2]
    return (basis(t[:, None] * np.linspace(0, 1, 25)) @ st.c).reshape(-1, 3)


def draw(ax, st, label):
    p = path(st)
    ax.plot(*p[:, :2].T, label=label)
    ax.set_aspect("equal")


def base(ax, st):
    ax.scatter(*st.sc[-1].T, c="#c61a40", marker="x", s=26)
    draw(ax, st, "Input")


def endstate(st, a):
    return attempt(st, a, Counter())[0]


a = fig("MF8   /   Policy and independent verification")
a.axis("off")
for h, label in enumerate(
    [
        "Full-body events",
        "Local Jacobian",
        "Action pair",
        "MINCO update",
        "G5 verification",
        "Accept or retry",
    ]
):
    x = 0.14 + 0.35 * (h % 3 if h < 3 else 5 - h)
    y = 0.72 if h < 3 else 0.3
    a.text(
        x,
        y,
        label,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=.8", fc="#daeef0", ec="#16697a"),
    )
    if h:
        a.annotate(
            "", (x, y), (last), arrowprops=dict(arrowstyle="->", shrinkA=60, shrinkB=60)
        )
    last = x, y
savefig("01-framework")
st = begin(scene7("hard", 3)[0], Counter())
a = fig("Twelve first steps on one input")
base(a, st)
for k in range(12):
    d, l = st.move(k, Counter())
    draw(a, advance(st, d, l, Counter()), "A" + str(k))
a.legend(ncol=5, fontsize=8)
savefig("02-menu")
for name, arr in [
    ("03-Success", mat("hard", "success").T),
    (
        "04-Jaccard",
        np.array(
            [
                float(r["success"])
                for r in table("action_overlap")
                if r["split"] == "hard"
            ]
        ).reshape(12, 12),
    ),
    (
        "05-Conditional",
        np.array(
            [
                float(r["p"])
                for r in table("conditional_success")
                if r["split"] == "hard"
            ]
        ).reshape(12, 12),
    ),
]:
    a = fig(name + "  /  MF7 hard")
    plt.colorbar(a.imshow(arr, aspect="auto", vmin=0, vmax=1, cmap="viridis"), ax=a)
    a.set_ylabel("First action")
    a.set_xlabel("Scene" if name.startswith("03") else "Second action")
    savefig(name)
a = fig("Frozen subset coverage   /   share of full menu")
for sp in ["train", "val", "hard", "ID"]:
    v = [int(r["hits"]) for r in table("subset_coverage") if r["split"] == sp]
    a.plot(range(1, 13), np.array(v) / v[-1], ".-", label=sp)
a.legend()
savefig("06-subsets")
oracle = [r for r in table("oracle") if r["success"] == "1"]
a = fig("Rescued cases among four menu failures   /   MF7 hard")
for key in sorted(set(r["alg"] for r in oracle)):
    a.plot(
        [1, 2, 4, 8, 12, 16, 32, 64, 128],
        [
            len(set(r["seed"] for r in oracle if r["alg"] == key and int(r["h"]) < k))
            for k in [1, 2, 4, 8, 12, 16, 32, 64, 128]
        ],
        ".-",
        label=key,
    )
a.set_xscale("log", base=2)
a.legend()
savefig("07-oracle")
a = fig("Successful sampled parameters   /   selected hard failures")
a.scatter(
    [float(r["a2"]) for r in oracle],
    [float(r["a7"]) for r in oracle],
    c=[int(r["id"]) for r in oracle],
)
a.set_xlabel("Yaw weight code")
a.set_ylabel("Trust code")
savefig("08-parameters")
for name, modes in [
    ("09-yaw", [(center.copy(), "P9") for _ in range(3)]),
    ("11-null", [(center, "P9"), (center, "smooth")]),
    ("12-near", [(center, "smooth"), (center, "svd")]),
]:
    a = fig(name + "   /   first steps")
    base(a, st)
    for k, (x, mode) in enumerate(modes):
        if name.startswith("09"):
            x[2] = k / 2
        d, l = step(st, x, Counter(), mode)
        draw(a, advance(st, d, l, Counter()), mode + str(x[2]))
    a.legend()
    savefig(name)
a = fig("Contact Jacobian singular values")
for r in table("tests"):
    a.semilogy(json.loads(r["spectrum"]), alpha=0.55)
savefig("10-spectrum")
rows = table("summary")


def data(sp, tag="main"):
    return {r["method"]: r for r in rows if r["tag"] == tag and r["split"] == sp}


keys = ["B7", "B9", "M8", "M9", "M11"]
for name, sps in [
    ("13-pairs", ["ID", "hard", "Conflict"]),
    ("15-shape", ["Shape", "Polygon", "Scale"]),
    ("16-layout", ["Topology", "Density", "Length", "Combined"]),
]:
    a = fig("Success at 35 ms   /   " + name)
    for h, k in enumerate(keys):
        a.bar(
            np.arange(len(sps)) + (h - 2) * 0.15,
            [int(data(sp)[k]["hits"]) / int(data(sp)[k]["n"]) for sp in sps],
            0.145,
            label=k,
        )
    a.set_xticks(range(len(sps)), sps)
    a.legend(ncol=5)
    a.set_ylim(0, 1.16)
    savefig(name)
a = fig("Cooperative budget   /   300 scenarios")
for k in keys:
    v = sorted(
        (int(r["cap"]), int(r["hits"]) / 300)
        for r in rows
        if r["tag"] == "clock" and r["split"] == "ALL" and r["method"] == k
    )
    a.plot(*zip(*v), ".-", label=k)
a.legend()
a.set_xlabel("ms")
savefig("17-budget")
a = fig("Mean latency vs accepted trajectories   /   35 ms")
for k, r in data("ALL").items():
    x = float(r["ms"])
    y = int(r["hits"])
    a.scatter(x, y)
    a.annotate(k, (x, y))
savefig("18-latency")
a = fig("Mean online time (ms)")
bottom = np.zeros(len(keys))
for metric in ["events", "verify", "generate", "features", "inference", "other"]:
    v = np.array(
        [float(data("ALL")[k][metric if metric != "other" else "ms"]) for k in keys]
    )
    if metric == "other":
        v -= bottom
    a.bar(keys, v, bottom=bottom, label=metric)
    bottom += v
a.legend(ncol=3)
savefig("19-components")
cases = []


def animate(code, sc, states, desc):
    frames = []
    for h, (z, label) in enumerate(states):
        a = fig(code + "   /   " + desc + "   /   " + label)
        base(a, states[0][0])
        draw(a, z, label)
        p = path(z)
        idx = np.argmin(np.linalg.norm(p[:, None, :2] - sc[-1], axis=2).min(1))
        poly = partition(sc[0])[0] @ rot(p[idx, 2]).T + p[idx, :2]
        a.fill(*poly.T, alpha=0.3)
        a.legend()
        f = a.figure
        f.canvas.draw()
        frames.append(Image.fromarray(np.array(f.canvas.buffer_rgba())).convert("RGB"))
        if h == len(states) - 1:
            savefig(code)
        else:
            plt.close(f)
    frames[0].save(
        D / (code + ".gif"),
        save_all=True,
        append_images=frames[1:],
        duration=750,
        loop=0,
    )
    cases.append(dict(code=code, description=desc, steps=len(states)))


full = table("full")
groups = {}
for r in full:
    groups.setdefault((r["split"], int(r["id"])), {})[r["method"]] = r
for code, key in [
    ("A", "B0"),
    ("B", "M8"),
    ("D", "M5"),
    ("14-E", "M9"),
    ("F", "M9"),
    ("20-G", "M11"),
]:
    for (sp, k), g in groups.items():
        ok = lambda key: g[key]["success"] == "1"
        if not {
            "A": ok("B0"),
            "B": ok("M8") and not ok("B7"),
            "D": int(g["M5"]["new"]) < int(g["M1"]["new"]) and ok("M5"),
            "14-E": ok("M9") and g["M9"]["source"] == "end" and not ok("M8"),
            "F": sp == "Polygon" and ok("M9"),
            "20-G": not any(map(ok, g)),
        }[code]:
            continue
        sc, m, _ = scene8(sp, k)
        trace = []
        r, _ = solve8(sc, key, record=trace)
        states = [(trace[0][0], "start")] + [
            (v, f"try {h+1} step {u+1}")
            for h, (_, steps, _, _) in enumerate(trace)
            for u, (_, _, v) in enumerate(steps)
        ]
        if len(states) > 1:
            animate(code, sc, states, f"{sp} {k} {key} {r['reason']}")
            break
r = oracle[0]
sc, _, _ = scene7("hard", int(r["id"]))
z = begin(sc, Counter())
trace = []
_, why, _ = attempt(
    z,
    (
        np.array([float(r[f"a{k}"]) for k in range(9)]),
        "P9",
        1 if int(r["h"]) % 4 == 3 else 3,
    ),
    Counter(),
    trace=trace,
)
assert why == "ok"
animate(
    "C",
    sc,
    [(z, "start")] + [(v, f"step {h+1}") for h, (_, _, v) in enumerate(trace)],
    "MF7 hard " + r["id"] + " continuous rescue",
)
write("cases", cases)
pdf.close()
