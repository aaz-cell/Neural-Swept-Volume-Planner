"""MF11 paper plots, actual trial values only. Warnings and failed rows stay in frame."""

from protocol import *
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle, Circle, Polygon, FancyBboxPatch
from matplotlib.collections import PatchCollection, LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from residual11 import sample
from cases11 import lookup

INK = "#163044"
MUTED = "#526981"
SEA = "#027E74"
CYAN = "#118AB2"
SKY = "#B0DEEB"
RUST = "#C04E30"
GOLD = "#D99B32"
PURPLE = "#6852A3"
FOG = "#E8EEF2"
PAPER = "#FFFFFF"
GREY = "#9BA9B3"
FIG = OUT / "figures"


def style():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9DABB4",
            "axes.titleweight": "bold",
            "axes.labelcolor": INK,
            "text.color": INK,
            "ytick.color": MUTED,
            "xtick.color": MUTED,
            "axes.labelsize": 9,
            "axes.grid": False,
            "axes.titlesize": 10,
            "axes.titlepad": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "mf11",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.axisbelow": True,
        }
    )


style()


def finish(fig, name):
    root = FIG / name
    root.parent.mkdir(parents=True, exist_ok=True)
    for fmt in ["svg", "pdf", "png"]:
        fig.savefig(
            root.with_suffix("." + fmt),
            bbox_inches="tight",
            pad_inches=0.12,
            dpi=270,
            metadata={"Creator": "MF11 draw11"} if fmt != "png" else None,
        )
    plt.close(fig)


def title(fig, k, heading, sub):
    fig.text(
        0.055,
        0.95,
        k.upper(),
        ha="left",
        va="top",
        fontsize=8,
        color=SEA,
        fontweight="bold",
    )
    fig.text(
        0.055,
        0.895,
        heading,
        ha="left",
        va="top",
        fontsize=16,
        color=INK,
        fontweight="bold",
    )
    fig.text(0.055, 0.813, sub, ha="left", va="top", fontsize=9, color=MUTED)


def panel(ax, txt="", ylabel=None):
    if txt:
        ax.set_title(txt, loc="left")
    ax.grid(axis="y", color=FOG, linewidth=0.8)
    if ylabel:
        ax.set_ylabel(ylabel)


def load_case(kind):
    p = OUT / "cases" / kind
    cfg = json.loads((p / "case.json").read_text())
    uid = cfg["uid"]
    g, m, sc = lookup(uid)
    rows = read(p / "trace.csv")
    with np.load(p / "trace.npz", allow_pickle=False) as data:
        frames = {}
        for r in rows:
            k = r["frame"]
            c = data[k + "_c"]
            t = data[k + "_t"]
            f = sample(c, t, 96)
            frames[k] = dict(c=c, t=t, p=f, meta=r, xy=g.local(f[:, :2]))
    return cfg, g, sc, rows, frames


def footprint(g, b, p):
    return b @ old.rot(float(p[2]) - g.origin[2]).T + g.local(p[:2])


def scene(ax, g, xy, margin=0.9):
    u = np.maximum(xy.min(0) - margin, 0)
    v = np.minimum(xy.max(0) + margin, g.size)
    if g.discs:
        shapes = [
            Circle(((j + 0.5) * g.r, (i + 0.5) * g.r), g.r * 0.5)
            for i, j in g.ij
            if u[0] - g.r <= j * g.r <= v[0] and u[1] - g.r <= i * g.r <= v[1]
        ]
        ax.add_collection(
            PatchCollection(
                shapes,
                facecolor="#94A6AF",
                edgecolor="#60788C",
                linewidth=0.25,
                alpha=0.95,
            )
        )
    else:
        a, j0 = np.floor(u / g.r).astype(int)
        c, j1 = np.ceil(v / g.r).astype(int)
        img = np.asarray(g.a[j0:j1, a:c], int)
        if img.size:
            ax.imshow(
                img,
                cmap=mpl.colors.ListedColormap(["#F6F9FA", "#778D9C"]),
                extent=(a * g.r, c * g.r, j0 * g.r, j1 * g.r),
                origin="lower",
                interpolation="none",
                vmin=0,
                vmax=1,
                rasterized=True,
            )
    ax.set_facecolor("#F6F9FA")
    ax.set_aspect("equal")
    ax.set_xlim(u[0], v[0])
    ax.set_ylim(u[1], v[1])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax.set_xlabel("Map x  (m)")
    ax.set_ylabel("Map y  (m)")


def path(ax, g, b, state, color, style="-", outlines=True, contact=True):
    row = state["meta"]
    pts = state["xy"]
    if outlines:
        ix = np.linspace(0, len(pts) - 1, 32, dtype=int)
        polys = [footprint(g, b, state["p"][i]) for i in ix]
        ax.add_collection(
            PolyCollection(
                polys,
                facecolor=mpl.colors.to_rgba(color, 0.045),
                edgecolor=mpl.colors.to_rgba(color, 0.35),
                linewidth=0.38,
            )
        )
    ax.plot(*pts.T, style, color=color, lw=1.45)
    ax.plot(*pts[0], marker="o", ms=4, color=INK)
    ax.plot(*pts[-1], marker="s", ms=4, color=INK)
    if contact:
        k = int(row["sample_index"])
        poly = footprint(g, b, state["p"][k])
        ax.add_patch(
            Polygon(
                poly, facecolor=mpl.colors.to_rgba(color, 0.30), edgecolor=color, lw=1.2
            )
        )
        bx = g.local(np.array(json.loads(row["body_point"])))
        ox = g.local(np.array(json.loads(row["obstacle_point"])))
        norm = np.array(json.loads(row["normal"])) @ old.rot(g.origin[2])
        ax.plot(*ox, marker="x", color=INK, ms=4, mew=1.2, zorder=4)
        ax.annotate(
            "",
            bx + 0.54 * norm,
            bx,
            arrowprops=dict(arrowstyle="->", color=INK, lw=1.2),
            zorder=6,
        )
        ax.plot(*bx, "o", color=color, mec="white", mew=0.6, ms=4, zorder=5)


CASES = {
    "point_region": "A passing point proxy can miss the obstacle surface",
    "feedback": "A failed area check returns a new constraint",
    "row_only": "Row8 succeeds where the solid update fails",
    "solid_only": "Contact with the entire wall guides the repair",
    "insert_win": "An extra support unlocks a narrow passage",
    "insert_loss": "Additional degrees of freedom can also hurt",
    "stopped": "The learned handoff abandons a recoverable path",
    "portal": "A disconnected channel blocks the local repair",
    "fixed": "A fixed endpoint already violates clearance",
    "narrow": "Opposing walls limit the optimizer’s extra buffer",
    "exchange": "The verifier supplies a missing solid constraint",
    "lift": "A new heading path inside the fixed time window",
}
LABELS = {
    "initial": "Input",
    "C6": "C6 point proposal",
    "B2": "Row8",
    "proxy": "Point rows",
    "proxy_cut": "Point + feedback",
    "base": "Solid",
    "bridge": "Extra supports",
    "walls": "Paired walls",
    "screen": "New path",
    "paired": "Dual checks",
    "net1101": "Learned stop",
}


def case_plot(kind):
    cfg, g, sc, rows, frames = load_case(kind)
    b = partition(sc[0])[0]
    series = {k[0]: p for k, p in group(rows, "method").items()}
    ends = {k: frames[p[-1]["frame"]] for k, p in series.items()}
    colors = {"initial": MUTED}
    for k, v in ends.items():
        if k != "initial":
            colors[k] = SEA if int(v["meta"]["accepted"]) else RUST
    if len(ends) > 2 and len(set(colors.values())) < len(ends):
        colors[list(ends)[1]] = CYAN
    key = list(ends)
    if len(key) > 2:
        key = key[1:]
    xy = np.vstack([f["xy"] for f in ends.values()])
    fig = plt.figure(figsize=(10.6, 5.2))
    title(
        fig,
        "MF11   /   " + kind.replace("_", " "),
        CASES[kind],
        f"{cfg['uid']}    ·    {cfg['name']}    ·    Numerical replay of a recorded case    ·    90 mm gate",
    )
    axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1, 1, 1.06]})
    fig.subplots_adjust(left=0.065, right=0.98, top=0.685, bottom=0.205, wspace=0.35)
    for ax, k in zip(axes[:2], key):
        scene(ax, g, xy)
        if k != "initial":
            path(ax, g, b, ends["initial"], MUTED, ":", False, False)
        path(ax, g, b, ends[k], colors[k])
        r = ends[k]["meta"]
        status = (
            "verified"
            if int(r["accepted"])
            else "rejected" if k != "initial" else "unsafe"
        )
        ax.set_title(LABELS[k] + "  /  " + status, loc="center", fontsize=9)
    ax = axes[2]
    panel(ax, "Clearance by iteration", "Sampled distance  (mm)")
    ax.axhline(90, color=INK, lw=1, ls="--", label="90 mm threshold")
    for k, p in series.items():
        if k == "initial":
            continue
        ax.plot(
            [int(e["iteration"]) for e in p],
            [1000 * float(e["clearance"]) for e in p],
            "-o",
            color=colors[k],
            ms=4,
            lw=1.5,
            label=LABELS[k],
        )
    ax.set_xlabel("Correction step")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.38),
        ncol=2,
        fontsize=7,
        columnspacing=0.8,
    )
    fig.text(
        0.06,
        0.052,
        "Footprints and normals are samples. Negative values denote penetration or an escape estimate.\nOnly a continuous certificate plus independent replay permits release.",
        color=MUTED,
        fontsize=7.8,
    )
    finish(fig, "cases/" + kind)


def animation(kind):
    cfg, g, sc, rows, frames = load_case(kind)
    b = partition(sc[0])[0]
    fig = plt.figure(figsize=(8.4, 5.0), dpi=110)
    ax = fig.add_axes([0.075, 0.15, 0.56, 0.69])
    xy = np.vstack([f["xy"] for f in frames.values()])
    scene(ax, g, xy, 0.82)
    fig.text(
        0.055,
        0.933,
        "MF11    /    LOCAL REPAIR REPLAY",
        fontweight="bold",
        fontsize=9,
        color=SEA,
    )
    fig.text(
        0.055, 0.87, cfg["uid"] + "     ·     " + sc[0], fontweight="bold", fontsize=13
    )
    fig.text(0.675, 0.79, "90 mm continuous gate", weight="bold", fontsize=11)
    fig.text(
        0.675,
        0.265,
        "The moving outlines show samples.\nOnly a complete proof and replay\nauthorize a verified trajectory.",
        fontsize=9,
        color=MUTED,
        linespacing=1.5,
    )
    photos = []
    from solid11 import Solid

    s = Solid(b, g, gate=1)
    for groupid, (k,), v in [
        (i, k, v)
        for i, (k, v) in enumerate(group(rows, "method").items())
        if k != ("initial",)
    ]:
        e = v[-1]
        f = frames[e["frame"]]
        ok = int(e["accepted"])
        color = SEA if ok else RUST
        label = fig.text(
            0.675, 0.67, LABELS[k], fontsize=12, fontweight="bold", color=color
        )
        status = fig.text(
            0.675, 0.60, "Verified" if ok else "Rejected", color=color, fontsize=11
        )
        line = ax.plot(*f["xy"].T, color=color, lw=1.4)[0]
        trace = ax.plot(*frames["initial_0"]["xy"].T, color=MUTED, ls=":", lw=1.0)[0]
        indices = np.unique(
            np.r_[
                np.linspace(0, len(f["xy"]) - 1, 45, dtype=int), int(e["sample_index"])
            ]
        )
        values = s.query(f["p"][indices], 2.5)
        for k0, h in zip(indices, values):
            shape = ax.add_patch(
                Polygon(
                    footprint(g, b, f["p"][k0]),
                    facecolor=color,
                    edgecolor=INK,
                    alpha=0.83,
                    lw=0.8,
                )
            )
            txt = fig.text(
                0.675,
                0.44,
                "This sample\n" + f"{1000*h[0]:.1f} mm",
                color=INK,
                fontsize=12,
                linespacing=1.4,
            )
            fig.canvas.draw()
            z = Image.fromarray(
                np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
            ).convert("P", palette=Image.Palette.ADAPTIVE)
            photos.append(z)
            if k0 == int(e["sample_index"]):
                photos.extend([z] * 9)
            shape.remove()
            txt.remove()
        label.remove()
        status.remove()
        line.remove()
        trace.remove()
    p = FIG / "cases" / (kind + ".gif")
    p.parent.mkdir(exist_ok=True, parents=True)
    photos[0].save(p, save_all=True, append_images=photos[1:], loop=0, duration=92)
    plt.close(fig)


if __name__ == "__main__":
    for k in sys.argv[1:] or list(CASES):
        if (OUT / "cases" / k / "trace.csv").exists():
            print(k, flush=True)
            case_plot(k)
            if k in ("point_region", "insert_win", "stopped", "lift"):
                animation(k)
