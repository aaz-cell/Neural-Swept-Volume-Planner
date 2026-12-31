"""Paired fine-grid evidence. Source rows are exported with every paper panel."""

import sys, hashlib, json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import shapely as sh
from protocol import OUT, read, write, group, partition

OUTFIG = OUT / "figures"
ink = "#132e44"
light = "#556d7b"
teal = "#00776c"
navy = "#275c93"
orange = "#c54826"
gray = "#cbd5d9"
blue = "#7893ab"
pale = "#f3f7f7"
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.titleweight": "bold",
        "xtick.color": light,
        "ytick.color": light,
        "axes.edgecolor": gray,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
    }
)


def page(heading, sub, footer, h=6.1):
    f = plt.figure(figsize=(12, h))
    f.text(0.034, 0.952, heading, size=18.5, weight="bold", va="top")
    f.text(0.035, 0.876, sub, size=10.6, color=light, va="top")
    f.text(0.035, 0.035, footer, size=9.2, color=light)
    return f


def finish(f, name, table):
    OUTFIG.mkdir(parents=True, exist_ok=True)
    write(OUTFIG / (name + ".csv"), table)
    for fmt in ("png", "svg", "pdf"):
        f.savefig(OUTFIG / (name + "." + fmt), dpi=270)
    plt.close(f)
    print(name, len(table))


def panel(ax, label):
    ax.set_title(label, loc="left", fontsize=11.3, pad=13, color=ink)


def piece(g, ax, bounds):
    x, u, y, v = bounds
    ij = g.index(np.array([[x, y], [u, v]]))
    (a, b), (c, d) = ij + np.array([[-2, -2], [3, 3]])
    assert min(a, b) >= 0 and c < g.a.shape[0] and d < g.a.shape[1] and g.origin[2] == 0
    xx, yy = g.origin[:2]
    ax.imshow(
        g.a[a:c, b:d],
        origin="lower",
        interpolation="nearest",
        extent=(xx + b * g.r, xx + d * g.r, yy + a * g.r, yy + c * g.r),
        cmap=ListedColormap(["#f7faf9", "#cbd5d9"]),
        vmin=0,
        vmax=1,
    )
    ax.set(xlim=(x, u), ylim=(y, v), aspect="equal")
    ax.tick_params(labelsize=9)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")


def rot(yaw):
    a, b = np.cos(yaw), np.sin(yaw)
    return np.array([[a, b], [-b, a]])


def array_row(row):
    c, t = row["c"], row["t"]
    return hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()


def slit():
    from slit11 import source, knots, S
    from protocol import sha

    g, b, sc = source()
    path, n, w = knots(g, sc)
    (proof,) = read(OUT / "slit/pass.csv")
    source0 = OUT / "slit/pass.npz"
    assert proof["sha"] == sha(source0) and proof["review"] == "ok"
    assert np.all(np.load(source0)["path"] == path)
    (ref,) = [
        r
        for r in read(OUT / "tables/provenance/bonn.csv")
        if r["uid"] == S["uid"] and r["part"] == "window"
    ]
    state = np.load(OUT / ref["source"] / ref["archive"])
    assert array_row(state) == ref["coef_sha"] and ref["agreed"] == "1"
    auto = state["path"]
    sensitivity = read(OUT / "slit/sensitivity.csv")
    nominal = np.stack([path[2], path[3]])
    corners = g.origin[:2] + np.array(S["guide"]) * g.r
    assert np.isclose(w, 0.78446454055)
    f = page(
        "One doorway, two ways to distribute a full turn",
        "MIT laser map   /   window 59   /   0.80 × 0.60 m footprint   /   same end poses, −360° net yaw change and 23.4 s horizon",
        "Both complete curves passed independent continuous checks. Panel C uses only a straight subpath and cannot certify the full trajectory.",
    )
    a = f.add_axes([0.074, 0.205, 0.294, 0.516])
    panel(a, "A   Two verified centre paths")
    piece(g, a, [2.05, 6.05, -1.75, 2.16])
    rows = []
    for label, data, cc, style in [
        ("Explicit", path, navy, "-"),
        ("Automatic", auto, teal, "--"),
    ]:
        a.plot(*data[:, :2].T, color=cc, lw=2.1, ls=style, label=label)
        j = np.abs(np.diff(data[:, 2])).argmax()
        a.scatter(
            *data[j, :2],
            facecolor="white",
            edgecolor=cc,
            marker="o",
            s=110,
            lw=1.7,
            zorder=8,
        )
        a.scatter(*data[j, :2], c=cc, marker="o", s=15, zorder=9)
        rows.extend(
            dict(kind=label, index=k, x=xy[0], y=xy[1], yaw=xy[2])
            for k, xy in enumerate(data)
        )
    a.scatter(*path[0, :2], s=36, marker="s", color=ink, zorder=9)
    a.text(5.43, -0.62, "Start", ha="right", fontsize=9, weight="bold")
    a.text(3.39, 1.54, "Goal", ha="left", fontsize=9, weight="bold")
    a.legend(
        loc="lower left",
        fontsize=8.5,
        frameon=True,
        edgecolor="none",
        facecolor="white",
        framealpha=0.95,
        ncol=2,
        handlelength=1.9,
        columnspacing=1.2,
    )
    a.add_patch(
        Rectangle((3.65, -1.49), 1.55, 1.15, ec=orange, ls=":", lw=1.3, fc="none")
    )
    a = f.add_axes([0.419, 0.205, 0.27, 0.516])
    panel(a, "B   The 784.46 mm aperture")
    piece(g, a, [3.65, 5.20, -1.615, -0.14])
    a.plot(*nominal[:, :2].T, color=navy, lw=1.4, ls="--")
    c = nominal[0, :2] + 0.60 * (nominal[1, :2] - nominal[0, :2])
    shape = b @ rot(nominal[0, 2]) + c
    a.add_patch(Polygon(shape, ec=navy, lw=1.5, fc="#9dc3df", alpha=0.85))
    offset = sh.Polygon(shape).buffer(0.09)
    a.plot(*offset.exterior.xy, c=navy, lw=1.1, ls=":")
    a.scatter(*corners.T, c=orange, marker="s", s=24, zorder=6)
    a.text(
        4.43, -0.98, "0.60 m", color=ink, weight="bold", ha="center", rotation=-11.31
    )
    a.text(
        4.40,
        -0.31,
        "Three limiting corners",
        c=orange,
        ha="center",
        weight="bold",
        size=9,
    )
    a.set_xticks([3.8, 4.2, 4.6, 5.0])
    a = f.add_axes([0.758, 0.205, 0.208, 0.516])
    panel(a, "C   ±3 mm breaks the margin")
    a.set(
        xlim=(-3.7, 3.7),
        ylim=(88, 93.4),
        xlabel="Normal shift (mm)",
        ylabel="Sampled clearance (mm)",
    )
    a.axhspan(88, 90, color="#fae8e1")
    a.axhline(90, c=orange, ls="--", lw=1)
    a.set_xticks([-3, -1, 0, 1, 3])
    a.grid(axis="y", c=gray, alpha=0.5)
    for ang, color, m in [
        (float(sensitivity[0]["deg"]), teal, "o"),
        (11.25, navy, "^"),
    ]:
        chosen = [r for r in sensitivity if float(r["deg"]) == ang]
        a.plot(
            [float(r["shift_mm"]) for r in chosen],
            [float(r["upper_mm"]) for r in chosen],
            c=color,
            marker=m,
            lw=1.6,
            label="−%.2f°" % ang,
        )
    a.legend(
        loc="upper left",
        ncol=2,
        borderaxespad=0.2,
        fontsize=8.4,
        frameon=False,
        columnspacing=1.0,
        handlelength=1.4,
    )
    a.text(
        0, 88.32, "Violation witness", color=orange, weight="bold", size=9, ha="center"
    )
    f.text(
        0.052,
        0.096,
        "Ring marks the largest change in yaw at a fixed position. Grey cells are occupied or unknown. Dotted blue line shows the 90 mm offset.",
        color=light,
        size=9.2,
    )
    rows.extend(dict(kind="sample", **r) for r in sensitivity)
    finish(f, "20_aperture", rows)


def moving():
    from bonn11 import make_grid, shapes

    shapes()
    g = make_grid("fr079")
    uid = "bonn.fr079.8.chisel11.0.05"
    (r,) = [
        x
        for x in read(OUT / "caliper/proofs.csv")
        if x["uid"] == uid and x["method"] == "difference"
    ]
    b = partition("chisel11")[0]
    data = json.loads((OUT / "caliper/difference" / (uid + ".json")).read_text())
    p = g.origin[:2] + np.array(data["cycle"]) * g.r
    q = np.vstack([p, p[0]])
    start, goal = g.world(np.array([[442, 456], [546, 496]]))
    assert r["start"] != r["goal"] and len(p) == int(r["links"])
    m = np.linalg.norm(np.diff(q, axis=0), axis=1).argmax()
    pair = q[[m, m + 1]]
    mid = pair.mean(axis=0)
    f = page(
        "A forbidden loop that survives every heading",
        "Freiburg fr079   /   route 8   /   35 obstacle-corner links   /   same fixed start and goal for all search methods",
        "Two orientations illustrate the obstruction. The certificate uses a minimum-width inequality for all headings and exact intersection parity.",
    )
    a = f.add_axes([0.069, 0.187, 0.338, 0.548])
    panel(a, "A   Different endpoint parity")
    piece(g, a, [-6.91, 3.96, -3.93, 7.57])
    a.plot(*q.T, lw=1.43, c=orange, marker=".", ms=4)
    a.plot(*pair.T, c=ink, lw=3.4)
    a.scatter(*start, s=45, c=ink, marker="s")
    a.scatter(*goal, s=48, c=teal, marker="o")
    for t, label, c in [(start, "Start", ink), (goal, "Goal", teal)]:
        a.text(
            t[0] + 0.35,
            t[1] - 0.17,
            label,
            ha="left",
            color=c,
            weight="bold",
            bbox=dict(fc="white", ec="none", alpha=0.86, pad=1.2),
        )
    a.set_xticks([-6, -3, 0, 3])
    rows = [dict(kind="corner", index=j, x=x, y=y) for j, (x, y) in enumerate(p)]
    for i, phi in enumerate((0.0, np.pi * 0.5)):
        a = f.add_axes([0.421 + i * 0.288, 0.251, 0.255, 0.426])
        panel(a, ("B   Heading 0°" if not i else "C   Heading 90°"))
        # Centre positions forbidden by either closed corner.
        shapes0 = []
        for t, c in zip(pair, [navy, teal]):
            poly = sh.Polygon(-b @ rot(phi) + t - mid).buffer(0.09, quad_segs=96)
            shapes0.append(poly)
            a.fill(*poly.exterior.xy, color=c, alpha=0.21)
            a.plot(*poly.exterior.xy, c=c, lw=1.43)
            a.scatter(*(t - mid), c=c, s=30, zorder=6)
        common = sh.intersection(*shapes0)
        assert common.area > 0
        v = common.representative_point()
        a.fill(*common.exterior.xy, color=orange, alpha=0.72)
        path = np.vstack((pair[0] - mid, np.array(v.coords[0]), pair[1] - mid))
        a.plot(*path.T, c=ink, lw=1.15, marker="o", ms=3)
        a.set_aspect("equal")
        a.set(xlim=(-1.0, 1.0), ylim=(-0.95, 0.95), xlabel="Relative x (m)")
        a.set_xticks([-0.8, 0, 0.8])
        a.set_yticks([-0.8, 0, 0.8])
        a.tick_params(labelsize=8)
        a.set_facecolor(pale)
        rows.append(
            dict(
                kind="illustration",
                index=i,
                x=v.x,
                y=v.y,
                heading=phi,
                common_area=common.area,
            )
        )
    dist = np.linalg.norm(pair[0] - pair[1])
    f.text(
        0.427,
        0.14,
        "Highlighted link    %.2f mm    /    overlaps for every orientation"
        % (dist * 1000),
        size=10,
        color=ink,
        weight="bold",
    )
    f.text(
        0.427,
        0.092,
        "Blue and green are forbidden centre sets. Orange is their overlap.",
        size=9.3,
        color=light,
    )
    finish(f, "21_moving_loop", rows)


def methods(tag):
    return {
        r["method"]: r
        for r in read(OUT / "tables" / tag / "summary.csv")
        if r["dataset"] == "all"
    }


def comparison():
    f = page(
        "Whole-route planning on 5 cm occupancy maps",
        "Three paired implementation tests under a 500 ms deadline. Each row includes all failed attempts and the in-clock safety checks.",
        "Laser A and B use different endpoints and bodies on the same three laser maps. Markers show mean time. Fractions count verified routes.",
        6.56,
    )
    source = []
    sets = ["ros2", "bonn", "laserhold"]
    ids = ["ROS 2", "Laser A", "Laser B"]
    arms = [
        (
            "A   Contract horizontal runs",
            "Paged cells",
            "Row graph",
            ["guard_ros2_route", "guard_bonn_route", "laserhold_route"],
            "compact_pages",
            "compact_diagonal",
        ),
        (
            "B   Generate only visited rows",
            "All rows",
            "On demand",
            ["activegraph_" + n + "_route" for n in sets],
            "compact_eager32",
            "compact_demand32",
        ),
        (
            "C   Reuse rotation endpoints",
            "Whole turn",
            "Remainder",
            ["shellgraph_" + n + "_route" for n in sets],
            "compact_demand32",
            "compact_shell32",
        ),
    ]
    for i, (title, m, n, tags, first, second) in enumerate(arms):
        a = f.add_axes([0.072 + i * 0.321, 0.206, 0.265, 0.522])
        panel(a, title)
        a.set(xlim=(0, 170), ylim=(-0.48, 2.71), xlabel="Mean time (ms)")
        a.set_xticks([0, 40, 80, 120, 160])
        a.set_yticks([2, 1, 0], ids if i == 0 else [""] * 3)
        a.set_axisbelow(True)
        a.grid(axis="x", color=gray, alpha=0.6, linewidth=0.77)
        a.set_facecolor("#f8fafb")
        for y, tag in enumerate(tags):
            data = methods(tag)
            xx = [float(data[h]["ms"]) for h in [first, second]]
            yy = 2 - y
            a.plot(xx, [yy] * 2, color="#97aab6", lw=2.4, zorder=2)
            for j, k in enumerate((first, second)):
                clr = navy if j == 0 else teal
                a.scatter(
                    xx[j], yy, c=clr, marker="s" if j == 0 else "o", s=49, zorder=3
                )
                desc = data[k]
                a.text(
                    np.clip(xx[j], 20, 143),
                    yy + (0.19 if j == 0 else -0.20),
                    desc["ok"] + "/" + desc["n"],
                    fontsize=9.2,
                    color=clr,
                    ha="center",
                    va="center",
                    weight="bold",
                )
                source.append(
                    dict(
                        tag=tag,
                        mode=k,
                        **{
                            l: float(desc[l])
                            for l in (
                                "ok",
                                "n",
                                "ms",
                                "p95",
                                "queries",
                                "timeout",
                                "audit",
                            )
                        },
                    )
                )
        a.legend(
            [
                Line2D([], [], ls="", color=c, marker=t, ms=6)
                for c, t in [(navy, "s"), (teal, "o")]
            ],
            [m, n],
            bbox_to_anchor=(0.0, 0.993),
            loc="upper left",
            frameon=False,
            ncol=2,
            fontsize=8.7,
            columnspacing=1.0,
            handletextpad=0.23,
            handlelength=1.2,
            borderpad=0.2,
        )
    f.text(
        0.035,
        0.11,
        "A uses the native grid. B and C add refinement with 32 headings. Compare methods within each panel, never across different clocks.",
        size=9.3,
        color=light,
    )
    finish(f, "19_indoor", source)


def turn():
    from matplotlib.ticker import FuncFormatter

    f = page(
        "Fewer swept cells can cost more memory",
        "The turn test needs only cells outside both endpoint masks, but intersecting the pose intervals first is essential on fragmented maps.",
        "Development study only. Timings are paired with full turn masks on the identical search graph. A limit return is always counted as a failure.",
    )
    a = f.add_axes([0.078, 0.218, 0.232, 0.505])
    panel(a, "A   Extra swept area")
    # Exact continuous polygons sampled for illustration only.
    b = np.array([[-0.4, -0.3], [0.4, -0.3], [0.4, 0.3], [-0.4, 0.3]])
    angles = np.linspace(0, np.pi / 4, 121)
    layers = [sh.Polygon(b @ rot(phi)).buffer(0.09) for phi in angles]
    approx = sh.union_all(layers)
    a.fill(*approx.exterior.xy, color=orange)
    for phi, p, c in [(0.0, layers[0], navy), (np.pi / 4, layers[-1], teal)]:
        a.fill(*p.exterior.xy, fc="white", ec=c, lw=1.25)
    for phi, p, c in [(0.0, layers[0], navy), (np.pi / 4, layers[-1], teal)]:
        a.fill(*p.exterior.xy, fc=c, ec=c, lw=1.1, alpha=0.19)
        q = b @ rot(phi)
        a.add_patch(Polygon(q, ec=c, fc="none", ls="--", lw=1.2))
    a.set(
        xlim=(-0.66, 0.66),
        ylim=(-0.66, 0.66),
        aspect="equal",
        xlabel="Local x (m)",
        ylabel="Local y (m)",
    )
    a.text(-0.62, 0.59, "45° illustration", fontsize=9.0, color=light)
    a = f.add_axes([0.39, 0.218, 0.241, 0.505])
    panel(a, "B   Free intervals stored")
    q = read(OUT / "shell_limits.csv")
    items = []
    for i, (label, cc) in enumerate(
        [("eager", navy), ("ring", orange), ("shell", teal)]
    ):
        y = [
            float(r["band_runs"]) / 1e6
            for r in sorted(q, key=lambda r: int(r["j"]))
            if r["method"] == label
        ]
        a.bar(
            np.arange(3) + 0.265 * (i - 1),
            y,
            0.224,
            color=cc,
            label=["Full", "Residual", "Clipped"][i],
        )
    a.axhline(6, c=orange, ls="--", lw=1.0)
    a.text(-0.44, 6.19, "6 million limit", size=9, color=orange)
    a.set(
        ylim=(0, 7.51),
        ylabel="Number of intervals (millions)",
        xlabel="Map ID   /   2,048² pixels",
    )
    a.legend(
        ncol=3,
        frameon=False,
        fontsize=8.4,
        handlelength=1.1,
        handletextpad=0.4,
        columnspacing=0.7,
    )
    a.set_xticks([0, 1, 2], ["12", "13", "14"])
    a = f.add_axes([0.717, 0.218, 0.245, 0.505])
    panel(a, "C   Paired graph costs")
    raw = [r for r in read(OUT / "shell_dev.csv") if int(float(r["k"])) == 32]
    for (j,), v in group(raw, "j").items():
        x, y = [
            next(float(r["elapsed"]) for r in v if r["method"] == m)
            for m in ["eager", "shell"]
        ]
        items.append(
            dict(id=int(float(j)), baseline=x, clipped=y, size=int(float(v[0]["size"])))
        )
    a.plot([19, 2410], [19, 2410], ls="--", lw=1.1, color=light)
    for data in items:
        a.scatter(
            data["baseline"],
            data["clipped"],
            s=22 + data["size"] / 35.0,
            c=teal,
            alpha=0.85,
            edgecolor="white",
            lw=0.5,
        )
    a.set(
        xlim=(18, 2500),
        ylim=(18, 2500),
        xscale="log",
        yscale="log",
        xlabel="Full turn mask (ms)",
        ylabel="Clipped remainder (ms)",
    )
    for axis in (a.xaxis, a.yaxis):
        axis.set_ticks([30, 100, 300, 1000])
        axis.set_major_formatter(FuncFormatter(lambda v, pos: f"{int(v):,}"))
    a.minorticks_off()
    a.grid(color=gray, alpha=0.52, linewidth=0.72)
    a.set_axisbelow(True)
    a.text(0.075, 0.875, "Equal cost", transform=a.transAxes, fontsize=9, color=light)
    a.text(0.49, 0.075, "16 room plans", transform=a.transAxes, fontsize=9, color=teal)
    f.text(
        0.035,
        0.09,
        "Orange in A illustrates the additional sweep. B and C use three subcells per axis, 32 headings and the exact grid predicates.",
        color=light,
        fontsize=9.3,
    )
    finish(f, "23_rotations", items + q)


def rooms():
    """Only the primary, predeclared group informs the two comparisons at left."""
    root = OUT / "tables/ipa"
    inputs = next(
        x for x in read(root / "input_summary.csv") if x["cohort"] == "ipa_office"
    )
    out = []

    def rows(part, key="arms", cohort="ipa_office"):
        return {
            r["method"]: r
            for r in read(root / (part + "_" + key + ".csv"))
            if r["cohort"] == cohort and (key != "arms" or r["level"] == "all")
        }

    f = page(
        "Frozen local repairs and complete routes on paired floor plans",
        "Primary IPA group   /   10 layouts with two views each   /   9 inference clusters   /   no network training on these maps",
        "A and B cover distinct tasks and budgets. C matches start, goal and body across both views. Each bootstrap draw resamples whole layouts by cluster.",
        6.28,
    )
    for i, part in enumerate(("window", "route")):
        a = f.add_axes([0.048 + i * 0.313, 0.223, 0.253, 0.487])
        panel(a, ("A   Repair, 35 ms" if i == 0 else "B   Replan, 500 ms"))
        d = rows(part)
        expected = int(inputs["repair"]) + (0 if not i else int(inputs["direct"]))
        arms = (
            ["B2_joint", "gate_joint", "base_joint", "detour_joint"]
            if not i
            else [
                "compact_pages",
                "compact_diagonal",
                "compact_eager16",
                "compact_demand16",
            ]
        )
        names = (
            ["Row8", "Rebuild", "Fixed knots", "Fine detour"]
            if not i
            else ["Paged", "Row graph", "Precompute", "On demand"]
        )
        ml = 42 if not i else 100
        a.set(xlim=(0, ml), ylim=(-0.61, 3.62), xlabel="Verified (%)")
        a.set_xticks([0, 10, 20, 30, 40] if i == 0 else [0, 25, 50, 75, 100])
        a.set_yticks([])
        a.spines["left"].set_visible(False)
        for j, m in enumerate(arms):
            r = d[m]
            assert int(r["n"]) == expected
            out.append(dict(panel="AB"[i], **r))
            y = 3 - j
            col = teal if j == 3 else [blue, navy, navy][j]
            a.text(
                0,
                y + 0.18,
                names[j],
                color=ink,
                fontsize=9.4,
                weight="bold" if j == 3 else "normal",
            )
            a.text(
                ml,
                y + 0.18,
                f"{int(r['ok']):,} / {int(r['n']):,}",
                ha="right",
                fontsize=9.4,
                weight="bold",
                color=col,
            )
            a.barh(y - 0.12, ml, height=0.25, color=pale)
            a.barh(y - 0.12, float(r["rate"]) * 100, height=0.25, color=col)
    a = f.add_axes([0.69, 0.223, 0.27, 0.487])
    panel(a, "C   Furnished minus plain")
    a.set(
        xlim=(-21, 13), ylim=(-0.61, 3.62), xlabel="Paired change (percentage points)"
    )
    a.set_xticks([-20, -10, 0, 10])
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.axvline(0, ls="--", c=blue, lw=0.85, zorder=0)
    for i, (key, cohort) in enumerate(
        [
            ("window", "ipa_office"),
            ("window", "all"),
            ("route", "ipa_office"),
            ("route", "all"),
        ]
    ):
        r = rows(key, "furniture", cohort)[
            "detour_joint" if key == "window" else "compact_demand16"
        ]
        out.append(dict(panel="C", **r))
        x, lo, hi = [float(r[v]) * 100 for v in ["gain", "gain_lo", "gain_hi"]]
        y = 3 - i
        label = "Repair" if i < 2 else "Replan"
        groupname = "primary" if i % 2 == 0 else "all"
        a.text(-21, y + 0.18, f"{label}, {groupname}  (n = {r['n']})", fontsize=9.2)
        a.text(
            13,
            y + 0.18,
            f"{x:+.1f}",
            weight="bold",
            ha="right",
            fontsize=9.2,
            color=teal if i < 2 else orange,
        )
        a.errorbar(
            x,
            y - 0.12,
            xerr=[[x - lo], [hi - x]],
            color=teal if i < 2 else orange,
            fmt="o",
            capsize=4,
            markersize=5,
            linewidth=1.75,
        )
    f.text(
        0.045,
        0.091,
        "Fine detour and 16-heading on-demand graph in C. Whiskers give 95% layout-cluster bootstrap intervals. “All” includes the auxiliary plans.",
        fontsize=9.3,
        color=light,
    )
    finish(f, "22_rooms", out)


if __name__ == "__main__":
    modes = {"core": (comparison, slit, moving, turn), "rooms": (rooms,)}
    for arg in sys.argv[1:] or modes:
        for fn in modes[arg]:
            fn()
