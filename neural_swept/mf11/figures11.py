"""Plots from immutable per-task data or their reproducible CSV summaries."""

from draw11 import *
from stats11 import TABLES
from matplotlib.ticker import FuncFormatter

DATASETS = ["barn", "room", "maze", "random", "street", "nav"]
DS = dict(
    zip(DATASETS, ["BARN", "Room", "Maze", "Random", "Street", "Nav2"]), all="All"
)


def figure(k, h, sub, cols=2, figsize=(10, 5.6), gap=0.3, **kw):
    fig, axes = plt.subplots(1, cols, figsize=figsize, **kw)
    fig.subplots_adjust(left=0.08, right=0.963, top=0.69, bottom=0.18, wspace=gap)
    title(fig, k, h, sub)
    return fig, axes


def note(fig, txt):
    fig.text(0.055, 0.035, txt, color=MUTED, fontsize=8, va="bottom")


def values(v, k="rate", scale=1.0):
    return np.array([float(r[k]) * scale for r in v])


def table(tag, ds="all"):
    return {
        r["method"]: r for r in read(TABLES / tag / "summary.csv") if r["dataset"] == ds
    }


def keylist(rows, methods):
    return [rows[m] for m in methods]


def bars(ax, v, labels, colors, fmt="{:.1f}", lim=100):
    loc = np.arange(len(labels))
    ax.barh(loc, v, color=colors, height=0.57)
    ax.set_yticks(loc, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, lim * 1.1)
    ax.grid(axis="x", color=FOG, lw=0.8)
    for i, x in enumerate(v):
        ax.text(
            x + lim * 0.014,
            i,
            fmt.format(x),
            va="center",
            fontsize=8,
            fontweight="bold",
        )
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def overview():
    fig = plt.figure(figsize=(11, 5.1))
    title(
        fig,
        "01    /    Method",
        "Repair the same physical region that will be verified",
        "The optimizer proposes a motion. The continuous verifier can add constraints, request refinement or block release.",
    )
    ax = fig.add_axes([0.02, 0.085, 0.955, 0.645])
    ax.set_xlim(-0.2, 11.25)
    ax.set_ylim(-0.08, 3.9)
    ax.axis("off")

    def node(x, y, w, head, body, tone):
        p = FancyBboxPatch(
            (x, y),
            w,
            1.08,
            boxstyle="round,pad=0.05,rounding_size=.08",
            linewidth=0.8,
            facecolor=mpl.colors.to_rgba(tone, 0.055),
            edgecolor=tone,
        )
        ax.add_patch(p)
        ax.text(
            x + 0.1, y + 0.8, head, color=tone, weight="bold", va="center", size=9.8
        )
        ax.text(
            x + 0.1, y + 0.405, body, color=INK, va="center", size=8.25, linespacing=1.4
        )

    def arrow(x, y, u, v, color=MUTED, style="-"):
        ax.annotate(
            "",
            (u, v),
            (x, y),
            arrowprops=dict(
                arrowstyle="-|>", color=color, lw=1.3, ls=style, shrinkA=0, shrinkB=0
            ),
        )

    node(
        0.05, 2.45, 2.1, "Frozen window", "Map, polygon, poses\nFixed endpoint PVA", INK
    )
    node(
        2.65,
        2.45,
        2.2,
        "Contact rows",
        "Closest solid features\nPose and knot gradients",
        CYAN,
    )
    node(
        5.35,
        2.45,
        2.15,
        "Clamped update",
        "Soft constraints, box\nFixed-time quintics",
        PURPLE,
    )
    node(
        8,
        2.45,
        2.98,
        "Continuous area proof",
        "Swept lower bound ≥ 90 mm\nRefine every undecided interval",
        SEA,
    )
    for x, y in [(2.23, 2.56), (4.93, 5.26), (7.58, 7.91)]:
        arrow(x, 2.995, y, 2.995)
    node(
        0.05,
        0.20,
        2.10,
        "Optional reseed",
        "Stop or propose a path\nOne shared clock",
        MUTED,
    )
    node(2.65, 0.20, 2.2, "Reject", "Unresolved, over time\nor audit failure", RUST)
    node(
        5.35,
        0.20,
        2.15,
        "Release",
        "Trajectory coefficients\nand segment durations",
        SEA,
    )
    node(
        8,
        0.20,
        2.98,
        "Independent replay",
        "Separate geometry implementation\nBoundary and dynamics checks",
        INK,
    )
    arrow(9.5, 2.37, 9.5, 1.36, SEA)
    arrow(7.92, 0.74, 7.58, 0.74, SEA)
    arrow(8.5, 2.37, 8.5, 1.87, RUST)
    arrow(8.5, 1.87, 3.75, 1.87, RUST)
    arrow(3.75, 1.87, 3.75, 2.37, RUST)
    arrow(3.75, 1.87, 3.75, 1.36, RUST)
    ax.text(
        6.1, 1.97, "New witness or unresolved interval", ha="center", color=RUST, size=8
    )
    arrow(1.08, 1.36, 1.08, 1.87, MUTED, "--")
    arrow(1.08, 1.87, 3.7, 1.87, MUTED, "--")
    note(
        fig,
        "Optional geometry and learning branches change proposals only. Every returned motion must satisfy the same gates.",
    )
    finish(fig, "01_method")


def public():
    d = ["all"] + DATASETS
    keys = ["B2", "C6", "fast_base", "fast_bridge"]
    f, a = figure(
        "02    /    Frozen benchmark",
        "Where full-area constraints change the outcome",
        "First failed window per original MF10 task. Endpoint violations remain in the denominator.",
        cols=1,
    )
    x = np.arange(len(d))
    A = [table("original", e) for e in d]
    for j, (m, color, lab) in enumerate(
        zip(keys, [MUTED, GOLD, SEA, CYAN], ["Row8", "C6", "Solid", "Extra supports"])
    ):
        y = values([p[m] for p in A], scale=100)
        a.bar(x + (j - 1.5) * 0.19, y, width=0.186, color=color, label=lab)
    up = {
        r["dataset"]: r
        for r in read(TABLES / "ceilings.csv")
        if r["tag"] == "extra_original" and r["method"] == "fast_bridge"
    }
    y = [100 * float(up[k]["upper_bound"]) / int(up[k]["n"]) for k in d]
    a.hlines(
        y,
        x - 0.4,
        x + 0.4,
        color=INK,
        lw=1.7,
        label="Necessary-condition ceiling",
        zorder=4,
    )
    a.set_xticks(x, [DS[k] + "\n" + A[j]["B2"]["n"] for j, k in enumerate(d)])
    a.set_ylim(0, 107)
    panel(a, ylabel="Strict repairs  (%)")
    a.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.015), ncol=5)
    note(
        f,
        "Numbers under the labels give repair tasks. The ceiling excludes only independently demonstrated obstructions. This upper bound need not be tight.",
    )
    finish(f, "02_local")


def gaps():
    d = table("original")
    f, ax = figure(
        "03    /    Representation mismatch",
        "A passing point test often leaves an unsafe swept area",
        "Measured on all original repair tasks with the point test enabled. The area verifier vetoes every actual violation.",
        gap=0.37,
    )
    labels = ["Row8", "Long", "C0", "C5", "C6", "Solid + G5"]
    m = ["B2", "B5", "C0", "C5", "C6", "paired"]
    colors = [MUTED, MUTED, GOLD, GOLD, GOLD, SEA]
    for a, key, caption in zip(
        ax,
        ["first_leak_ratio", "rate"],
        ["Point passes with an area witness", "Strictly verified local repairs"],
    ):
        bars(a, values(keylist(d, m), key, 100), labels, colors)
        a.set_title(caption, loc="left")
        a.set_xlabel("Share  (%)")
    note(
        f,
        "Left: one first passing point test per task, denominator varies by method. Right: the same 3,050 tasks for every method.",
    )
    finish(f, "03_gap")


def runtime():
    f, ax = figure(
        "04    /    Runtime",
        "Count failed attempts and report audit costs separately",
        "Online 35 ms local-window cap on a single CPU thread. No offline audit can turn a rejection into a success.",
        gap=0.35,
    )
    names = ["Fast", "+ supports", "Double", "Double + S"]
    r = [
        table(t)[m]
        for t in ("original", "dual_full")
        for m in ("fast_base", "fast_bridge")
    ]
    for z in r[:2]:
        z["dual_ms"] = "0"  # this control has no second online gate
    x = np.arange(4)
    a = ax[0]
    fields = ["events_ms", "qp_ms", "area_ms", "dual_ms"]
    prev = np.zeros(4)
    for k, l, c in zip(
        fields, ["Events", "QP step", "Proof", "2nd gate"], [CYAN, PURPLE, SEA, GOLD]
    ):
        v = values(r, k)
        a.bar(x, v, 0.56, bottom=prev, color=c, label=l)
        prev += v
    a.bar(x, values(r, "ms") - prev, 0.56, bottom=prev, color=GREY, label="Other")
    a.set_xticks(x, names)
    a.set_ylim(0, max(values(r, "ms")) * 1.3)
    a.legend(ncol=3, loc="upper left", fontsize=7, columnspacing=0.9)
    panel(a, "Mean online time", "Time  (ms)")
    a = ax[1]
    a.bar(x, values(r, "ms"), 0.56, color=SEA, label="Online")
    a.bar(
        x,
        values(r, "audit"),
        0.56,
        bottom=values(r, "ms"),
        color=SKY,
        label="External audit",
    )
    a.set_xticks(x, names)
    panel(a, "Complete measured cost", "Time  (ms)")
    a.set_ylim(0, max(values(r, "with_audit")) * 1.25)
    a.legend(ncol=2, loc="upper left")
    note(
        f,
        "Fast uses fixed support. + S adds adaptive support. Double adds an independent swept-hull gate inside the budget. All four receive a full legacy replay.",
    )
    finish(f, "04_cost")


def learning():
    f, ax = figure(
        "05    /    Learning",
        "A useful cost prediction can still miss the noninferiority bound",
        "Handoff after two corrections, relative to the same eight-step solver. Lines show paired 95% intervals.",
        gap=0.33,
    )
    names = ["Synthetic", "New bodies", "New maps", "Historical"]
    tags = ["risk_holdout", "risk_transfer", "risk_challenge", "risk_original"]
    for i, (k, l) in enumerate(
        [
            ("gain", "Change in strict success  (pp)"),
            ("query_reduction", "Entity-pair savings  (%)"),
        ]
    ):
        a = ax[i]
        x = np.arange(len(tags))
        for j, m in enumerate(["net1101", "net1102", "net1103"]):
            r = [
                next(
                    r
                    for r in read(TABLES / t / "paired.csv")
                    if r["dataset"] == "all" and r["method"] == m and r["ref"] == "full"
                )
                for t in tags
            ]
            v = values(r, k, 100)
            lo = values(r, k + "_lo", 100)
            hi = values(r, k + "_hi", 100)
            a.errorbar(
                v,
                x + (j - 1) * 0.19,
                xerr=np.array([v - lo, hi - v]),
                fmt="o",
                ms=4,
                lw=1.4,
                capsize=2,
                color=[SEA, CYAN, PURPLE][j],
                label=str(1101 + j),
            )
        a.axvline(-1 if i == 0 else 25, color=RUST, lw=1.2, ls="--")
        a.grid(axis="x", color=FOG)
        a.set_yticks(x, names)
        a.invert_yaxis()
        a.set_xlabel(l)
        a.set_title("Paired success" if i == 0 else "Narrow-phase work", loc="left")
        if i == 0:
            a.legend(ncol=3, loc="lower left", bbox_to_anchor=(-0.07, -0.39))
    note(
        f,
        "Dashed lines: −1 pp noninferiority margin and 25% query target. Each training seed is paired separately. Public intervals resample maps.",
    )
    finish(f, "05_learning")


def route():
    f, ax = figure(
        "06    /    Complete routes",
        "Moving a stop boundary can reopen a route",
        "All 3,295 valid original start–goal pairs, including 245 directly safe routes. Separate 500 ms planning clock.",
        gap=0.42,
    )
    d = table("route_total")
    keys = ["locked", "expand", "halt", "still", "turn", "reserveshiftflow", "adaptive"]
    labs = ["Locked", "Expand", "Halt", "Fixed yaw", "Turn", "Shift + flow", "Retry"]
    colors = [MUTED, CYAN, INK, SEA, SEA, PURPLE, GOLD]
    if (TABLES / "joint_original" / "summary.csv").exists():
        d["bracket"] = table("joint_original")["bracket"]
        keys += ["bracket"]
        labs += ["Tile graph"]
        colors += [RUST]
    r = keylist(d, keys)
    bars(ax[0], values(r, scale=100), labs, colors)
    ax[0].set_title("Strict end-to-end success", loc="left")
    ax[0].set_xlabel("Success  (%)")
    ax[0].axvline(100 * 3123 / 3295, ls=":", lw=1.0, color=INK)
    a = ax[1]
    a.set_title("Online vs supplementary cost", loc="left")
    x = np.arange(len(labs))
    a.barh(x, values(r, "ms"), 0.58, color=SEA, label="Online mean")
    a.barh(
        x,
        values(r, "audit"),
        0.58,
        left=values(r, "ms"),
        color=SKY,
        label="Extra audit",
    )
    a.scatter(values(r, "p95"), x, color=INK, marker="|", s=70, label="Online P95")
    a.invert_yaxis()
    a.set_yticks(x, labs)
    a.set_xlabel("Time per task  (ms)")
    a.grid(axis="x", color=FOG)
    a.legend(ncol=3, loc="lower right", bbox_to_anchor=(1, -0.38))
    note(
        f,
        "Locked and Expand start from the cached front-end construction. The rest change the front end or retry with one. Dotted mark: geometric ceiling.",
    )
    f.subplots_adjust(left=0.13)
    finish(f, "06_routes")


if __name__ == "__main__":
    overview()
    public()
    gaps()
    runtime()
    learning()
    route()
