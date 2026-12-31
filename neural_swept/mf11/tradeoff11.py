"""Recreate supplementary proposal-margin and reachability timing panels."""

from indoor_plot11 import (
    plt,
    np,
    OUT,
    page,
    panel,
    finish,
    read,
    teal,
    navy,
    ink,
    light,
    orange,
    gray,
    Line2D,
)
import sys


def extra():
    arms = ["gate_joint", "allow_joint", "high_joint", "refine_wide_joint"]
    labels = ["Original target", "Shared allowance", "Fixed 138 mm", "L-BFGS 138 mm"]
    colors = [ink, navy, teal, orange]
    marks = ["o", "s", "^", "D"]
    f = page(
        "How much clearance remains on the accepted trajectories?",
        "All attempts in the denominator   /   35 ms backend   /   each stored trajectory is rechecked at stricter thresholds, without reoptimizing",
        "The 90 mm gate is unchanged. Separate runs on historical windows and new queries. Unresolved checks receive no credit.",
    )
    allrows = []
    for i, (split, title) in enumerate(
        [("original", "Original windows"), ("even5", "New endpoints on 30 layouts")]
    ):
        root = OUT / "tables" / ("reserve_" + split)
        rows = [r for r in read(root / "margin_counts.csv") if r["split"] == "all"]
        ax = f.add_axes([0.083 + i * 0.48, 0.205, 0.378, 0.495])
        ax2 = None
        for j, arm in enumerate(arms):
            count = sorted(
                [r for r in rows if r["method"] == arm],
                key=lambda r: int(r["extra_um"]),
            )
            x = 90 + np.array([float(r["extra_um"]) / 1000 for r in count])
            y = 100 * np.array([float(r["fraction"]) for r in count])
            assert x[0] == 90 and x[-1] == 140 and np.all(np.diff(y) <= 1.0e-9)
            n = int(count[0]["n"])
            for v, s in zip(x, count):
                allrows.append(dict(s, experiment=split, check_mm=v))
            ax.plot(
                x,
                y,
                color=colors[j],
                marker=marks[j],
                markersize=5.5,
                lw=2,
                markeredgewidth=0.65,
                markeredgecolor="white",
            )
            val = float(y[x == 110][0])
            off = (4, 6) if j != 3 or i == 0 else (4, -13)
            ax.annotate(
                f"{val:.1f}%",
                (110, val),
                xytext=off,
                textcoords="offset points",
                fontsize=9.2,
                weight="bold",
                color=colors[j],
                bbox=dict(fc="white", ec="none", alpha=0.84, pad=0.4),
            )
        ax.axvline(110, color=light, lw=0.9, alpha=0.7, ls=":", zorder=-1)
        panel(ax, f"{'AB'[i]}   {title}  ·  n = {n:,}")
        ax.grid(axis="y", color=gray, alpha=0.52, lw=0.6)
        ax.set(
            xlim=(89, 141),
            ylim=(-3, 93),
            xticks=[90, 100, 110, 120, 130, 140],
            yticks=[0, 20, 40, 60, 80],
        )
        ax.set_xlabel("Clearance tested on the same path (mm)", labelpad=6)
        if i == 0:
            ax.set_ylabel("Share certified (%)", labelpad=8)
    f.legend(
        [Line2D([], [], lw=2, marker=m, color=c) for c, m in zip(colors, marks)],
        labels,
        loc="center",
        bbox_to_anchor=(0.493, 0.795),
        frameon=False,
        ncol=4,
        columnspacing=1.9,
    )
    finish(f, "26_reserve", allrows)


def order():
    arms = ["detour_joint", "pin_joint", "defer_joint", "no_cut_joint", "crop_joint"]
    labels = [
        "Full check first",
        "Endpoint first",
        "Defer full check",
        "No graph cut",
        "Crop first",
    ]
    xlabels = ["ROS 2", "Laser", "New pairs", "IPA"]
    groups = ["ros2", "bonn", "laserhold", "ipa"]
    colors = [ink, navy, "#986713", orange, teal]
    rows = []
    for split in groups:
        d = OUT / "tables" / ("order2_" + split)
        vs = read(d / "map_signs.csv")
        summ = [r for r in read(d / "summary.csv") if r["dataset"] == "all"]
        t = {r["method"]: r for r in summ}
        for method in arms:
            a = t[method]
            r = dict(source=split, method=method)
            r.update(
                {
                    k: float(a[k])
                    for k in [
                        "n",
                        "ok",
                        "timeout",
                        "ms",
                        "p95",
                        "queries",
                        "area_checks",
                    ]
                }
            )
            if method == "crop_joint":
                (diff,) = [
                    z for z in vs if z["method"] == method and z["ref"] == arms[0]
                ]
                r.update(
                    {
                        k: 100 * float(diff[k])
                        for k in (
                            "time_reduction",
                            "time_reduction_lo",
                            "time_reduction_hi",
                        )
                    }
                )
            rows.append(r)
    f = page(
        "Where to check connectivity on fine maps",
        "Five dispatch rules   /   the same solver and 90 mm release checks   /   all times include late and rejected attempts",
        "Bars show the mean over all windows. Intervals resample maps. The two laser groups reuse three maps. ROS 2 has just two maps.",
    )
    ax = f.add_axes([0.073, 0.224, 0.49, 0.48])
    panel(ax, "A   Time spent per attempt")
    for i, arm in enumerate(arms):
        y = [r["ms"] for r in rows if r["method"] == arm]
        ax.bar(
            np.arange(4) + (i - 2) * 0.158,
            y,
            width=0.142,
            color=colors[i],
            label=labels[i],
        )
    ax.set_xticks(np.arange(4), xlabels)
    ax.set_ylabel("Backend time (ms)", labelpad=6)
    ax.grid(axis="y", lw=0.6, color=gray, alpha=0.55)
    ax.set_axisbelow(True)
    h, l = ax.get_legend_handles_labels()
    f.legend(
        h,
        l,
        loc="center",
        bbox_to_anchor=(0.483, 0.797),
        frameon=False,
        ncol=5,
        columnspacing=1.6,
        handlelength=1.3,
    )
    a = f.add_axes([0.678, 0.224, 0.265, 0.48])
    panel(a, "B   Crop vs full check first")
    a.axvline(0, ls=":", color=light, zorder=0)
    for i, r in enumerate(t for t in rows if t["method"] == "crop_joint"):
        x, lo, hi = [
            r[k] for k in ("time_reduction", "time_reduction_lo", "time_reduction_hi")
        ]
        a.plot([lo, hi], [i, i], color=teal, lw=2.1)
        a.scatter(
            x, i, s=46, marker="o", color=teal, edgecolors="white", lw=0.8, zorder=3
        )
        a.annotate(
            f"{x:.1f}%",
            (x, i),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            color=ink,
            weight="bold",
            fontsize=9,
        )
    a.set(ylim=(3.39, -0.58), yticks=np.arange(4), yticklabels=xlabels)
    a.set_xlabel("Mean time reduction  ·  95% CI (%)", labelpad=6)
    a.margins(x=0.07)
    finish(f, "27_order", rows)


if __name__ == "__main__":
    for op in sys.argv[1:] or ["extra", "order"]:
        {"extra": extra, "order": order}[op]()
