"""Figures for verification latency and the audited end-to-end comparisons.

All points come from paired logs. Times stop at the indicated online gate,
with no time credit added for failed instances or for the independent replay.
"""

from figures11 import *
from stats11 import arr, load as observations


def deadline():
    fig, (a, b) = figure(
        "13   /   Verification cost",
        "Pay for independent verification inside 35 ms",
        "Same proposals and continuous acceptance criteria. Each timing run includes failures. Rejected proposals stay rejected.",
        figsize=(10.8, 5.65),
        gap=0.28,
    )
    colors = [RUST, PURPLE, SEA]
    sets = [
        ("veto", "nearest", "Full nearest"),
        ("together", "checked", "Level tests"),
        ("together", "shared", "Shared tree"),
    ]
    rows = []
    for k, ax in enumerate((a, b)):
        split = ["original", "sealed"][k]
        y = np.arange(3)[::-1]
        counts = []
        for m, (src, method, short) in enumerate(sets):
            tag = src + "_" + split
            r = table(tag)[method]
            ok, tout, n = int(r["ok"]), int(r["timeout"]), int(r["n"])
            x, q = float(r["ms"]), float(r["p95"])
            counts.append((short, ok, tout))
            ax.plot([x, q], [y[m]] * 2, c=colors[m], lw=2, solid_capstyle="round")
            ax.scatter(
                [x], [y[m]], marker="o", s=58, c=colors[m], zorder=3, edgecolors="white"
            )
            ax.scatter(
                [q], [y[m]], marker="|", linewidths=2, s=160, color=colors[m], zorder=3
            )
            ax.text(
                x,
                y[m] - 0.2,
                f"{x:.1f}",
                ha="center",
                va="top",
                color=colors[m],
                fontsize=9,
            )
            ax.text(
                q, y[m] + 0.17, f"{q:.1f}", ha="center", color=colors[m], fontsize=9
            )
            ax.text(
                603,
                y[m],
                f"{ok:,} / {n:,}",
                ha="right",
                va="center",
                color=INK,
                fontsize=9,
            )
            rows.append(dict(protocol=tag, label=short, **r))
        ax.set_yticks(y, [c[0] for c in counts])
        ax.axvline(35, ls=(0, (3, 3)), lw=1, color=GREY, zorder=0)
        ax.set_xlim(3, 625)
        ax.set_xscale("log")
        ax.set_ylim(-0.6, 2.67)
        ax.set_xticks([5, 10, 20, 35, 70, 150], ["5", "10", "20", "35", "70", "150"])
        ax.minorticks_off()
        ax.grid(axis="x", c=FOG)
        ax.set_title(
            ["A     Original windows", "B     New maze and random windows"][k],
            loc="left",
        )
        ax.set_xlabel("Latency (ms, log scale)")
    a.legend(
        handles=[
            Line2D([], [], c=INK, marker="o", lw=0, label="Mean"),
            Line2D(
                [], [], c=INK, marker="|", markersize=12, lw=0, label="95th percentile"
            ),
            Line2D([], [], c=GREY, ls="--", lw=1, label="Deadline"),
        ],
        ncol=3,
        loc="lower left",
        bbox_to_anchor=(0.08, 1.12),
        borderaxespad=0.0,
    )
    note(
        fig,
        "Numbers at right show verified tasks within budget. Full nearest and level tests were also compared in a separate paired run. See veto_* and together_* tables.",
    )
    write(FIG / "13_deadline.csv", rows)
    finish(fig, "13_deadline")


def audit():
    labels = [
        "Row8",
        "A3",
        "Long",
        "Zero prior",
        "Conflict",
        "Multimodal",
        "Solid",
        "+ recovery",
    ]
    methods = ["B2", "B3", "B5", "C0", "C5", "C6", "base", "gate"]
    rows = []
    fig, (a, b) = figure(
        "14   /   Common verifier",
        "When the same clock includes every safety gate",
        "Single-window repair. Pose checks, continuous limits, interval geometry and independent GEOS predicates share one deadline.",
        figsize=(11, 6),
        gap=0.26,
        gridspec_kw={"width_ratios": [1.12, 1]},
    )
    s = "oneclock_original"
    matrix = [table(s, ds) for ds in DATASETS]
    value = np.array([[float(d[k]["rate"]) * 100 for d in matrix] for k in methods])
    pal = LinearSegmentedColormap.from_list(
        "sea", ["#F1F6F5", "#A3D8CC", "#287D76", "#163D4B"]
    )
    a.imshow(value, cmap=pal, vmin=0, vmax=100, aspect="auto")
    a.set_yticks(range(len(labels)), labels)
    a.set_xticks(range(len(matrix)), [DS[k] for k in DATASETS])
    a.tick_params(length=0, pad=5)
    for i, j in np.ndindex(value.shape):
        a.text(
            j,
            i,
            f"{value[i,j]:.1f}",
            color=INK if value[i, j] < 57 else "white",
            fontsize=8,
            ha="center",
            va="center",
        )
        rows.append(dict(tag=s, **matrix[j][methods[i]]))
    a.set_title("A     Success by source (%)", loc="left")
    y = np.arange(len(methods))
    for n, (tag, c, name, marker) in enumerate(
        [
            (s, SEA, "Original", "o"),
            ("oneclock_sealed", PURPLE, "New maze and random", "s"),
        ]
    ):
        t = table(tag)
        dy = (n - 0.5) * 0.31
        for i, m in enumerate(methods):
            r = t[m]
            x = 100 * float(r["rate"])
            rows.append(dict(tag=tag, **r))
            b.hlines(i + dy, 0, x, color=c, lw=1.05, alpha=0.65)
            b.scatter(
                x,
                i + dy,
                color=c,
                s=24,
                marker=marker,
                zorder=3,
                label=name if i == 0 else None,
            )
            b.text(
                x + 2, i + dy, f"{x:.1f}", ha="left", va="center", color=c, fontsize=8
            )
    b.set_yticks(y, labels)
    b.set_ylim(7.5, -0.5)
    b.set_xlim(0, 102)
    b.grid(axis="x", color=FOG)
    b.set_title("B     Within 35 ms (%)", loc="left")
    b.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.11), borderaxespad=0.0)
    note(
        fig,
        "Every fixed-endpoint violation stays in the denominator. No extra time is given for retries. The separate archival replay can only remove passes.",
    )
    write(FIG / "14_audit.csv", rows)
    finish(fig, "14_audit")


def queues():
    fig, (a, b) = figure(
        "15   /   End-to-end search",
        "Search cost with identical priorities and tie breaks",
        "Complete routes. Paired trials compare a binary heap with a bounded integer bucket queue under a 500 ms deadline.",
        figsize=(10.8, 5.8),
        gap=0.27,
    )
    tags = ["wave_original", "wave_sealed", "city_route"]
    rows = []
    for k, (tag, c, label) in enumerate(
        zip(
            tags,
            [SEA, PURPLE, RUST],
            ["Original", "New maze and random", "Street sizes"],
        )
    ):
        v = observations([tag])
        maps = [
            {r["uid"]: r for r in v if r["method"] == m} for m in ("heap", "bucket")
        ]
        both = 0
        assert maps[0].keys() == maps[1].keys()
        for uid, r in maps[0].items():
            t = maps[1][uid]
            if "timeout" not in (r["reason"], t["reason"]):
                assert (r["reason"], r.get("coef_sha")) == (
                    t["reason"],
                    t.get("coef_sha"),
                )
                both += 1
            rows.append(
                dict(
                    protocol=tag,
                    uid=uid,
                    name=r["name"],
                    heap=r["ms"],
                    bucket=t["ms"],
                    heap_reason=r["reason"],
                    bucket_reason=t["reason"],
                )
            )
        n = len(maps[0])
        paired = [np.array([float(x["ms"]) for x in vv.values()]) for vv in maps]
        for j, x in enumerate(paired):
            z = np.sort(x)
            a.step(
                z,
                np.arange(1, len(z) + 1) * 100 / len(z),
                where="post",
                c=c,
                ls="-" if j else "--",
                lw=1.5,
                label=label if j else None,
            )
        avg = [x.mean() for x in paired]
        b.plot(avg, [2 - k] * 2, c=c, lw=2)
        for j, x in enumerate(avg):
            b.scatter(
                x,
                2 - k,
                s=62,
                facecolor=c if j else "white",
                edgecolor=c,
                lw=1.6,
                zorder=3,
            )
            b.text(
                x,
                2 - k + (0.2 if j else -0.22),
                f"{x:.2f}",
                color=c,
                ha="center",
                va="center",
            )
        b.text(
            0.995,
            2 - k,
            f"{both:,} / {n:,}",
            ha="right",
            va="center",
            transform=b.get_yaxis_transform(),
            fontsize=8,
        )
    a.set_xscale("log")
    a.set_xlim(0.25, 600)
    a.set_ylim(0, 102)
    a.set_xticks(
        [0.5, 1, 5, 10, 50, 100, 500], ["0.5", "1", "5", "10", "50", "100", "500"]
    )
    a.set_xlabel("Total time (ms, log scale)")
    a.set_ylabel("Cumulative fraction (%)")
    a.set_title("A     Time including all failures", loc="left")
    a.legend(loc="lower right")
    a.grid(c=FOG)
    b.set_ylim(-0.6, 2.62)
    b.set_xlim(0, b.get_xlim()[1] * 1.30)
    b.set_yticks([2, 1, 0], ["Original", "Maze + Random", "Street sizes"])
    b.set_xlabel("Total time (ms)")
    b.set_title("B     Mean and jointly on-time count", loc="left")
    b.grid(axis="x", c=FOG)
    b.legend(
        handles=[
            Line2D([], [], marker="o", color=INK, mfc="white", ls="--", label="Heap"),
            Line2D([], [], marker="o", color=INK, label="Buckets"),
        ],
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(0.13, 1.12),
        borderaxespad=0.0,
    )
    write(FIG / "15_queues.csv", rows)
    note(
        fig,
        "The count at right includes both on-time successes and on-time refusals. On-time pairs must match on status and, when accepted, the full coefficient hash.",
    )
    finish(fig, "15_queues")


if __name__ == "__main__":
    pin()
    for opt in sys.argv[1:] or ["deadline", "audit", "queues"]:
        {"deadline": deadline, "audit": audit, "queues": queues}[opt]()
