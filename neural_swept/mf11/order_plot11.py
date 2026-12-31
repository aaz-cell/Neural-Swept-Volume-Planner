"""Time attribution for *all* fine maps, separating immediate fixed-end witnesses."""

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
    gray,
    Line2D,
)

GROUPS = [
    ("order2_ros2", "pooled", "ROS 2"),
    ("order2_bonn", "pooled", "Laser"),
    ("order2_laserhold", "pooled", "Laser, new pairs"),
    ("order2_ipa", "pooled", "IPA"),
    ("bins_window", "plain", "IPA, new pairs"),
    ("bins_window", "bins", "IPA, bins"),
]


def run():
    f = page(
        "Early endpoint refusals explain much of the speed gain",
        "Endpoint and local connectivity checks first vs full check first   /   matched paths on each split   /   35 ms window budget",
        "Indicators are measured on the input before optimization. The two new IPA views share endpoints. Samples across rows are not independent.",
    )
    a = f.add_axes([0.142, 0.201, 0.331, 0.508])
    b = f.add_axes([0.573, 0.201, 0.382, 0.508])
    panel(a, "A   Number of input windows")
    panel(b, "B   Mean time reduction and 95% CI")
    rows = []
    for j, (tag, subset, label) in enumerate(GROUPS):
        data = read(OUT / "tables" / tag / "screen_pairs.csv")
        arm = {
            r["scope"]: r
            for r in data
            if r["group"] == subset and r["ref"] == "detour_joint"
        }
        assert set(arm) == {"all", "immediate", "remaining"}
        total = int(arm["all"]["n"])
        n = int(arm["immediate"]["n"])
        keep = int(arm["remaining"]["n"])
        assert total == n + keep
        a.barh(j, n / total, height=0.6, color=navy)
        a.barh(j, keep / total, height=0.6, left=n / total, color="#e1ebf3")
        a.text(
            0.5 * n / total,
            j,
            str(n),
            ha="center",
            va="center",
            color="white",
            weight="bold",
            fontsize=10,
        )
        a.text(
            1.0 - 0.5 * keep / total,
            j,
            str(keep),
            ha="center",
            va="center",
            color=ink,
            weight="bold",
            fontsize=10,
        )
        for kind, delta, m, c in [
            ("all", -0.13, "o", teal),
            ("remaining", 0.13, "D", ink),
        ]:
            r = arm[kind]
            mi, lo, hi = [
                100 * float(r[k])
                for k in ("time_reduction", "time_reduction_lo", "time_reduction_hi")
            ]
            b.plot([lo, hi], [j + delta] * 2, lw=1.9, c=c)
            b.scatter(
                mi, j + delta, marker=m, s=50, color=c, zorder=3, ec="white", lw=0.8
            )
        rows.extend(dict(tag=tag, label=label, **r) for r in arm.values())
    for ax in (a, b):
        ax.set_ylim(5.6, -0.6)
        ax.set_yticks(range(len(GROUPS)))
        ax.grid(axis="y", lw=0.55, color=gray, alpha=0.45)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.axhline(3.5, ls=":", lw=1, color=light)
    a.set_yticklabels([r[2] for r in GROUPS])
    a.set(
        xlim=(0, 1),
        xticks=[0, 0.25, 0.5, 0.75, 1.0],
        xticklabels=["0", "25", "50", "75", "100"],
    )
    a.set_xlabel("Proportion of windows (%)", labelpad=6)
    b.set(yticklabels=[], xlim=(-4, 40), xticks=[0, 10, 20, 30, 40])
    b.set_xlabel("Time reduction (%)", labelpad=6)
    b.axvline(0, ls=":", lw=1, color=light)
    f.legend(
        [
            Line2D([], [], marker="s", color=c, lw=0, markersize=10)
            for c in (navy, "#e1ebf3")
        ],
        ["Immediate refusal", "Remaining"],
        loc="center",
        frameon=False,
        bbox_to_anchor=(0.296, 0.797),
        ncol=2,
        columnspacing=1.25,
        handletextpad=0.4,
    )
    f.legend(
        [
            Line2D([], [], marker=m, color=c, lw=1.6)
            for m, c in [("o", teal), ("D", ink)]
        ],
        ["All windows", "Remaining only"],
        loc="center",
        frameon=False,
        bbox_to_anchor=(0.75, 0.797),
        ncol=2,
        columnspacing=1.4,
    )
    finish(f, "28_endpoints", rows)


if __name__ == "__main__":
    run()
