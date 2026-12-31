"""Supplementary evidence figures using stored trajectories and measured comparisons."""

from figures11 import *


def witness():
    example = "point_region"
    key = "initial_0"
    cfg, g, sc, rows, frames = load_case(example)
    rec = next(
        r
        for r in read(OUT / "cases" / "violation_intervals.csv")
        if r["case"] == example and r["frame"] == key
    )
    t0 = float(rec["time"])
    l = float(rec["left"])
    r = float(rec["right"])
    B = float(rec["speed_bound"])
    u = frames[key]
    j = int(rec["segment"])
    body = partition(sc[0])[0]
    tt = np.linspace(float(rec["bracket_left"]), float(rec["bracket_right"]), 601)
    q = basis(tt - sum(u["t"][:j])) @ u["c"][j]
    d = 1000 * np.maximum(0.0, g.distances(body, q))
    p = basis(t0 - sum(u["t"][:j])) @ u["c"][j]
    points = np.array([json.loads(rec[k]) for k in ("robot", "obstacle")])
    b, o = g.local(points)
    center = 0.5 * (b + o)
    fig, ax = figure(
        "07   /   Violation evidence",
        "A witness gives a certified unsafe time interval",
        f"Task {rec['uid']}. The proof uses the full footprint and a speed bound. The distance trace is for inspection only.",
        gap=0.21,
        figsize=(10, 5.8),
        width_ratios=[1, 1.55],
    )
    scene(ax[0], g, np.stack((center - 0.13, center + 0.13)), 0.33)
    a = ax[0]
    a.add_patch(
        Polygon(
            footprint(g, body, p), closed=True, facecolor=SKY, edgecolor=CYAN, lw=1.3
        )
    )
    a.plot([o[0], b[0]], [o[1], b[1]], "o-", color=RUST, ms=4, lw=1.7)
    a.annotate(
        f"{1000*float(rec['exact_unsigned']):.1f} mm",
        xy=center,
        xytext=(14, 40),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": RUST},
        color=RUST,
        fontweight="bold",
        bbox=dict(fc="white", ec="none", pad=2),
    )
    a.set_title(f"Closest pair at {t0:.2f} s", loc="left")
    a = ax[1]
    panel(a, "Search bracket and a proven subset", "Area clearance (mm)")
    a.axvspan(l, r, color=RUST, alpha=0.14, label="Certified violation")
    a.axhline(90, color=RUST, lw=1.1, ls="--")
    a.text(tt[-1], 93, "90 mm", ha="right", va="bottom", color=RUST, fontsize=8)
    a.plot(tt, d, color=CYAN, lw=2, label="Sampled for display")
    ds = 1000 * float(rec["exact_unsigned"])
    xx = np.linspace(l - 0.12, r + 0.12, 121)
    a.plot(
        xx,
        ds + 1000 * B * np.abs(xx - t0),
        lw=1.35,
        color=INK,
        label="Lipschitz upper bound",
    )
    a.plot(t0, ds, "o", color=RUST)
    a.set_xlim(tt[0], tt[-1])
    a.set_xlabel("Trajectory time (s)")
    a.set_ylim(0, max(172, d.max() + 8))
    a.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7)
    h = f"At least {(r-l)*1000:.1f} ms of this {(tt[-1]-tt[0]):.2f} s search bracket violate the threshold. A wider low-clearance region may exist."
    note(fig, h)
    finish(fig, "07_witness")


def sealed():
    tab = table("sealed_window")
    base = tab["B2"]
    n = int(base["n"])
    tags = ["B2", "B3", "B5", "C0", "C5", "C6", "dual_base", "dual_memo"]
    keys = ["Row8", "A3", "Long", "C0", "C5", "C6", "Fixed knots", "Reseed"]
    f, ax = figure(
        "08   /   Frozen confirmation",
        "Repair gains on previously unused maps",
        f"42 Maze and Random maps. {n:,} windows under the 35 ms protocol with separate veto replay. No pooling across training seeds.",
        gap=0.43,
        figsize=(10.6, 6.0),
    )
    bars(ax[0], values(keylist(tab, tags), scale=100), keys, [GREY] * 6 + [CYAN, SEA])
    ax[0].set_title("Window success", loc="left")
    ax[0].set_xlabel("Strictly verified   (%)")
    vals = read(TABLES / "sealed_window" / "paired.csv")
    gains = [
        next(
            x
            for x in vals
            if x["dataset"] == "all" and x["method"] == k and x["ref"] == r
        )
        for k, r in [
            ("dual_memo", "B2"),
            ("dual_memo", "C6"),
            ("dual_memo", "B5"),
            ("dual_base", "B2"),
            ("dual_memo", "dual_base"),
        ]
    ]
    lab = [
        "Reseed vs Row8",
        "Reseed vs C6",
        "Reseed vs Long",
        "Fixed vs Row8",
        "Reseed vs fixed",
    ]
    a = ax[1]
    y = np.arange(len(lab))
    a.set_yticks(y, lab)
    a.set_ylim(4.8, -0.7)
    a.axvline(0, color=GREY, ls="--", lw=1)
    a.set_xlim(-3, 94)
    a.grid(axis="x", color=FOG)
    for i, v in enumerate(gains):
        x, L, U = [100 * float(v[k]) for k in ("gain", "gain_lo", "gain_hi")]
        col = CYAN if i == 3 else SEA
        a.errorbar(
            x,
            i,
            xerr=np.array([[x - L, U - x]]).T,
            fmt="o",
            color=col,
            capsize=3,
            lw=1.5,
            ms=5.2,
        )
        a.text(
            x, i + 0.34, f"+{x:.1f}  [{L:.1f}, {U:.1f}]", size=8, ha="center", color=col
        )
    a.set_title("Paired change by comparator", loc="left")
    a.set_xlabel("Percentage points   (95% intervals)")
    f.subplots_adjust(left=0.118)
    note(
        f,
        "Fixed uses the original MINCO supports. Reseed may add stops inside the same window. Intervals resample all observations within a map together.",
    )
    finish(f, "08_confirmation")


def checks():
    rows = read(OUT / "review_all.csv")
    f, ax = figure(
        "09   /   Verification",
        "Changing the distance backend without changing the tests",
        f"MF10 time intervals and dense replay. {len(rows):,} curves, including rejected inputs and approved outputs. Times include both area checks where applicable.",
        gap=0.36,
    )
    for i, new in enumerate([False, True]):
        a = ax[i]
        v = [r for r in rows if (r["method"] != "input") == new]
        X = values(v, "geos_ms")
        Y = values(v, "scan_ms")
        assert all(r["geos_status"] == r["scan_status"] for r in v)
        lo = min(X.min(), Y.min()) * 0.8
        hi = max(X.max(), Y.max()) * 1.3
        a.loglog([lo, hi], [lo, hi], ls="--", color=GREY)
        a.scatter(
            X, Y, s=6, alpha=0.21, color=CYAN if not new else SEA, lw=0, rasterized=True
        )
        a.set_xlim(lo, hi)
        a.set_ylim(lo, hi)
        a.set_xlabel("Original distance evaluator   (ms)")
        a.set_ylabel("Batched distance evaluator   (ms)")
        a.set_title(
            ("Released trajectories" if new else "Initial trajectories")
            + f"   ·   n = {len(v):,}",
            loc="left",
        )
        a.text(
            0.04,
            0.93,
            f"Means   {X.mean():.2f}  →  {Y.mean():.2f} ms",
            size=8.3,
            color=INK,
            transform=a.transAxes,
            va="top",
        )
    f.subplots_adjust(left=0.105)
    note(
        f,
        "The dashed line denotes equal time. All paired dispositions agree, including six unresolved inputs. This plot isolates verification cost.",
    )
    finish(f, "09_verification")


if __name__ == "__main__":
    witness()
    sealed()
    checks()
