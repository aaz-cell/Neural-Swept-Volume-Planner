"""Spatial versus temporal blind spots, with an independently bracketed example."""

from indoor_plot11 import (
    page,
    finish,
    ink,
    light,
    orange,
    navy,
    teal,
    gray,
    pale,
    blue,
    panel,
    plt,
    rot,
    OUT,
    read,
    Polygon,
    Rectangle,
    sh,
    np,
)
import json, sys
from protocol import old, load, coeff, partition, basis


def alias():
    proof = OUT / "portable/alias_edge"
    z = json.loads((proof / "summary.json").read_text())
    settings = z["settings"]
    timing = read(proof / "checks.csv")
    job = next(
        x
        for x in old.spec()
        if x[1] == settings["case"].split(".", 1)[-1].rsplit(".", 1)[0]
    )
    g, cases = load(job)
    n, q, t, ob = next(
        sc
        for m, sc in cases
        if int(m["id"]) == int(settings["case"].rsplit(".", 1)[-1])
    )
    b = partition(n)[0]
    c = coeff(q, t)
    i = settings["segment"]
    tw = z["witness_s"]
    ss = t[:i].sum()
    u = t[i] * settings["fraction"][0] / settings["fraction"][1]
    seconds = u + np.arange(-120, 121) * t[i] / (256 * 100)
    p = basis(seconds) @ c[i]
    d = g.distances(b, p) * 1000
    now = p[120]
    w = b @ rot(now[-1]) + now[:2]
    a = sh.Polygon(w)
    pt = sh.points(ob)
    k = sh.distance(a, pt).argmin()
    line = sh.get_coordinates(sh.shortest_line(a, g.tree.geometries[g.tree.nearest(a)]))
    linept = sh.get_coordinates(sh.shortest_line(a, pt[k]))
    assert (
        abs(tw - ss - u) < 1e-10
        and d[120] < settings["witness_ceiling_um"] / 1000
        and min(d[20], d[220]) >= settings["sample_floor_um"] / 1000
    )
    rows = [
        dict(
            panel="time",
            t_s=ss + x,
            distance_mm=y,
            sampled=int(j in (20, 220)),
            witness=int(j == 120),
        )
        for j, (x, y) in enumerate(zip(seconds, d))
    ]
    rows.extend(dict(panel="brackets", **r) for r in timing)
    for kind, v in [("robot", w), ("point", linept), ("solid", line)]:
        rows.extend(dict(panel="map", component=kind, x_m=x, y_m=y) for x, y in v)
    rows.extend(
        dict(panel="levels", **r)
        for r in read(OUT / "tables/before/sampling.csv")
        if r["dataset"] == "all"
    )
    f = page(
        "An 18.7 ms violation between two clear samples",
        "MovingAI Street   /   Milan_2_256, scenario 636    •    original trajectory    •    1.20 × 0.50 m footprint    •    90 mm required",
        "The line in B is a GEOS reconstruction for illustration. The time bracket and the continuous point-cloud result use independent enclosures.",
        6.1,
    )
    ax = f.add_axes([0.067, 0.231, 0.237, 0.491])
    panel(ax, "A   The wall corner")
    x0, y0 = settings["corner"]
    ax.set(xlim=(-0.185, 0.106), ylim=(-0.152, 0.151), aspect="equal")
    ax.add_patch(Rectangle((0, 0), 1, 1, color=gray))
    ax.add_patch(Polygon(w - [x0, y0], facecolor="#b3dad4", edgecolor=teal, lw=1.5))
    ax.plot(*(linept - [x0, y0]).T, color=navy, lw=1.7, ls="--")
    ax.plot(*(line - [x0, y0]).T, color=orange, lw=2.0)
    ax.scatter(*(linept[-1] - [x0, y0]), color=navy, s=29, zorder=3)
    ax.scatter(*(line - [x0, y0]).T, color=orange, s=22, zorder=4)
    ax.text(-0.173, -0.013, "Body", weight="bold", color=teal, rotation=65)
    ax.text(0.018, 0.10, "Solid", weight="bold")
    ax.annotate(
        "Point set",
        xy=(0.0, 0.072),
        xytext=(0.017, 0.049),
        size=9,
        color=navy,
        va="center",
    )
    ax.annotate(
        f"{1000*a.distance(pt[k]):.1f} mm",
        xy=(-0.040, 0.046),
        xytext=(-0.110, 0.099),
        arrowprops=dict(arrowstyle="-", color=navy),
        color=navy,
        weight="bold",
        size=9,
    )
    ax.annotate(
        f"{d[120]:.3f} mm",
        xy=(-0.044, -0.022),
        xytext=(-0.046, -0.09),
        color=orange,
        weight="bold",
        size=9,
        arrowprops=dict(arrowstyle="-", color=orange),
    )
    ax.set_xlabel("Offset from corner (m)")
    ax.set_xticks([-0.15, -0.10, -0.05, 0, 0.05, 0.10])
    ax.set_yticks([-0.1, 0, 0.1])
    ax.tick_params(labelsize=8.5)
    ax = f.add_axes([0.395, 0.236, 0.282, 0.48])
    panel(ax, "B   Inside one sampling gap")
    x = (seconds - u) * 1000
    lower = 1000 * (min(float(r["t0"]) for r in timing if r["state"] == "strict") - tw)
    upper = 1000 * (max(float(r["t1"]) for r in timing if r["state"] == "strict") - tw)
    ax.axvspan(lower, upper, facecolor="#fbe4dc")
    ax.axhline(90, color=ink, ls="--", lw=1)
    ax.plot(x, d, color=navy, lw=1.9)
    ax.fill_between(x, d, 90, where=d < 90, color=orange, alpha=0.3, interpolate=True)
    ax.scatter(
        x[[20, 220]], d[[20, 220]], edgecolors="white", color=navy, s=56, zorder=4
    )
    ax.scatter(0, d[120], s=30, color=orange, zorder=4)
    ax.set(
        xlim=(-18, 18),
        ylim=(89.72, 90.73),
        xlabel="Time from 41.31015625 s (ms)",
        ylabel="Area clearance (mm)",
    )
    ax.set_xticks([-15, -10, -5, 0, 5, 10, 15])
    ax.tick_params(labelsize=8.8)
    ax.text(
        -16, 90.60, "128 subintervals per segment", size=9.4, weight="bold", color=navy
    )
    ax.annotate(
        f"{d[20]:.3f}", xy=(x[20], d[20]), xytext=(-16.2, 90.23), size=9, color=navy
    )
    ax.annotate(
        f"{d[220]:.3f}", xy=(x[220], d[220]), xytext=(6.2, 90.43), size=9, color=navy
    )
    ax.annotate(
        "",
        xy=(lower, 89.8),
        xytext=(upper, 89.8),
        arrowprops=dict(arrowstyle="<->", color=orange, lw=1.5),
    )
    ax.text(
        (lower + upper) / 2,
        89.74,
        f"{(upper-lower):.4f} ms",
        ha="center",
        color=orange,
        weight="bold",
        size=9.5,
    )
    ax = f.add_axes([0.733, 0.238, 0.231, 0.49])
    ax.axis("off")
    panel(ax, "C   Independent checks")
    for j, (label, num, cc) in enumerate(
        [
            ("108 points, all times", "≥ 90 mm", teal),
            ("Full area at sample times", "≥ 90.069 mm", teal),
            ("Full area at witness", "< 89.858 mm", orange),
            (
                "Time below 90 mm",
                f"{z['violation_lower_ns']/1e6:.6f}–{z['violation_upper_ns']/1e6:.6f} ms",
                orange,
            ),
        ]
    ):
        y = 0.93 - 0.253 * j
        ax.text(0.005, y, label, color=light, transform=ax.transAxes, fontsize=9.9)
        ax.text(
            0.005,
            y - 0.105,
            num,
            color=cc,
            transform=ax.transAxes,
            fontsize=12 if j < 3 else 10.8,
            weight="bold",
        )
        if j < 3:
            ax.plot([0, 1], [y - 0.16] * 2, color=gray, transform=ax.transAxes, lw=0.8)
    f.text(
        0.045,
        0.093,
        "This was the sole confirmed initial deficit missed at 128 subdivisions among the 3,044 unsafe launches. The reconstruction uses unrounded poses.",
        size=9.4,
        color=light,
    )
    finish(f, "24_milan", rows)


def remainder():
    x = read(OUT / "tables/after/launch.csv")
    cases = [r for r in x if r["witness"] == "1"]
    vals = [int(r["hi"]) / 1000 for r in cases]
    assert len(x) == 3050 and len(cases) == 1659
    mats = read(OUT / "tables/after/transitions.csv")
    slopes = []
    f = page(
        "Most missed violations occur between support times",
        "MF10 C6    /    2,502 candidates passed the continuous point test    •    1,659 showed a full-area witness    •    required clearance 90 mm",
        "A and B describe the reconstructed C6 candidates. C starts fresh from each original MF10 input. The historical failures stay in the denominator.",
        6.25,
    )
    ax = f.add_axes([0.074, 0.268, 0.218, 0.429])
    panel(ax, "A   Deficits after the point test")
    ax.set_xlim(-0.56, 1.56)
    ax.set_ylim(-0.56, 1.56)
    ax.tick_params(labelsize=9)
    ax.set_xticks([0, 1], ["At knots", "Interior only"])
    ax.set_yticks([1, 0], ["At knots", "Interior only"], rotation=90, va="center")
    ax.set_ylabel("Before C6", labelpad=2)
    ax.set_xlabel("After C6", labelpad=7)
    lookup = {(v["start"], v["end"]): int(v["n"]) for v in mats}
    for i, a in enumerate(["knot", "interior"]):
        for j, b in enumerate(["knot", "interior"]):
            z = lookup[a, b]
            ax.add_patch(
                Rectangle(
                    (j - 0.49, 1 - i - 0.49),
                    0.98,
                    0.98,
                    facecolor=plt.get_cmap("Blues")(
                        0.10 + 0.81 * z / max(lookup.values())
                    ),
                )
            )
            ax.text(
                j,
                1 - i,
                f"{z:,}",
                fontsize=16,
                weight="bold",
                ha="center",
                va="center",
                color="white" if z > 500 else ink,
            )
    ax.spines[["bottom", "left"]].set_visible(False)
    ax = f.add_axes([0.401, 0.263, 0.221, 0.431])
    panel(ax, "B   Worst gap, full sweep")
    cut = [0, 50, 60, 70, 80, 85, 89, 90]
    labs = ["Map exit", "0–50", "50–60", "60–70", "70–80", "80–85", "85–89", "89–90"]
    total = 0
    for i, (a, b) in enumerate(zip([-1] + cut, cut)):
        z = sum(a < v <= b for v in vals)
        total += z
        col = orange if i in [0, 1] else navy
        ax.barh(7 - i, z, 0.67, color=col)
        ax.text(
            z + 10, 7 - i, f"{z:,}", va="center", fontsize=9, color=ink, weight="bold"
        )
        slopes.append(dict(panel="B", gap=labs[i], count=z))
    assert total == len(cases)
    ax.set(
        yticks=np.arange(8)[::-1],
        yticklabels=labs,
        xlabel="Number of failures",
        xlim=(0, 550),
    )
    ax.set_xticks([0, 200, 400])
    ax.text(
        0.01,
        1.014,
        "Minimum clearance (mm)",
        size=8.8,
        color=light,
        transform=ax.transAxes,
    )
    ax = f.add_axes([0.683, 0.259, 0.277, 0.43])
    panel(ax, "C   Recoveries out of 1,659")
    ax.set_xlim(0, 1695)
    ax.set_ylim(-0.7, 4.93)
    for i, (k, name) in enumerate(
        [
            ("cross_proxy", "Point proposals"),
            ("cross_proxy_cut", "Points + witness cuts"),
            ("cross_solid", "Solid proposals"),
            ("cross_solid_cut", "Solids + witness cuts"),
            ("joint_gate_joint", "Window reconstruction"),
        ]
    ):
        y = 4 - i
        z = sum(int(r[k]) for r in cases)
        col = teal if i == 4 else navy if i > 1 else blue
        ax.barh(y, 1659, 0.33, color=pale)
        ax.barh(y, z, 0.33, color=col)
        ax.text(0, y + 0.30, name, fontsize=9.2, va="baseline")
        ax.text(1659, y + 0.30, f"{z:,}", ha="right", weight="bold", color=ink)
        slopes.append(dict(panel="C", method=k, label=name, count=z))
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 500, 1000, 1500])
    ax.set_xlabel("Verified repairs")
    hidden = sum(int(r["hidden"]) for r in cases)
    f.text(
        0.048,
        0.136,
        f"{hidden:,} violations ({100*hidden/len(cases):.1f}%) would be missed by a solid check restricted to knots. Six candidates cross the map boundary.",
        size=9.4,
        color=ink,
    )
    f.text(
        0.048,
        0.093,
        "The first four rows in C share the original timing and knot counts. The last uses the later 35 ms protocol with support refinement.",
        size=9.3,
        color=light,
    )
    finish(f, "25_foreground", [dict(panel="A", **r) for r in mats] + slopes)


if __name__ == "__main__":
    alias()
    remainder()
