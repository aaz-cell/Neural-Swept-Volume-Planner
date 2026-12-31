"""Outcome and cost figures. Sources are kept next to the vector versions."""

from figures11 import *
from collections import Counter
from protocol import load as scene_data


def feasibility():
    book = read(OUT / "closure.csv")
    outcomes = {r["uid"]: r["outcome"] for r in book}
    rows = []
    for ds in DATASETS + ["all"]:
        a = [
            x
            for x in read(OUT / "parity_original.csv")
            if x["method"] == "memo" and (ds == "all" or x["dataset"] == ds)
        ]
        assert all(outcomes[x["uid"]] == "feasible" for x in a if int(x["success"]))
        d = Counter(outcomes[x["uid"]] for x in a)
        on = sum(int(x["success"]) for x in a)
        counts = dict(
            online=on,
            offline=d["feasible"] - on,
            endpoint=d["fixed_endpoint"],
            disconnected=d["geometry_path"] + d["nav_ball"],
            horizon=d["duration"],
        )
        assert sum(counts.values()) == len(a)
        rows.append(dict(dataset=ds, n=len(a), **counts))
    write(FIG / "10_bounds.csv", rows)
    fig = plt.figure(figsize=(10.5, 5.6))
    title(
        fig,
        "10   /   Attainability",
        "Which windows have a feasible repair at fixed duration?",
        "Original 3,050 first windows. The same geometric endpoints, PVA conditions and total duration are required.",
    )
    a = fig.add_axes([0.117, 0.211, 0.523, 0.48])
    b = fig.add_axes([0.681, 0.211, 0.3, 0.48])
    x = np.arange(len(rows))
    base = np.zeros(len(rows))
    fields = ("online", "offline", "endpoint", "disconnected", "horizon")
    colors = (SEA, CYAN, GOLD, RUST, PURPLE)
    labels = ("35 ms", "Offline only", "Endpoints", "No path", "Too short")
    for k, col, label in zip(fields, colors, labels):
        y = np.array([100 * r[k] / r["n"] for r in rows])
        a.barh(x, y, left=base, height=0.61, color=col, label=label)
        base += y
    a.set_yticks(x, [DS[r["dataset"]] for r in rows])
    a.set_xlim(0, 100)
    a.invert_yaxis()
    a.set_xlabel("Share of repair tasks (%)")
    a.set_ylim(len(rows) - 0.5, -0.5)
    a.grid(axis="x", color=FOG, linewidth=0.75)
    b.axis("off")
    b.set_xlim(-0.6, 4.6)
    b.set_ylim(len(rows) - 0.5, -0.5)
    for j, label in enumerate(("35 ms", "Later", "Fixed", "Path", "Time")):
        b.text(
            j, -0.72, label, ha="center", va="bottom", color=colors[j], weight="bold"
        )
        for i, row in enumerate(rows):
            b.text(
                j,
                i,
                f"{row[fields[j]]:,}",
                ha="center",
                va="center",
                color=INK if row[fields[j]] else GREY,
                weight="bold" if i == len(rows) - 1 else "normal",
            )
    for ax in [a, b]:
        ax.axhline(len(rows) - 1.5, c=INK, lw=0.6)
    a.legend(
        loc="lower left",
        bbox_to_anchor=(-0.04, 1.08),
        ncol=5,
        columnspacing=1.2,
        handlelength=1.4,
    )
    note(
        fig,
        "Memo, parity protocol. Offline positives allow extra interior knots. Negative tests are necessary conditions for this fixed problem.",
    )
    finish(fig, "10_bounds")


def trajectory(g, body, c, t, m):
    u = (np.arange(m) / m * t[:, None]).reshape(-1)
    p = sample(c, t, m)
    flat = np.r_[u, 0.0]
    z = np.power(np.r_[u, t[-1]][:, None], np.arange(5))
    deriv = c[:, 1:] * np.arange(1, 6)[None, :, None]
    d = np.einsum(
        "ij,ijk->ik", z, np.concatenate([np.repeat(deriv, m, axis=0), deriv[-1:]])
    )
    t0 = np.r_[np.cumsum(t) - t, t.sum()]
    times = flat + np.r_[np.repeat(t0[:-1], m), t0[-1]]
    return p, times, g.distances(body, p), np.linalg.norm(d[:, :2], axis=1)


def horizons():
    uid = "random.random512-25-0.map.1712"
    job = next(k for k in old.spec() if k[1] == "random512-25-0.map")
    g, all_items = scene_data(job)
    sc = next(s for r, s in all_items if key(r) == uid)
    body = partition(sc[0])[0]
    with np.load(OUT / "cones" / "certified.npz", allow_pickle=False) as z:
        c, t = z["c"], z["t"]
    assert abs(sum(t) - sum(sc[2])) < 1.0e-7
    init = sample(coeff(sc[1], sc[2]), sc[2], 40)
    p, times, clear, v = trajectory(g, body, c, t, 6)
    assert clear.min() >= 0.09 and v.max() < 1.25001
    fig = plt.figure(figsize=(11.3, 6.15))
    title(
        fig,
        "11   /   Fixed duration",
        "A 45.6 s window in a dense Random map",
        "The final offline witness used 480 pieces. A conservative full-trajectory lower bound of 90.000091 mm leaves almost no margin.",
    )
    a = fig.add_axes([0.07, 0.16, 0.425, 0.535])
    b = fig.add_axes([0.595, 0.435, 0.365, 0.248])
    d = fig.add_axes([0.595, 0.166, 0.365, 0.176])
    xy = g.local(p[:, :2])
    original = g.local(init[:, :2])
    scene(a, g, np.concatenate((xy, original)), 1.0)
    a.plot(*original.T, color=RUST, ls="--", lw=1.2, label="Input")
    a.plot(*xy.T, color=SEA, lw=1.8, label="Verified")
    for pose in p[::160]:
        a.add_patch(
            Polygon(
                footprint(g, body, pose),
                facecolor=mpl.colors.to_rgba(SEA, 0.14),
                edgecolor=SEA,
                linewidth=0.6,
            )
        )
    a.scatter(*xy[[0, -1]].T, c=[CYAN, INK], s=20, zorder=5)
    a.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, 1.16))
    b.plot(times, clear * 1000, lw=1, color=SEA)
    b.axhline(90, color=RUST, ls="--", linewidth=1)
    b.set_ylim(bottom=0)
    b.set_xticklabels([])
    panel(b, "Clearance along the verified trajectory", "mm")
    d.plot(times, v, color=CYAN, lw=1.2)
    d.axhline(1.25, color=RUST, ls="--", linewidth=1)
    d.set_ylim(-0.03, 1.37)
    d.set_ylabel("Speed (m/s)")
    d.set_xlabel("Time (s)")
    for ax in [d, b]:
        ax.set_xlim(0, t.sum())
        ax.grid(axis="y", color=FOG)
    note(
        fig,
        "Task 1712. Lines show sampled GEOS distances and velocities. Independent continuous checks decide acceptance. Offline diagnosis only.",
    )
    write(
        FIG / "11_duration.csv",
        [
            dict(time=s, x=y[0], y=y[1], yaw=y[2], sample=d, speed=w)
            for s, y, d, w in zip(times, p, clear, v, strict=True)
        ],
    )
    finish(fig, "11_duration")


def scan():
    from slam11 import real_map, real_jobs, prepare_real
    from trial11 import shapes

    shapes()
    uid = "ros2.glass.27.rect.0.05"
    r = next(
        r
        for r in read(OUT / "scan_book.csv")
        if r["uid"] == uid and r["kind"] == "local"
    )
    assert r["outcome"] == "constructed"
    job = next(k for k in real_jobs() if k[1] == "glass" and k[2] == "rect")
    g, _ = real_map("glass")
    sc = next(s for m, s in prepare_real(job) if m["uid"] == uid)
    with np.load(OUT / r["archive"], allow_pickle=False) as z:
        c, t = z[r["key"] + "_c"], z[r["key"] + "_t"]
        assert hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest() == r["coef_sha"]
    body = partition(sc[0])[0]
    fig = plt.figure(figsize=(10.5, 5.75))
    title(
        fig,
        "12   /   Recorded map",
        "A wider spatial search can reveal a detour",
        "Glass map · local task 27 · 26 s. The map is recorded. All trajectories and tests are offline simulation.",
    )
    a = fig.add_axes([0.07, 0.17, 0.45, 0.52])
    b = fig.add_axes([0.604, 0.2, 0.36, 0.445])
    data = []
    # Display only coordinates, poses and measured distances, not the source raster.
    for label, C, T, color, ls in [
        ("Input", coeff(sc[1], sc[2]), sc[2], RUST, "--"),
        ("Detour", c, t, SEA, "-"),
    ]:
        p, times, d, v = trajectory(g, body, C, T, 64)
        origin = sc[1][0, :2]
        xy = p[:, :2] - origin
        a.plot(*xy.T, ls=ls, color=color, lw=1.8, label=label)
        if label == "Detour":
            assert d.min() >= 0.09
        for pose in p[:: max(len(p) // 7, 1)]:
            a.add_patch(
                Polygon(
                    body @ old.rot(pose[2]).T + pose[:2] - origin,
                    edgecolor=color,
                    facecolor=mpl.colors.to_rgba(color, 0.07),
                    linewidth=0.67,
                )
            )
        a.scatter(*xy[[0, -1]].T, color=INK, s=14, zorder=5)
        b.plot(times, d * 1000, color=color, ls=ls, lw=1.5, label=label)
        data.extend(
            dict(plan=label, s=s, x=u[0], y=u[1], yaw=u[2], sample=v)
            for u, s, v in zip(p, times, d, strict=True)
        )
    a.set_aspect("equal")
    a.set_xlabel("Relative x (m)")
    a.set_ylabel("Relative y (m)")
    b.axhline(90, ls=":", c=INK, lw=0.9)
    b.text(t.sum() * 0.994, 99, "90 mm", ha="right", va="bottom", fontsize=8)
    b.set_xlabel("Time (s)")
    b.set_xlim(0, t.sum())
    b.set_ylim(bottom=-10)
    panel(b, "Unsigned footprint clearance", "mm")
    a.grid(c=FOG)
    a.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.155))
    note(
        fig,
        "Relative poses use the original map axes. Unsigned distance is zero on overlap. Full occupied cells were verified.",
    )
    write(FIG / "12_glass.csv", data)
    finish(fig, "12_glass")


if __name__ == "__main__":
    pin()
    for cmd in sys.argv[1:] or ("bounds", "duration", "glass"):
        {"bounds": feasibility, "duration": horizons, "glass": scan}[cmd]()
