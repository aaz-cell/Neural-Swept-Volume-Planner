"""Recover the full-polygon vs hull difference on an actual accepted motion.

Use an exact binary64-as-rational calculation at one dyadic fraction of the
segment for a negative certificate. A positive verdict still requires all
continuous validators. No solution is proposed by this diagnostic.
"""

import math
import hashlib
from fractions import Fraction as Q

import numpy as np
import shapely as sh

from even4 import bodies, jobs, read_map, root
from protocol import OUT, partition, read, write, dump
from rescale11 import plan
from outer_int11 import witness

UID = "e4.room-32-32-4.map.0.bay11.100"
S = 12
U = Q(55, 64)
ORIGIN = np.array([7, 24])
LABEL = "17_notch"


def proof(c, t, body):
    """A point in the closed occupied square is closer than 9/100 metre."""
    # Verify that the vertical segment is material in the actual hull.
    assert sh.Polygon(body).equals(sh.box(-0.4, -0.3, 0.4, 0.3))
    assert c.shape[1:] == (6, 3) and len(c) == len(t) and len(t) > S
    at = U * Q(float(t[S]))
    x, y, h = [
        sum(Q(float(z)) * at**i for i, z in enumerate(column)) for column in c[S].T
    ]
    # Degree 64 Taylor polynomials at 0. Each next derivative is bounded by 1.
    deg = 64
    sin = sum((-1) ** (i // 2) * h**i / math.factorial(i) for i in range(1, deg + 1, 2))
    cos = sum((-1) ** (i // 2) * h**i / math.factorial(i) for i in range(0, deg + 1, 2))
    bound = abs(h) ** (deg + 1) / math.factorial(deg + 1)
    dx, dy = Q(int(ORIGIN[0])) - x, Q(int(ORIGIN[1])) - y
    err = bound * (abs(dx) + abs(dy))
    forward = dx * cos + dy * sin - Q(float(body[:, 0].max()))
    lateral = -dx * sin + dy * cos
    assert abs(lateral) + err < Q(0.3)
    assert 0 < forward - err < forward + err < Q(9, 100)
    # Machine-readable decimal bounds in 1e-12 m, rounded out by integers.
    r = 10**12

    def bounds(a):
        return [math.floor((a - err) * r), math.ceil((a + err) * r)]

    return dict(
        local_time_s=float(at),
        elapsed_s=float(sum(map(Q, t[:S])) + at),
        segment=S,
        numerator=U.numerator,
        denominator=U.denominator,
        pose=list(map(float, (x, y, h))),
        corner=ORIGIN.tolist(),
        trig_degree=deg,
        corner_projection_error_m=float(err),
        witness_dist_pm=bounds(forward),
        lateral_pm=bounds(lateral),
        contour="rect",
        cell_rc=[23, 7],
    )


def extract():
    bodies()
    items = read(root / "tasks.csv")
    meta = next(r for r in items if r["uid"] == UID)
    assert meta["front"] == "repair" and meta["name"] == "bay11"
    info = read(OUT / "reference_even4.csv")
    index = {r["uid"]: r for r in info if r["method"] == "gate"}
    source = index[UID]
    assert source["success"] == "1" and not int(source["wrong"])
    i = next(
        i
        for i, (m, r, _) in enumerate(jobs())
        if m["file"] == meta["map"] and r == float(meta["resolution"])
    )
    job = list(jobs())[i]
    assert source["archive"] == f"accepted_{i}.npz"
    g = read_map(job)[0]
    assert g.r == 1 and np.all(np.asarray(g.origin) == 0) and g.a[23, 7]
    assert not g.discs and source["record"] == "gate_" + meta["id"]
    from even4 import path

    with np.load(str(path(job)) + ".npz", allow_pickle=False) as raw:
        sc = (meta["name"], *(raw[meta["id"] + "_" + k] for k in "qtp"))
    with np.load(OUT / "reference_even4" / source["archive"], allow_pickle=False) as z:
        c, t = (z[source["record"] + k] for k in ("_c", "_t"))
    assert c.dtype == t.dtype == np.float64
    assert hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest() == source["coef_sha"]
    good = plan(g, sc, source, c, t, g.r)
    bad = plan(g, ("rect", *sc[1:]), source, c, t, g.r)
    assert good["verified"] and not bad["verified"] and bad["replay"] == "witness"
    assert bad["transport_sha"] == good["transport_sha"] == source["coef_sha"]
    b = partition("rect")[0]
    a = proof(c, t, b)
    assert witness(g, b, np.array(a["pose"])) == 23 * g.a.shape[1] + 7
    rect = index[UID.replace("bay11", "rect")]
    a.update(
        uid=UID,
        source_sha=source["coef_sha"],
        recess_pass=good["verified"],
        full_lower_m=float(source["lower"]),
        hull_replay=bad["replay"],
        alternative_rect_success=int(rect["success"]),
        alternative_rect_sha=rect["coef_sha"],
    )
    assert (
        not a["alternative_rect_success"]
        or a["alternative_rect_sha"] != a["source_sha"]
    )
    # A compact binary64 payload for a separate standard-library-only check.
    a["source_le_hex"] = (c.astype("<f8").tobytes() + t.astype("<f8").tobytes()).hex()
    dump(OUT / "figures" / (LABEL + ".json"), a)
    print({k: v for k, v in a.items() if k != "source_le_hex"}, flush=True)
    return g, c, t, a


def traces(g, c, t, a):
    y = np.arange(257) / 256
    p = (t[S] * y[:, None]) ** np.arange(6) @ c[S]
    assert np.allclose(p[220], a["pose"], rtol=0, atol=1.0e-12)
    d = {n: 1000 * g.distances(partition(n)[0], p) for n in ("rect", "bay11")}
    time = t[:S].sum() + y * t[S]
    l, h = np.array(a["witness_dist_pm"]) * 1.0e-9
    assert d["rect"][220] <= h + 1.0e-8 and d["bay11"].min() >= 90
    rows = [
        dict(
            fraction=f,
            seconds=time[i],
            x=x,
            y=y0,
            yaw=h0,
            rect=d["rect"][i],
            bay11=d["bay11"][i],
        )
        for i, (f, (x, y0, h0)) in enumerate(zip(y, p))
    ]
    write(OUT / "figures" / (LABEL + ".csv"), rows)
    return time, d


def draw(g, c, t, a):
    from draw11 import (
        plt,
        Rectangle,
        Polygon,
        RUST,
        SEA,
        GOLD,
        FOG,
        MUTED,
        INK,
        title,
        finish,
    )

    time, d = traces(g, c, t, a)
    fig = plt.figure(figsize=(11, 5.2))
    title(
        fig,
        "MF11    /    geometry    17",
        "Filling a recess changes the verdict on the same motion",
        "Room 32–32–4   ·   even-4, task 0   ·   identical quintic coefficients and heading   ·   the marked corner belongs to a closed square",
    )
    grid = fig.add_gridspec(
        1,
        3,
        left=0.056,
        right=0.963,
        bottom=0.22,
        top=0.67,
        width_ratios=[1, 1, 1.31],
        wspace=0.29,
    )
    x, y, h = a["pose"]
    M = np.array([[math.cos(h), -math.sin(h)], [math.sin(h), math.cos(h)]])
    for j, (name, label, col) in enumerate(
        [("bay11", "A   Recess", SEA), ("rect", "B   Convex hull", RUST)]
    ):
        ax = fig.add_subplot(grid[j])
        pts = 1000 * (partition(name)[0] @ M.T + np.array([x, y]) - ORIGIN)
        body = sh.Polygon(pts)
        obs = sh.box(0, -1000, 1000, 0)
        gap = np.asarray(sh.shortest_line(body, obs).coords)
        assert abs(np.linalg.norm(gap[0] - gap[1]) - d[name][220]) < 1.0e-8
        ax.add_patch(Polygon(pts, closed=True, color=col, alpha=0.18, lw=0))
        ax.plot(*np.vstack([pts, pts[0]]).T, color=col, lw=1.9)
        ax.add_patch(Rectangle((0, -1000), 1000, 1000, color=INK, alpha=0.77))
        buf = obs.buffer(90, quad_segs=64)
        ax.plot(*buf.exterior.xy, "--", c=MUTED, lw=1.1)
        ax.plot(*gap.T, c=col, lw=2.2, marker="o", markersize=4.5)
        ax.scatter([0], [0], s=16, color=INK, zorder=4)
        ax.set_xlim(-340, 120)
        ax.set_ylim(-211, 249)
        ax.set_aspect("equal")
        ax.set_xticks([-300, -200, -100, 0, 100])
        ax.set_yticks([-200, -100, 0, 100, 200])
        ax.set_title(label + f"   ·   {d[name][220]:.2f} mm", color=col, loc="left")
        ax.set_xlabel("Offset from corner (mm)")
        ax.grid(color=FOG, lw=0.6)
    ax = fig.add_subplot(grid[2])
    ax.axhspan(78, 90, color=RUST, alpha=0.07, lw=0.0)
    ax.axhline(90, color=MUTED, linestyle="--")
    ax.text(20.386, 90.7, "90 mm", color=MUTED, fontsize=8)
    ax.axvline(time[220], color=INK, lw=1, linestyle=":")
    for key, color, label in [("bay11", SEA, "Recess"), ("rect", RUST, "Hull")]:
        ax.plot(time, d[key], lw=1.9, c=color, label=label)
        ax.scatter(time[220], d[key][220], color=color, s=21, zorder=4)
    ax.grid(color=FOG, lw=0.6)
    ax.set_title("C   Clearance near the corner", loc="left")
    ax.set_xlabel("Time from start of window (s)")
    ax.set_ylabel("Clearance (mm)")
    ax.set_xlim(20.38, time.max())
    ax.set_ylim(80, 124)
    ax.legend(loc="upper center", ncol=2, frameon=False)
    fig.text(
        0.056,
        0.07,
        "A–B   The dashed contour lies 90 mm from the occupied square.     C   Markers show the same pose at 20.7664 s.",
        color=MUTED,
    )
    fig.text(
        0.056,
        0.025,
        "The curves are illustrative. An interval cover verifies the recess trajectory. The hull violation follows from a single rational time evaluation.",
        color=MUTED,
        fontsize=8,
    )
    finish(fig, LABEL)


if __name__ == "__main__":
    draw(*extract())
