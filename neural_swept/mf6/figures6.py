"""Regenerate the figures from measured data and deterministic trace replays."""

from solve6 import *
from train6 import loadall
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
from io import BytesIO

folder = out / "figures"
folder.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.16,
        "axes.titleweight": "bold",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)
blue = "#225588"
red = "#ce492e"
green = "#008574"


def page(title, cols=2):
    f, ax = plt.subplots(
        1, cols, figsize=(10, 3.85), layout="constrained", squeeze=False
    )
    f.suptitle(title, color=blue, fontsize=14, fontweight="bold")
    return ax[0]


def save(key):
    fig = plt.gcf()
    pdf.savefig(fig)
    for ext in ["svg", "png"]:
        fig.savefig(folder / (key + "." + ext), dpi=200)
    plt.close(fig)


def path(c, t):
    return (basis(t[:, None] * np.linspace(0, 1, 31)) @ c).reshape(-1, 3)


def draw(ax, sc, x):
    n, q, t, o = sc
    poly = partition(n)[0]
    e = x["e"]
    old = path(x["c"], t)
    new = path(x["trial"], t)
    ax.plot(*old[:, :2].T, "--", color=blue, label="current")
    ax.plot(*new[:, :2].T, color=green, label="trial")
    for p in old[::5]:
        points = poly @ rot(-p[2]) + p[:2]
        ax.fill(*points.T, fc=blue, alpha=0.04)
    for row in e:
        p = basis(row[7]) @ x["c"][int(row[22])]
        ax.fill(
            *(poly @ rot(-p[2]) + p[:2]).T, facecolor="none", edgecolor=blue, lw=0.8
        )
    ax.scatter(*o.T, c=red, marker="x", zorder=10)
    ax.quiver(
        *e[:, 9:11].T, *e[:, 11:13].T, color=red, angles="xy", scale_units="xy", scale=4
    )
    mid = e[:, 9:11].mean(0)
    ax.set(
        xlim=mid[0] + np.array([-1.8, 1.8]),
        ylim=mid[1] + np.array([-1.25, 1.25]),
        aspect="equal",
        xlabel="world x (m)",
        ylabel="y (m)",
    )
    ax.legend(ncol=2, loc="upper right", fontsize=7)


def cases(fn):
    for i, title in enumerate(
        [
            "A    Single obstacle",
            "B    Opposing contacts",
            "C    Rotation and a new collision",
        ]
    ):
        sc, meta, _ = make6("case", i)
        r, c, tr = run6(sc, "M7", 5, 10, predict=fn, record=True, teach=True)
        stem = "case" + title[0]
        frames = []
        summary = []
        (folder / (stem + ".pkl")).write_bytes(pickle.dumps((sc, tr)))
        for j, x in enumerate(tr):
            a, b = page(f"{title}    /    {j+1} of {len(tr)}")
            draw(a, sc, x)
            a.set_title(
                "Trial min %.1f mm   ·   %s"
                % (
                    1000 * x["clearance"],
                    "accepted step" if x["accepted"] else "rejected step",
                )
            )
            p = np.arange(len(x["y"]))
            for h, (name, v) in enumerate(
                [
                    ("LCDE", x["pred"]),
                    ("selected + PG", x["y"]),
                    ("OSQP", x["teacher"]["ys"]),
                ]
            ):
                b.bar(
                    p + (h - 1) * 0.24,
                    v,
                    0.24,
                    label=name,
                    color=[blue, green, "#e2aa55"][h],
                )
            b.set(
                xticks=p,
                xticklabels=[
                    "%d / %.2f" % (int(u[0]), sc[2][: int(u[22])].sum() + u[7])
                    for u in x["e"]
                ],
                xlabel="obstacle / critical time (s)",
                ylabel="multiplier",
            )
            b.legend(fontsize=8)
            b.tick_params(axis="x", rotation=45)
            b.set_title(
                "%d active rows   ·   %d matched" % (len(p), sum(x["links"] >= 0))
            )
            for idx, row in enumerate(x["e"]):
                summary.append(
                    dict(
                        k=j,
                        obstacle=row[0],
                        segment=row[22],
                        local_t=row[7],
                        distance=row[8],
                        previous=x["links"][idx],
                        pred=x["pred"][idx],
                        corrected=x["y"][idx],
                        oracle=x["teacher"]["ys"][idx],
                        next_ids=str(sorted(set(map(int, x["new"][:, 0])))),
                        accepted=x["accepted"],
                        trial_min=x["clearance"],
                        lower=x["lower"],
                    )
                )
            stream = BytesIO()
            plt.savefig(stream, format="png", dpi=105)
            frames.append(Image.open(stream).convert("RGB"))
            save(stem + str(j))
        save6(stem, summary)
        frames[0].save(
            folder / (stem + ".gif"),
            save_all=True,
            append_images=frames[1:],
            duration=1400,
            loop=0,
        )
        if i == 1:
            a, b = page("Contact coupling and identity  /  case B")
            g = tr[0]["G"]
            g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
            a.grid(False)
            plt.colorbar(a.imshow(g @ g.T, cmap="RdBu", vmin=-1, vmax=1), ax=a)
            a.set_title("Jacobian cosine")
            for j, x in enumerate(tr):
                b.scatter(
                    [j] * len(x["links"]),
                    range(len(x["links"])),
                    c=x["e"][:, 0],
                    cmap="tab10",
                )
                for u, v in enumerate(x["links"]):
                    if v >= 0:
                        prev = max(k for k in range(j) if tr[k]["accepted"])
                        b.plot([prev, j], [v, u], color=blue, alpha=0.55)
            b.set(
                xlabel="outer iteration",
                ylabel="contact row",
                title="Matched to last accepted state",
            )
            save("links")
        if i == 2:
            a, b = page("Inner convergence and nonlinear response  /  case C")
            x = tr[0]
            G, d, r0 = x["G"], x["b"], x["r"]
            for label, y in [("LCDE", x["pred"]), ("analytic", analytic(G, d))]:
                v = [pg(G, d, r0, y, k)[0] for k in range(51)]
                a.semilogy(
                    [
                        max(1e-12, residual(G, d, r0, w, recover(G, w, r0))["kkt"])
                        for w in v
                    ],
                    label=label,
                )
            a.set(xlabel="inner steps", ylabel="KKT residual", title="Fixed first QP")
            a.legend()
            for oi, o in enumerate(sc[-1]):
                b.plot(
                    [
                        gate5(sc[0], c, sc[2], o[None])[:, 0].min() * 1000
                        for c in [x["c"]] + [u["trial"] for u in tr]
                    ],
                    "o-",
                    label=f"obstacle {oi}",
                )
            b.axhline(90, color=green, ls=":")
            b.axhline(0, color=red, ls=":")
            b.legend()
            b.set(
                xlabel="trial number",
                ylabel="min sample (mm)",
                title="Independent full replay",
            )
            save("convergence")
            a, b = page("Transfer of continuous lower bounds  /  case C")
            cache = Cache(sc, x["c"], Counter(), "inc")
            dec = motion(x["trial"] - x["c"], sc[2], cache.R)
            for ax, z, title in [
                (a, cache.old[:, 0], "Initial lower bound"),
                (b, cache.old[:, 0] - dec - 1e-9, "Transferred lower bound"),
            ]:
                ax.bar(range(len(z)), z, color=np.where(z >= 0.09, green, red))
                ax.axhline(0.09, color=blue, ls="--")
                ax.set(title=title, xlabel="segment", ylabel="bound (m)")
            save("proof")


def plots():
    fn = loadall()
    a, b = page("MF6    /    Continuous-time local repair")
    for ax, title, steps in [
        (
            a,
            "Trajectory loop",
            [
                "MINCO + static point map",
                "Bernstein screening and contact search",
                "Local zero-PVA update",
                "Independent 90 mm gate or failure",
            ],
        ),
        (
            b,
            "Alternation at current trajectory",
            [
                "Match accepted contacts",
                "LCDE or analytic multipliers",
                "Dual objective guard + projected ascent",
                "New events, reject or feed back",
            ],
        ),
    ]:
        ax.axis("off")
        ax.set_title(title)
        for j, label in enumerate(steps):
            ax.text(
                0.5,
                0.86 - 0.225 * j,
                label,
                ha="center",
                va="center",
                transform=ax.transAxes,
                color="white",
                bbox=dict(
                    boxstyle="round,pad=.65",
                    fc=blue if j % 2 == 0 else green,
                    ec="none",
                ),
            )
            if j:
                ax.annotate(
                    "",
                    (0.5, 0.92 - 0.225 * j),
                    (0.5, 1.02 - 0.225 * j),
                    xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="->"),
                )
    save("flow")
    cases(fn)
    a, b = page("Test set   /   multipliers before and after 10 steps")
    rows = rows6("scatter")
    for ax, k in [(a, "pred"), (b, "corrected")]:
        ax.scatter(
            [float(x["true"]) for x in rows],
            [float(x[k]) for x in rows],
            s=3,
            alpha=0.15,
            rasterized=True,
        )
        ax.plot([0, 75], [0, 75], color=red, lw=1)
        ax.set(xlabel="OSQP", ylabel=k)
    save("prediction")
    s = {(r["split"], r["key"]): r for r in rows6("summary") if r["tag"] == "main"}
    keys = ["M0", "M1", "M3", "M4", "M6", "M7", "M8", "Coarse"]
    values = lambda field: np.array([float(s["test", k][field]) for k in keys])
    a, b = page("ID   /   cost of learning and verification")
    left = np.zeros(len(keys))
    for field in [
        "events_ms",
        "verify_ms",
        "match_ms",
        "feature_ms",
        "net_ms",
        "dual_ms",
        "other",
    ]:
        v = values(field) if field != "other" else values("ms") - left
        a.barh(keys, v, left=left, label=field.split("_")[0])
        left += v
    a.legend(ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    a.set_xlabel("time (ms)")
    for k in keys + ["B1", "B2", "B3", "B4"]:
        row = s["test", k]
        p = float(row["ms"]), 100 * float(row["success"])
        b.scatter(*p)
        b.annotate(k, p, xytext=(2, 4), textcoords="offset points", fontsize=7)
    b.set(xlabel="time (ms)", ylabel="success (%)")
    save("cost")
    a, b = page("Post-hoc deadlines and generalization")
    for k in ["B2", "M0", "M4", "M6", "M8"]:
        limits = [20, 35, 50, 100]
        a.plot(
            limits,
            [float(s["test-Combined", k]["by" + str(x)]) * 100 for x in limits],
            "o-",
            label=k,
        )
        b.plot(
            ["ID", "Shape", "Length", "Density", "Topology", "Combined"],
            [
                100 * float(s[u, k]["success"])
                for u in [
                    "test",
                    "test-Shape",
                    "test-Length",
                    "test-Density",
                    "test-Topology",
                    "test-Combined",
                ]
            ],
            "o-",
            label=k,
        )
    a.set(xlabel="budget (ms), combined OOD", ylabel="success (%)")
    a.legend()
    b.tick_params(axis="x", rotation=25)
    b.set_ylabel("success (%)")
    save("ood")
    m = {
        (r["id"], r["key"]): int(r["success"])
        for r in rows6("main")
        if r["split"] == "test"
    }
    for win in (1, 0):
        i = next(
            i for i in range(500) if m[str(i), "M4"] == win and m[str(i), "M0"] != win
        )
        sc, _, _ = make6("test", i)
        axes = page(f"Contrasting outcomes    /    test {i}")
        for ax, k in zip(axes, ["M0", "M4"]):
            r, c, tr = run6(sc, k, predict=fn, record=True)
            draw(ax, sc, tr[-1])
            ax.set_title(k + "    /    " + r["reason"])
        save("win" + str(win))


if __name__ == "__main__":
    with PdfPages(folder / "mf6.pdf") as pdf:
        plots()
