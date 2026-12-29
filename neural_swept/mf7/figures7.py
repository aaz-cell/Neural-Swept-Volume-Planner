from online7 import *
from stats7 import col, group
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
from io import BytesIO

folder = OUT / "figures"
folder.mkdir(exist_ok=True)
blue = "#234D75"
green = "#008476"
orange = "#D74F2D"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.16,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)


def page(title):
    f, ax = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")
    f.suptitle(title, color=blue, fontweight="bold", fontsize=14)
    return ax


def savefig(name):
    f = plt.gcf()
    pdf.savefig(f)
    for ext in ["svg", "png"]:
        f.savefig(folder / (name + "." + ext), dpi=180)
    plt.close(f)


def path(c, t):
    return (basis(t[:, None] * np.linspace(0, 1, 41)) @ c).reshape(-1, 3)


def overlay(ax, sc, c, start, color, center):
    n, q, t, o = sc
    p = path(c, t)
    base = path(start, t)
    poly = partition(n)[0]
    ax.plot(*base[:, :2].T, "--", color="0.55", lw=1)
    for pos in p[::12]:
        ax.fill(*(poly @ rot(-pos[2]) + pos[:2]).T, color=color, alpha=0.065)
    ax.plot(*p[:, :2].T, color=color)
    ax.scatter(*o.T, marker="x", c=orange, zorder=20)
    ax.set(
        xlim=center[0] + np.array([-2.4, 2.4]),
        ylim=center[1] + np.array([-1.55, 1.55]),
        aspect="equal",
        xlabel="x (m)",
        ylabel="y (m)",
    )


def cases():
    setup7([701])
    meta = []
    configs = [
        ("hard", 0, "Simple contact", "M1", "F1"),
        ("hard", 16, "Rotation priority", "M1", "F3"),
        ("ID", 273, "New collision on the second obstacle", "M1", "M10"),
        ("hard", 28, "Early and late yaw", "F6", "F7"),
        ("hard", 103, "Second choice recovers", "M10", "M12"),
        ("hard", 43, "All first actions fail", "M1", "Top3"),
    ]
    for letter, (sp, i, title, left, right) in zip("ABCDEF", configs):
        sc, m, _ = scene7(sp, i)
        n, q, t, o = sc
        st = begin(sc, Counter())
        center = st.a[st.a[:, 8].argmin(), 9:11]
        results = []
        for key in [left, right]:
            tr = []
            r, c = run(sc, key, trace=tr)
            audit(sc, r, c)
            seq = [st] + [nxt for old, k, nxt in tr]
            clearance = [evaluate5(sc, v.c, Counter())["clearance"] for v in seq]
            results.append((key, seq, clearance, r))
            for j, v in enumerate(seq):
                meta.append(
                    dict(
                        case=letter,
                        split=sp,
                        id=i,
                        method=key,
                        step=j,
                        action=tr[j - 1][1] if j else -2,
                        clearance=clearance[j],
                        final=r["reason"],
                        tries=r["tries"],
                    )
                )
        frames = []
        count = max(len(x[1]) for x in results)
        for j in range(count):
            axes = page(f"{letter}   /   {title}    ·    {sp} {i}    ·    trial {j}")
            for ax, color, (key, seq, d, r) in zip(axes, [blue, green], results):
                z = min(j, len(seq) - 1)
                overlay(ax, sc, seq[z].c, st.c, color, center)
                ax.set_title(
                    f"{key}    {d[z]*1000:.1f} mm    "
                    + (r["reason"] if z == len(seq) - 1 else "in progress")
                )
            stream = BytesIO()
            plt.savefig(stream, format="png", dpi=105)
            frames.append(Image.open(stream).convert("RGB"))
            if j == count - 1 or letter == "C" and j == 1:
                savefig(letter + str(j))
            else:
                plt.close()
        frames[0].save(
            folder / (letter + ".gif"),
            save_all=True,
            append_images=frames[1:],
            duration=1100,
            loop=0,
        )
    save("cases", meta)


def proof():
    sc, m, _ = scene7("hard", 82)
    n, q, t, o = sc
    st = begin(sc, Counter())
    d, _ = st.move(8, Counter())
    a, b = page("Geometry   /   interval subdivision and proof transfer")
    e = st.a[st.a[:, 8].argmin()]
    j = int(e[22])
    ob = o[int(e[0])]

    def curve(l, h, k):
        mid = (l + h) * 0.5
        dist = native.witness6(world(n), d[j], t[j], mid, ob)
        dc = d[j, 1:] * np.arange(1, 6)[:, None]
        controls = np.array(
            [
                [comb(i, r) / comb(4, r) if r <= i else 0 for r in range(5)]
                for i in range(5)
            ]
        ) @ (dc * t[j] ** np.arange(5)[:, None])
        speed = (
            np.linalg.norm(controls[:, :2], axis=1).max()
            + st.R * abs(controls[:, 2]).max()
        )
        safe = dist - speed * (h - l) * 0.5 - 1e-8 >= 0.09
        a.plot([l, h], [k, k], color=green if safe else orange, lw=4)
        a.scatter(mid, k, color=blue, s=12, zorder=10)
        if not safe and k < 6 and dist >= 0.09:
            curve(l, mid, k + 1)
            curve(mid, h, k + 1)

    # Replay G3 on a point near a verified trajectory.
    d = scene7("hard", 82)[2]
    curve(0, t[j], 0)
    a.invert_yaxis()
    a.set(
        xlabel="local time (s)",
        ylabel="depth",
        title="G3 replay   /   green = certified",
    )
    cache = Cache(sc, st.c, Counter(), "inc")
    z = cache.old[:, 0] - motion(d - st.c, t, st.R) - 1e-9
    b.bar(range(len(t)), z, color=np.where(z >= 0.09, green, orange))
    b.axhline(0.09, color=blue, ls="--")
    b.set(
        xlabel="segment", ylabel="lower bound (m)", title="Transfer to safe reference"
    )
    savefig("bounds")


def figures():
    a, b = page("MF7    /    action selection and continuous geometry")
    a.axis("off")
    for j, text in enumerate(
        [
            "Current MINCO + whole-body contacts",
            "Encode once and rank 12 actions",
            "Branch, then refine with shared solver",
            "Witness rejection or interval proof",
            "Complete replay for evaluation",
        ]
    ):
        a.text(
            0.5,
            0.88 - 0.19 * j,
            text,
            ha="center",
            va="center",
            color="white",
            bbox=dict(fc=green if j % 2 else blue, ec="none", boxstyle="round,pad=.6"),
        )
    sc, _, _ = scene7("hard", 16)
    st = begin(sc, Counter())
    t = sc[2]
    center = sc[3][0]
    for k in [0, 3, 4, 5, 6, 8]:
        z = path(st.move(k, Counter())[0], t)
        b.plot(*z[:, :2].T, label="A" + str(k))
    b.scatter(*sc[3].T, c=orange, marker="x")
    b.set(
        xlim=center[0] + np.array([-1, 1]),
        ylim=center[1] + np.array([-0.65, 0.65]),
        xlabel="x (m)",
        ylabel="y (m)",
        title="First steps from one state",
    )
    b.legend(ncol=3)
    savefig("flow")
    a, b = page("Counterfactuals    /    verified coverage and overlap")
    for i, sp in enumerate(["ID", "hard"]):
        arr = [r for r in read("actions") if r["split"] == sp]
        a.bar(
            np.arange(A) + 0.36 * i,
            col(arr, "ok") / (5 if i == 0 else 3),
            0.35,
            label=sp,
        )
    a.set(xticks=range(A), xlabel="action", ylabel="success (%)")
    a.legend()
    v = col([r for r in read("overlap") if r["split"] == "hard"], "both").reshape(A, A)
    b.grid(False)
    plt.colorbar(b.imshow(v, cmap="Blues"), ax=b)
    b.set_title("Hard   /   shared successes")
    savefig("overlap")
    a, b = page("Unique successes and learned preference")
    for i, sp in enumerate(["ID", "hard"]):
        arr = [r for r in read("actions") if r["split"] == sp]
        a.bar(np.arange(A) + 0.36 * i, col(arr, "unique"), 0.35, label=sp)
    a.set(xticks=range(A), xlabel="action", ylabel="exclusive wins")
    a.legend()
    arr = [x for x in read("scores") if x["key"] == "N4" and x["split"] == "hard"]
    for rank in range(A):
        u = [r for r in arr if int(r["rank"]) == rank]
        if u:
            b.scatter(rank, 100 * col(u, "ok").mean(), s=10 + len(u) * 0.2, c=green)
    b.set(
        xlabel="N4 rank (zero = best)",
        ylabel="success (%)",
        title="All hard states, including tied actions",
    )
    savefig("ranking")
    a, b = page("Local model error    /    old interval, new critical time")
    rows = read("contact")
    x = col(rows, "lin")
    y = col(rows, "interval")
    a.scatter(x, y, s=4, alpha=0.25, rasterized=True)
    a.plot([-0.5, 0.5], [-0.5, 0.5], color=orange)
    a.set(xlabel="linear (m)", ylabel="searched (m)")
    b.scatter(
        abs(col(rows, "yaw")),
        abs(x - y),
        c=col(rows, "changed"),
        s=4,
        alpha=0.3,
        cmap="coolwarm",
        rasterized=True,
    )
    b.set(xlabel="absolute yaw change (rad)", ylabel="absolute error (m)")
    savefig("nonlinear")
    rows = read("summary")
    d = {
        (x["tag"], x["split"], x["key"]): x
        for x in rows
        if x["tag"] in ["main", "fast", "ood"]
    }
    keys = ["M0", "M1", "M3", "M10", "M12", "Rule2", "Top3"]

    def val(k, f, sp="hard", tag="main"):
        return float(d[tag, sp, k][f])

    a, b = page("Hard    /    wall time, including failed attempts")
    base = np.zeros(len(keys))
    for f in ["events", "generate", "features", "inference", "verify", "other"]:
        v = np.array([val(k, f if f != "other" else "ms") for k in keys])
        if f == "other":
            v -= base
        a.barh(keys, v, left=base, label=f)
        base += v
    a.set_xlabel("time (ms)")
    a.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    for k in keys:
        x, y = val(k, "ms"), val(k, "success") * 100
        b.scatter(x, y)
        b.annotate(k, (x, y), xytext=(2, 3), textcoords="offset points")
    b.axhline(100 * 296 / 300, color=orange, ls="--", label="Oracle coverage")
    b.set(xlabel="time (ms)", ylabel="success (%)")
    b.legend(loc="lower right")
    savefig("pareto")
    a, b = page("Budget and distribution shifts")
    for k in ["M0", "M3", "M10", "M12", "Rule2"]:
        u = sorted(
            [r for r in rows if r["tag"] == "budgets" and r["key"] == k],
            key=lambda r: float(r["limit"]),
        )
        if u:
            a.plot(col(u, "limit"), 100 * col(u, "success"), "o-", label=k)
        shifts = ["Shape", "Length", "Density", "Topology", "Conflict", "Combined"]
        b.plot(
            shifts, [val(k, "success", sp, "ood") * 100 for sp in shifts], "o-", label=k
        )
    a.set(xlabel="cooperative deadline (ms)", ylabel="success (%)")
    a.legend()
    b.tick_params(axis="x", rotation=25)
    b.set_ylabel("success (%)")
    b.legend(ncol=2, fontsize=7)
    savefig("generalization")
    a, b = page("Hard    /    potential and recovered failures")
    for ax, sp in zip((a, b), ["ID", "hard"]):
        u = [x for x in read("main") if x["split"] == sp]
        wins = {
            k: {x["id"] for x in u if x["method"] == k and x["success"] == "1"}
            for k in keys
        }
        ax.barh(
            keys,
            [len(wins[k] - wins["M0"]) for k in keys],
            color=green,
            label="rescued",
        )
        ax.barh(
            keys, [-len(wins["M0"] - wins[k]) for k in keys], color=orange, label="lost"
        )
        ax.set(title=sp, xlabel="paired cases vs Greedy")
        ax.legend()
    savefig("rescues")
    proof()
    cases()


if __name__ == "__main__":
    with PdfPages(folder / "mf7.pdf") as pdf:
        figures()
