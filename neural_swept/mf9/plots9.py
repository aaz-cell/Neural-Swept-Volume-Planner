from online9 import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

P = O / "figures"
P.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "axes.prop_cycle": plt.cycler(
            color=["#005a87", "#d77335", "#1a9378", "#ab386c", "#806dac"]
        ),
    }
)


def save(f, name):
    f.tight_layout()
    for fmt in ["svg", "pdf", "png"]:
        f.savefig(P / (name + "." + fmt), dpi=190)
    plt.close(f)


def col(d, k):
    return np.array([float(x[k]) for x in d])


def charts():
    s = table("summary")

    def group(tag, sp="ALL"):
        return [x for x in s if x["tag"] == tag and x["split"] == sp]

    m = ["0_Long", "1_Long", "2_Long", "7_Long", "7_Value"]
    labels = ["Greedy", "Row", "A8", "Long", "Value"]
    f, axs = plt.subplots(2, 3, figsize=(13, 7))
    a, b, c, d, e, g = axs.flat
    curves = table("success_iteration_curve")
    mat = np.array(
        [
            col(
                [x for x in curves if x["split"] == "ALL" and int(x["selector"]) == i],
                "hits",
            )
            / 8
            for i in range(10)
        ]
    )
    f.colorbar(a.imshow(mat, aspect="auto", cmap="viridis"), ax=a)
    a.set(
        xticks=range(10),
        xticklabels=K,
        yticks=range(10),
        xlabel="Step cap",
        ylabel="Selector ID",
        title="Prefix success (%)",
    )
    main = table("main")
    left = np.zeros(len(m))
    z = [next(x for x in group("main") if x["method"] == name) for name in m]
    for k in ["events", "generate", "verify", "decision"]:
        t = col(z, k)
        g.barh(labels, t, left=left, label=k)
        left += t
    g.barh(labels, col(z, "ms") - left, left=left, label="other")
    g.legend(ncol=3, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1))
    g.set(xlabel="Mean wall time (ms)")
    for name, label in zip(m, labels):
        b.plot(K, mat[int(name[0])], "o-", ms=3, label=label) if name != m[-1] else None
        r = sorted(
            [x for x in group("budget") if x["method"] == name],
            key=lambda x: int(x["cap"]),
        )
        c.plot(col(r, "cap"), 100 * col(r, "rate"), "o-", ms=3, label=label)
        y = [
            int(x["steps"])
            for x in main
            if x["sel"] + "_" + x["key"] == name
            and x["total"] == "8"
            and int(x["success"])
        ]
        d.plot(range(9), np.bincount(y, minlength=9), label=label)
    b.legend()
    b.set(xlabel="Step cap", ylabel="Success (%)", title="800 paired scenes")
    c.set(xlabel="Cooperative cap (ms)", ylabel="Success (%)", title="250 scenes")
    c.legend()
    d.set(xlabel="First verified step", ylabel="Tasks", title="35 ms, 6100 scenes")
    d.legend()
    for x in group("main"):
        e.scatter(float(x["ms"]), 100 * float(x["rate"]))
        e.annotate(
            x["method"],
            (float(x["ms"]), 100 * float(x["rate"])),
            fontsize=6,
            rotation=20,
        )
    e.set(
        xlim=(8.8, 15.5),
        xlabel="Mean time (ms)",
        ylabel="Success (%)",
        title="All attempts",
    )
    save(f, "performance")
    f, axs = plt.subplots(2, 3, figsize=(13, 7))
    a, b, c, d, e, g = axs.flat
    X, Y = data("hold9")
    v = np.stack([predict(x, 801) for x in X])
    y = targets(Y)[:, :, 2]
    rows = table("hold9")[::6]
    rel = col(rows, "rel")
    bins = np.arange(-0.4, 1.11, 0.1)
    for j, label in [(0, "Continue"), (2, "Expand"), (3, "Restart")]:
        a.plot(
            bins[:-1],
            [
                (
                    np.mean(y[(rel >= lo) & (rel < lo + 0.1), j])
                    if np.any((rel >= lo) & (rel < lo + 0.1))
                    else np.nan
                )
                for lo in bins[:-1]
            ],
            label=label,
        )
    a.legend()
    a.set(xlabel="Relative norm reduction", ylabel="P(success in 4 steps)")
    q = table("capacity")
    for key in ["fixed_drop", "union_drop", "actual"]:
        b.scatter(col(q, "pred"), col(q, key), s=5, alpha=0.5, label=key)
    b.legend()
    b.set(xlabel="Predicted drop", ylabel="Measured drop (m²)")
    q = [x for x in q if x["lp"]]
    c.scatter(col(q, "lp"), col(q, "wide_lp"), s=9)
    c.set(xlabel="Local LP (m)", ylabel="Expanded LP (m)")
    for k in [1, 2, 4, 8]:
        p = [
            x
            for x in table("calibration")
            if int(x["seed"]) == 801 and int(x["k"]) == k
        ]
        d.plot(col(p, "prob"), col(p, "obs"), ".-", label=str(k))
    d.plot([0, 1], [0, 1], "k--")
    d.legend()
    d.set(xlabel="Forecast", ylabel="Observed", title="Reliability by horizon")
    e.hist((np.expm1(v[:, :, 4]) - Y[:, :, 2]).ravel(), bins=50, range=(-35, 35))
    e.set(xlabel="Time error (ms, central range)", ylabel="Branches")
    actions = v[:, :, 2].argmax(1)
    for j, l in enumerate(["Continue", "Reopen", "Expand", "Retry", "Best", "Trust"]):
        ix = actions == j
        g.scatter(rel[ix], col(rows, "ratio")[ix], s=7, label=l)
    g.set(
        xlim=(-1, 1),
        ylim=(0, 2),
        xlabel="Relative reduction",
        ylabel="Current / initial norm",
        title="Maximum forecast by state",
    )
    g.legend(fontsize=7)
    save(f, "progress")
    f, axs = plt.subplots(2, 3, figsize=(14, 7))
    a, b, c, d, e, g = axs.flat
    for ax, tag in [(a, "main"), (b, "factors")]:
        sp = sorted({r["split"] for r in s if r["tag"] == tag} - {"ALL"})
        for name, label in zip(m, labels):
            ax.plot(
                sp,
                [
                    100
                    * float(
                        next(r for r in group(tag, k) if r["method"] == name)["rate"]
                    )
                    for k in sp
                ],
                "o-",
                ms=3,
                label=label,
            )
        ax.tick_params(axis="x", rotation=65)
        ax.set_ylabel("Success (%)")
        ax.legend(fontsize=6, ncol=3)
    a.set_title("Generalization")
    b.set_title("Paired generator factors")
    for mode in ["raw", "translation", "canonical", "reverse"]:
        r = [x for x in table("equivariance") if x["mode"] == mode]
        c.semilogy(col(r, "local") + 1e-16, ".-", label=mode)
    c.legend()
    c.set(xlabel="Case", ylabel="Coefficient error + 1e−16")
    t = [x for x in table("tracking") if x["id"] == "0"]
    d.plot(col(t, "rx"), col(t, "ry"), label="Reference")
    d.plot(col(t, "x"), col(t, "y"), "--", label="Tracked")
    d.legend()
    d.set(xlabel="x (m)", ylabel="y (m)")
    e.plot(col(t, "t"), col(t, "error") * 1000, label="mm")
    e.plot(col(t, "t"), col(t, "heading") * 1000, label="mrad")
    e.legend()
    e.set(xlabel="Time (s)", ylabel="Tracking error")
    for name, label in zip(m, labels):
        q = [x for x in main if x["sel"] + "_" + x["key"] == name and x["total"] == "8"]
        ns = sorted(set(col(q, "n")))
        g.plot(
            ns,
            [col([r for r in q if float(r["n"]) == n], "ms").mean() for n in ns],
            ".-",
            label=label,
        )
    g.legend()
    g.set(xlabel="Segment count", ylabel="Mean time (ms)")
    save(f, "transfer")
    f, ax = plt.subplots(figsize=(11, 2.6))
    ax.axis("off")
    for x, y, l in [
        (0.1, 0.7, "MINCO + map"),
        (0.35, 0.7, "Real contact events"),
        (0.62, 0.7, "First action / correct"),
        (0.88, 0.7, "G5 + dynamics"),
        (0.88, 0.2, "Accept or reject"),
        (0.62, 0.2, "Continue / change block"),
        (0.35, 0.2, "Progress + budget"),
    ]:
        ax.text(
            x,
            y,
            l,
            ha="center",
            va="center",
            bbox=dict(fc="#e8f5fa", ec="#005a87", boxstyle="round,pad=.7"),
        )
    for p, q in [
        ((0.18, 0.7), (0.25, 0.7)),
        ((0.45, 0.7), (0.51, 0.7)),
        ((0.73, 0.7), (0.8, 0.7)),
        ((0.88, 0.57), (0.88, 0.33)),
        ((0.35, 0.57), (0.35, 0.33)),
        ((0.45, 0.2), (0.5, 0.2)),
        ((0.62, 0.33), (0.62, 0.57)),
        ((0.54, 0.84), (0.42, 0.84)),
    ]:
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="->"))
    save(f, "flow")


if __name__ == "__main__":
    charts()
