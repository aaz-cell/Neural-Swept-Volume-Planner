from net10 import *
from stats10 import col, groups
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.figsize": (6.8, 3.6),
        "axes.prop_cycle": matplotlib.cycler(
            color=["#126b80", "#de7937", "#6353ab", "#389561", "#873950", "#747a88"]
        ),
    }
)
fig = O / "figures"
fig.mkdir(exist_ok=True)


def save(n, title):
    plt.title(title, loc="left", weight="bold")
    plt.tight_layout()
    for ext in ("svg", "png", "pdf"):
        plt.savefig(fig / f"Fig{n:02}.{ext}", dpi=240, bbox_inches="tight")
    plt.close()


def panel(n, title, data, key, methods):
    labels = list(dict.fromkeys(r[key] for r in data))
    v = groups(data, key, "method")
    for j, m in enumerate(methods):
        y = [
            100 * col(v[x, m], "success").mean() if v[x, m] else np.nan for x in labels
        ]
        plt.bar(np.arange(len(labels)) + 0.16 * (j - 2), y, 0.15, label=m)
    plt.xticks(range(len(labels)), labels, rotation=25)
    plt.ylabel("Verified success (%)")
    plt.legend(ncol=5, fontsize=8)
    plt.ylim(0, 120)
    save(n, title)


def show(st, c, colr):
    p = (basis(st.sc[2][:, None] * np.linspace(0, 1, 41)) @ c).reshape(-1, 3)
    plt.plot(*p[:, :2].T, color=colr)
    poly = partition(st.sc[0])[0]
    for s in p[:: max(1, len(p) // 13)]:
        plt.fill(*(poly @ rot(s[2]).T + s[:2]).T, color=colr, alpha=0.085)
    plt.scatter(*st.sc[3].T, s=9, color="k")
    plt.axis("equal")


def diagnostic():
    out = []
    cases = {}
    meta = {r["idx"]: r for r in table("test_coverage")}
    for (i,), g in groups(table("paired"), "idx").items():
        r = {x["method"]: x for x in g}
        ok = lambda m: int(r[m]["success"])
        flags = dict(
            rescue=ok("C5") and not ok("B5"),
            loss=ok("B5") and not ok("C5"),
            A3=ok("B3")
            and not any(ok(k) for k in ["B4", "B5", "B6", "C3", "C4", "C5", "C6"]),
            conflict=ok("C5") and not ok("C4"),
            continuous=not int(meta[i]["A"]) and int(meta[i]["P"]),
            timeout=r["C5"]["reason"] == "timeout",
            adverse=float(r["C5"]["gain"]) < 0,
            nearzero=0 < float(r["C5"]["prior_norm"]) < 0.02,
            nonconvex=r["C5"]["name"] in ["T", "U", "L"] and not ok("C5"),
        )
        for key, v in flags.items():
            if v:
                cases.setdefault(key, []).append(int(i))
    for key, ids in cases.items():
        for i in ids[:3]:
            sc, _ = sample("test", i)
            tr = []
            r, _ = repair(sc, "C5", np.inf, trace=tr)
            if not tr:
                continue
            a = tr[0][0]
            g = a.lin[0]
            unit = g / np.maximum(1e-9, np.linalg.norm(g, axis=1, keepdims=True))
            k = (-unit @ unit.T).clip(0, 1)
            np.savez_compressed(
                fig / f"{key}-{i}.npz",
                name=sc[0],
                q=sc[1],
                times=sc[2],
                obstacles=sc[3],
                C=np.stack([a.c] + [b.c for x, b, *_ in tr]),
                events=a.a,
                K=k,
                ids=a.l.ids,
                prior=tr[0][2],
                actual=(tr[0][1].c - a.c)[a.l.ids, 0],
            )
            for j, (x, b, u, v, w, pred) in enumerate(tr):
                out.append(
                    dict(
                        case=key,
                        idx=i,
                        iteration=j + 1,
                        old=v,
                        new=w,
                        linear=pred,
                        nearest=b.a[:, 8].min(initial=np.inf),
                        reason=r["reason"],
                    )
                )
            if i == ids[0] and key in ["rescue", "loss", "continuous"]:
                if key == "continuous":
                    plt.imshow(k, cmap="inferno", vmin=0, vmax=1)
                    plt.colorbar(label="Negative cosine")
                    save(3, f"Active row conflict | test {i}")
                if key == "rescue":
                    show(a, a.c, "#126b80")
                    plt.quiver(*a.a[:, 9:11].T, *a.a[:, 11:13].T, color="#de7937")
                    save(2, f"Initial contacts and normals | test {i}")
                else:
                    if key == "loss":
                        show(a, a.c, "#126b80")
                        show(a, tr[-1][1].c, "#de7937")
                        save(
                            12,
                            f"Long passed, C5 failed at 35 ms | test {i} | uncapped replay",
                        )
    write("cases", out)
    (fig / "case_ids.json").write_text(json.dumps(cases, indent=2))
    for (k, i), g in groups(out, "case", "idx").items():
        if i == cases[k][0] and k in ["rescue", "loss", "conflict", "continuous"]:
            plt.plot(
                range(len(g) + 1),
                [g[0]["old"]] + [v["new"] for v in g],
                ".-",
                label=f"{k} {i}",
            )
    plt.legend()
    plt.xlabel("Correction")
    plt.ylabel("Event violation norm (m)")
    save(8, "C5 trajectories | uncapped replays")


if __name__ == "__main__":
    diagnostic()
    plt.axis("off")
    for j, label in enumerate(
        [
            "MINCO + footprint",
            "True events",
            "Scaled Jacobian",
            "Conflict pooling",
            "Bounded prior",
            "Joint repair",
            "G5 + area gate",
            "Independent audit",
        ]
    ):
        x, y = 0.18 + 0.22 * (j % 4 if j < 4 else 3 - j % 4), 0.73 - 0.43 * (j // 4)
        plt.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=9,
            bbox=dict(
                boxstyle="round,pad=.45",
                fc="#deedf0" if j < 6 else "#e7edd9",
                ec="#126b80",
            ),
        )
        if j:
            plt.annotate(
                "",
                (x, y),
                xytext=last,
                arrowprops=dict(arrowstyle="->", shrinkA=39, shrinkB=39),
            )
        last = x, y
    save(1, "MF10 | first proposal, repeated geometric correction")
    g = table("test_coverage")
    for k, label in zip(
        "APZ", ["Discrete", "Continuous parameters", "Continuous increments"]
    ):
        xs = [1, 2, 4, 8, 12]
        plt.plot(xs, [100 * col(g, k + str(i)).mean() for i in xs], ".-", label=label)
    plt.xlabel("Maximum candidates")
    plt.ylabel("Coverage (%)")
    plt.legend()
    save(4, "Offline coverage | 500 scenes, 8 steps")
    for (m,), rows in groups(table("ablations"), "method").items():
        d = sorted(
            (float(r["budget"]), int(r["ok"]) / int(r["n"]))
            for r in rows
            if r["network"] == "1001" and r["budget"] != "inf"
        )
        if len(d) > 1:
            plt.plot(*zip(*d), ".-", label=m)
    plt.legend()
    plt.xlabel("Budget (ms)")
    plt.ylabel("Success fraction")
    save(5, "Cooperative deadlines | 56 scenes")
    methods = ["B2", "B3", "B5", "C5", "C6"]
    rows = table("paired")
    conf = {r["idx"]: r["conflict"] for r in g}
    for r in rows:
        r["conflict"] = conf[r["idx"]]
    panel(6, "Conflict by maximum negative cosine", rows, "conflict", methods)
    for r in table("by_method"):
        plt.scatter(float(r["queries"]), int(r["ok"]))
        plt.annotate(r["method"], (float(r["queries"]), int(r["ok"])), fontsize=8)
    plt.xlabel("Mean geometric calls")
    plt.ylabel("Successes / 500")
    save(7, "Synthetic | 35 ms")
    rows = [r for r in table("public") if r["front"] == "repair"]
    panel(9, "Public local repair | parallel coverage", rows, "dataset", methods)
    panel(10, "Footprint transfer | map mix differs by shape", rows, "name", methods)
    d = table("by_method")
    bottom = 0
    for k in [
        "events",
        "verify",
        "features",
        "conflict_ms",
        "inference",
        "qp_ms",
        "other",
    ]:
        v = col(d, k) if k != "other" else col(d, "ms") - bottom
        plt.bar([r["method"] for r in d], v, bottom=bottom, label=k)
        bottom = bottom + v
    plt.ylabel("Mean time (ms)")
    plt.ylim(0, 17)
    plt.legend(ncol=4, fontsize=8)
    save(11, "Online cost | independent audit excluded")
    for r in table("public_tier"):
        if r["method"] in methods:
            plt.bar(
                int(r["tier"]) + 0.16 * methods.index(r["method"]),
                100 * int(r["ok"]) / int(r["n"]),
                0.15,
                label=r["method"] if r["tier"] == "0" else None,
                color=["#126b80", "#de7937", "#6353ab", "#389561", "#873950"][
                    methods.index(r["method"])
                ],
            )
    plt.xticks([0.32, 1.32, 2.32], ["Low", "Mid", "High"])
    plt.ylabel("Success (%)")
    plt.legend(ncol=5, fontsize=8)
    plt.ylim(0, 110)
    save(13, "BARN | clearance metric tertiles")
    panel(
        14,
        "MovingAI | original scenario pairs",
        [r for r in rows if r["dataset"] not in ("nav", "barn")],
        "dataset",
        methods,
    )
    for (m,), v in groups(table("drive"), "method").items():
        z = [r for r in v if r["status"]]
        plt.scatter(
            col(z, "executed_lower"), 1000 * col(z, "endpoint"), label=m, alpha=0.6
        )
    plt.axvline(0.09, ls="--", color="k")
    plt.xlabel("Execution lower bound (m)")
    plt.ylabel("Terminal error (mm)")
    plt.legend()
    save(15, "Differential drive | 48 paired trials")
