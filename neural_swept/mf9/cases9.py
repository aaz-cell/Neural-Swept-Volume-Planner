from plots9 import *

log = []


def draw(name, sp, k, paths):
    frames = []
    n, q, t, o = paths[0][0][0].sc
    curves = [
        [(basis(t[:, None] * np.linspace(0, 1, 20)) @ st.c).reshape(-1, 3) for st in h]
        for h, _, _ in paths
    ]
    for j in range(max(map(len, curves))):
        f, axs = plt.subplots(
            len(paths), 1, figsize=(8, 2.55 * len(paths)), squeeze=False
        )
        for ax, (hist, label, why), arr in zip(axs.flat, paths, curves):
            i = min(j, len(hist) - 1)
            p = arr[i]
            st = hist[i]
            ax.scatter(*o.T, c="#273f54", s=10)
            ax.plot(*arr[0][:, :2].T, ls="--", color="gray")
            ax.plot(*p[:, :2].T, color="#008878", lw=2)
            if len(st.a):
                pt = st.a[st.a[:, 8].argmin()]
                ax.scatter(*pt[9:11], color="#df473c", marker="x")
            ax.axis("equal")
            ax.set_title(
                f"{name}   {sp} / {k}   •   {label}   •   step {i}   •   event norm {vio(st.a):.4f} m   "
                + (why if i == len(hist) - 1 else "")
            )
        f.tight_layout()
        f.canvas.draw()
        frames.append(
            Image.fromarray(np.asarray(f.canvas.buffer_rgba()).copy()).convert("RGB")
        )
        plt.close(f)
    frames[0].save(
        P / (name + ".gif"),
        save_all=True,
        append_images=frames[1:],
        duration=750,
        loop=0,
    )
    for h, label, why in paths:
        log.append(
            dict(
                case=name,
                split=sp,
                k=k,
                method=label,
                reason=why,
                steps=len(h) - 1,
                windows=str([st.l.ranges for st in h]),
                norm=str([float(vio(st.a)) for st in h]),
            )
        )


def cases():
    rows = table("hold9")
    for key, a, b in [("A", 0, 3), ("B", 1, 0), ("C", 2, 0), ("D", 3, 0)]:
        for pos, r in enumerate(rows[::6]):
            phase = 2 if key == "B" else 4
            y = [
                int(v["success"]) and int(v["steps"]) <= 4
                for v in rows[pos * 6 : pos * 6 + 6]
            ]
            if (
                not y[a]
                or y[b]
                or int(r["h"]) != phase
                or (key == "D" and float(r["rel"]) > 0.1)
            ):
                continue
            sp, k = r["split"], int(r["id"])
            sc = scene(sp, k, 4075000)[0]
            s = Counter()
            hist = [begin(sc, s)]
            i, j = pick(hist[0], 7, s, 801)
            follow(hist, -1, i, s, phase)
            pair = []
            for action in [a, b]:
                h = hist.copy()
                w = follow(h, action, j, Counter(), 4)
                if w == "ok":
                    replay(sc, h[-1])
                pair.append((h, ["Continue", "Reopen", "Expand", "Restart"][action], w))
            if (
                pair[0][-1] == "ok"
                and pair[1][-1] != "ok"
                and (key != "C" or len(pair[0][0][5].l.ids) > len(hist[-1].l.ids))
            ):
                draw(key, sp, k, pair)
                break
    idx = defaultdict(dict)
    for r in table("main"):
        if r["total"] == "8":
            idx[r["split"], int(r["id"])][r["sel"] + r["key"]] = r
    for key, a, b in [
        ("E", "7Long", "1Long"),
        ("F", "7Long", "7Value"),
        ("G", "7Value", "7Long"),
    ]:
        for (sp, k), row in idx.items():
            if (
                row[a]["success"] != "1"
                or row[b]["success"] != "0"
                or row[b]["reason"] == "timeout"
            ):
                continue
            sc = scene(sp, k, 0)[0]
            pair = []
            for method in [a, b]:
                trace = []
                x, _ = solve(sc, int(method[0]), method[1:], cap=1e6, record=trace)
                pair.append((trace[-1][-1], method + " " + x["decisions"], x["reason"]))
            if pair[0][-1] == "ok" and pair[1][-1] != "ok":
                draw(key, sp, k, pair)
                break
    for k in range(30):
        sc = scene("Combined", k, 10000000)[0]
        trace = []
        x, _ = solve(sc, cap=5, record=trace)
        if x["reason"] == "timeout" and x["steps"] >= 1:
            draw(
                "H",
                "Combined",
                10000000 + k,
                [(trace[-1][-1], "Long / 5 ms", x["reason"])],
            )
            break
    write("cases", log)


if __name__ == "__main__":
    cases()
