"""对 scenes.py 生成的地图做独立稠密召回复核与绘图。"""

from geometry import *
import json, sys
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from collections import defaultdict

lib.clearance.argtypes = [ptr, ct.c_int, ptr, ct.c_int, ptr, ct.c_int, ct.c_double, ptr]


def gaps(q, cells, res):
    out = np.empty(len(q))
    lib.clearance(
        T, len(T), np.ascontiguousarray(q), len(q), cells, len(cells), res, out
    )
    return out


def read(file):
    # 每条候选独立编号
    paths = defaultdict(list)
    candidates = []
    idx = -1
    for line in file.read_text().splitlines():
        tag, *v = line.split()
        if tag == "topology":
            paths[int(v[0])].append(list(map(float, v[1:])))
        elif tag == "index":
            idx = int(v[0])
        elif tag == "candidate":
            c = defaultdict(list)
            candidates.append(c)
            c["idx"] = idx
            c["loaded"] = int(v[1])
            c["cell"] = float(v[2])
        elif tag == "gate":
            c[tag].append(v)
        elif tag in (
            "stats",
            "window",
            "piece",
            "vertex",
            "coeff",
            "hit",
            "free",
            "prediction",
            "strict_fallback",
        ):
            c[tag].append(list(map(float, v)))
    return paths, candidates


def initial(c, cells, res, threshold):
    pieces = {i: row for k, i, *row in c["piece"] if k == 0}
    active = {h[1] for h in c["hit"] if h[0] == 0 and h[-1]}
    release = {i for k, i in c["free"] if k == 0}
    ref = set()
    lines = []
    curve = []
    grid = []
    for k, j, i, l, h, t0, t1, d, *_ in c["window"]:
        if k:
            continue
        _, _, *ab = pieces[i]
        x = np.array([[*ab, l, h, 0.0, 0.0]])
        q = poses(x, np.linspace(0, 1, 25))[0]
        # 只用起点及最大位移界剔除远格，不用线上包围圆筛选结果
        bound = (
            np.linalg.norm(T, axis=1).max()
            + threshold
            + c["cell"]
            + np.linalg.norm(q[0, :2] - q[-1, :2])
            + 0.001
        )
        near = cells[np.linalg.norm(cells - q[0, :2], axis=1) < bound]
        if len(near):
            rows = np.tile(x, (len(near), 1))
            rows[:, 8:] = near
            if query(rows, 160)[:, 0].min() - c["cell"] < threshold:
                ref.add(j)
        color = (
            ("crimson" if d <= 0 else "#f2b600")
            if j in active
            else ("royalblue" if i in release or i + 1 in release else "seagreen")
        )
        lines.append((q, color))
        curve.extend(zip(np.linspace(t0, t1, len(q)), gaps(q, cells, res)))
        grid.append([j, i, t0, t1, d if d < 1e10 else np.nan, j in active, j in ref])
    return (
        lines,
        np.array(curve),
        grid,
        len(active),
        len(active & ref) / len(ref) if ref else None,
    )


def report(batch, model, out):
    out.mkdir(exist_ok=True, parents=True)
    raw = [json.loads(l) for l in (batch / "runs.jsonl").read_text().splitlines()]
    results = []
    detail = None
    for a in raw:
        folder = batch / "runs" / a["run_id"]
        scene = Path(a["tasks_file"]).parent
        res = yaml.safe_load((scene / "map.yaml").read_text())["resolution"]
        cells = np.ascontiguousarray(
            (
                np.argwhere(np.asarray(Image.open(scene / "map.pgm"))[::-1] < 100)[
                    :, ::-1
                ]
                + 0.5
            )
            * res
        )
        m = a["method_name"]
        r = {
            k: a[k]
            for k in [
                "method_name",
                "run_id",
                "random_seed",
                "executable",
                "t_first_feasible_ms",
                "t_total_ms",
                "total_time_budget_sec",
                "minimum_external_clearance_m",
                "trajectory_length_m",
                "smoothness_cost",
                "full_svsdf_call_count",
                "validation_recovery_attempt_count",
                "failure_reason",
                "planner_status",
            ]
        }
        r["in_budget"] = bool(
            a["executable"] and a["t_total_ms"] <= 1000 * a["total_time_budget_sec"]
        )
        r["first_in_budget"] = bool(
            a["executable"]
            and a["t_first_feasible_ms"] != None
            and a["t_first_feasible_ms"] <= 1000 * a["total_time_budget_sec"]
        )
        results.append(r)
        if a["executable"]:
            tr = np.loadtxt(folder / "trajectory.csv", skiprows=1, delimiter=",")
            gap = gaps(tr[:, 1:4], cells, res)
            r["sampled_polygon_cell_gap_m"] = float(gap.min())
        if not (folder / "swept.trace").exists():
            continue
        paths, cs = read(folder / "swept.trace")
        if not cs:
            continue
        stats = [c["stats"][0] for c in cs if c["stats"]]
        if stats:
            r.update(
                zip(
                    [
                        "geometry_queries",
                        "geometry_ms",
                        "neural_queries",
                        "neural_ms",
                        "geometry_fallbacks",
                        "nonzero_neural_terms",
                    ],
                    np.sum(stats, 0)[:6].tolist(),
                )
            )
            r["neural_used"] = r["nonzero_neural_terms"] > 0
        r["model_loaded"] = any(c["loaded"] for c in cs)
        r["strict_fallbacks"] = sum(len(c["strict_fallback"]) for c in cs)
        r["local_retries"] = sum(
            sum(int(g[1]) == 0 for g in c["gate"][:-1]) for c in cs
        )
        c = next((c for c in cs if c["idx"] == a["selected_candidate_index"]), cs[0])
        if c["stats"]:
            r.update(zip(["variable_ratio", "length_ratio"], c["stats"][0][6:8]))
        lines, curve, grid, r["critical_windows"], r["recall"] = initial(
            c, cells, res, threshold
        )
        np.savetxt(
            out / (a["run_id"] + ".csv"),
            grid,
            delimiter=",",
            header="window,piece,t0,t1,lower_gap,active,reference",
        )
        if a["executable"] and c["prediction"] and c["hit"] and m == "neural_hybrid":
            detail = c, paths, lines, curve, tr, gap, cells, res
    (out / "metrics.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in results)
    )
    summary = {}
    for m in {r["method_name"] for r in results}:
        group = [r for r in results if r["method_name"] == m]
        summary[m] = dict(
            count=len(group),
            success_rate=np.mean([r["executable"] for r in group]),
            budget_rate=np.mean([r["in_budget"] for r in group]),
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    loss = np.loadtxt(model / "loss.csv", delimiter=",", ndmin=2)
    test = np.loadtxt(model / "test.csv", delimiter=",")
    ax[0, 0].plot(loss)
    ax[0, 0].legend(["loss", "val MAE"])
    ax[0, 0].set_xlabel("Epoch")
    ax[0, 1].hist(test[:, 2] * 1000, bins=70)
    ax[0, 1].set_xlabel("Test error (mm)")
    ax[1, 0].scatter(test[:, 0], test[:, 1], s=1)
    ax[1, 0].plot([-0.2, 0.5], [-0.2, 0.5], "k--")
    ax[1, 0].set(xlabel="Geometric (m)", ylabel="Prediction (m)")
    ax[1, 1].barh(
        [r["method_name"] for r in results], [r["t_total_ms"] for r in results]
    )
    ax[1, 1].set_xlabel("Total (ms)")
    fig.savefig(out / "benchmark.png", dpi=150)
    plt.close(fig)
    if detail is None:
        return
    c, paths, lines, curve, tr, gap, cells, res = detail
    fig = plt.figure(figsize=(14, 10), layout="constrained")
    ax = fig.subplot_mosaic("AAA\nBBC\nDDE\nFFF")
    hits = [h for h in c["hit"] if h[0] == 0]
    h = min(hits, key=lambda row: row[11])
    _, _, i, edge, oid, ox, oy, bx, by, gx, gy, d, u, t, on = h
    row = next(v for v in c["piece"] if v[0] == 0 and v[1] == i)
    q = poses(np.array([[*row[4:], 0, 1, ox, oy]]), [u])[0, 0]
    co, si = np.cos(q[2]), np.sin(q[2])
    body = np.vstack([T, T[0]]) @ np.array([[co, si], [-si, co]]) + q[:2]
    for key in "AB":
        a = ax[key]
        for seq, color in lines:
            a.plot(*seq[:, :2].T, c=color, lw=6)
        if paths[c["idx"]]:
            a.plot(*np.array(paths[c["idx"]]).T, "k:", lw=2)
        a.plot(*tr[:, 1:3].T, c="purple", lw=1.6)
        a.scatter(*cells.T, s=12, c="0.35", marker="s")
        a.plot(*body.T, "k-")
        a.plot([ox, bx], [oy, by], c="orange", lw=3)
        a.scatter(ox, oy, c="red")
        a.arrow(ox, oy, 0.1 * gx, 0.1 * gy, color="teal", width=0.006)
        a.set_aspect("equal")
        a.set(xlim=(0.7, 7.3), ylim=(2.48, 3.55))
    ax["A"].legend(
        [
            Line2D([], [], color=v, lw=3)
            for v in ["seagreen", "#f2b600", "crimson", "royalblue", "purple", "k"]
        ],
        [
            "Safe",
            "Critical",
            "Collision bound",
            "Guard",
            "Validated",
            "Topology (dotted)",
        ],
        ncol=6,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.36),
    )
    ax["B"].set(
        xlim=(ox - 0.85, ox + 0.85),
        ylim=(q[1] - 0.55, q[1] + 0.55),
        title=f"Initial t={t:.3f} s | edge {int(edge)} | cell {int(oid)}",
    )
    pred = np.array(c["prediction"])
    ax["C"].scatter(pred[:, 3], pred[:, 4], s=6)
    ax["C"].plot([0, 0.3], [0, 0.3], "k--")
    ax["C"].set(xlabel="Geometry (m)", ylabel="Online prediction (m)")
    ax["D"].plot(*curve.T, label="Initial")
    ax["D"].plot(tr[:, 0], gap, label="Validated")
    ax["D"].legend()
    ax["D"].set(xlabel="Time (s)", ylabel="Sampled gap (m)")
    free = np.array(c["free"])
    ax["E"].scatter(free[:, 1], free[:, 0], marker="s")
    ax["E"].set(xlabel="Released knot", ylabel="Iteration")
    for k, j, i, l, h, t0, t1, d, *_ in c["window"]:
        if d < 1e10:
            ax["F"].plot(
                [t0, t1],
                [k, k],
                lw=5,
                c="crimson" if d <= 0 else "#f2b600" if d < threshold else "seagreen",
            )
    ax["F"].set(xlabel="Screened intervals (s)", ylabel="Iteration")
    fig.savefig(out / "trajectory.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    import os

    threshold = yaml.safe_load(
        Path(
            os.environ.get(
                "NS_CONFIG", root / "isweep_planner/config/neural_swept.yaml"
            )
        ).read_text()
    )["activate"]
    report(*map(Path, sys.argv[1:]))
