"""Summarize ALL attempted trajectories and separate initial, paired routing probes."""

import csv, json, sys
from pathlib import Path
from collections import defaultdict
from run import write, dump
from engine import CFG, F, np, MODES


def pct(x, p):
    return float(np.percentile(x, p)) if len(x) else None


def ratio(a, b):
    return float(a / b) if b else None


def plan(d):
    r = list(csv.DictReader((d / "runs.csv").open()))
    assert len(set((a["case"], a["seed"], a["budget"], a["method"]) for a in r)) == len(
        r
    )
    methods = json.loads((d / "manifest.json").read_text())["config"]["groups"]
    assert len(r) == 2 * len(methods) * len(list((d / "raw").glob("*.json")))
    assert not any(
        int(x["success"])
        and (int(x["collision"]) or int(x["timeout"]) or not int(x["valid"]))
        for x in r
    )
    out = []
    detail = []
    for budget in ["fixed", "long"]:
        for method in methods:
            group = [a for a in r if a["budget"] == budget and a["method"] == method]
            for k in ["all"] + sorted(set(a["case"] for a in group)):
                rows = [a for a in group if k == "all" or a["case"] == k]
                a = {
                    key: np.array([float(x[key]) for x in rows])
                    for key in rows[0]
                    if key
                    not in ["case", "shape", "seed", "method", "budget", "status"]
                }
                line = dict(
                    method=method,
                    budget=budget,
                    case=k,
                    n=len(rows),
                    **{key: v.mean() for key, v in a.items()}
                )
                line.update(
                    success_n=int(a["success"].sum()),
                    success_with_margin=int(
                        np.sum((a["success"] > 0) & (a["clearance"] >= CFG["safe"]))
                    ),
                    success_margin_lower=int(
                        np.sum(
                            (a["success"] > 0) & (a["lower_clearance"] >= CFG["safe"])
                        )
                    ),
                    returned_collision=int(np.sum(a["success"] * a["collision"])),
                    network_shape_rows=ratio(
                        a["rows"].sum(),
                        sum(x["shape"] in ["L", "T", "circle", "long"] for x in rows),
                    ),
                    line_failure_runs=int(np.sum(a["line_failures"] > 0)),
                    opposition=ratio(a["cancel"].sum(), a["groups"].sum()),
                    fallback_per_eval=ratio(
                        a["fallback_count"].sum(), a["evaluations"].sum()
                    ),
                    min_clearance=a["clearance"].min(),
                )
                for key, v in a.items():
                    if key.endswith("_ms"):
                        for p in [50, 95, 99]:
                            line[key + "_p" + str(p)] = pct(v, p)
                (out if k == "all" else detail).append(line)
    write(d / "summary.csv", out)
    write(d / "cases.csv", detail)
    return out


def selection(a, mode, name):
    d = a[:, :8, F.d]
    lb = a[:, :8, F.lower]
    m = a[:, :8, F.selected] > 0
    true = d <= CFG["safe"]
    hit = d <= 0
    k = m.sum(1)
    nearest = d <= d.min(1, keepdims=True) + 1e-7
    return dict(
        mode=mode,
        shape=name,
        n=len(a),
        danger=int(true.sum()),
        miss=int((true & ~m).sum()),
        empty=int((~true.any(1)).sum()),
        empty_kept=int((~true.any(1) & m.any(1)).sum()),
        recall=ratio((true & m).sum(), true.sum()),
        precision=ratio((true & m).sum(), m.sum()),
        collision=int(hit.sum()),
        collision_miss=int((hit & ~m).sum()),
        collision_recall=ratio((hit & m).sum(), hit.sum()),
        nearest=np.mean((m & nearest).any(1)),
        mean_k=k.mean(),
        p95_k=pct(k, 95),
        max_k=int(k.max()),
        pruned=1 - m.mean(),
        bound_violations=int((lb > d + 1e-9).sum()),
        **{"k" + str(i): int((k == i).sum()) for i in range(9)}
    )


def network(a, mode, name, idx=-1):
    cells = a[:, :8]
    truth = a[:, 8]
    mask = (
        cells[:, :, F.best]
        if idx < 0
        else cells[:, :, F.selected] * (np.arange(8) == idx)
    )
    i, j = np.where(mask > 0)
    p = cells[i, j]
    y = truth[i]
    d = y[:, F.d]
    e = p[:, F.raw] - d
    danger = d < CFG["safe"]
    hit = d < 0
    g = p[:, F.gx : F.gy + 1]
    u = y[:, F.x : F.y + 1]
    norm = np.linalg.norm(g, axis=1)
    ref = np.linalg.norm(u, axis=1)
    ok = (norm > 1e-6) & (ref > 1e-6) & (y[:, F.ambiguous] == 0)
    cos = np.clip((g[ok] * u[ok]).sum(1) / (norm[ok] * ref[ok]), -1, 1)
    angles = np.rad2deg(np.arccos(cos))
    return dict(
        mode=mode,
        shape=name,
        region=idx,
        n=len(i),
        skipped=len(a) - len(i),
        invalid=int((p[:, F.valid] == 0).sum()),
        mae=abs(e).mean(),
        rmse=np.sqrt((e * e).mean()),
        max_over=max(0, e.max()),
        p95_over=pct(e.clip(0), 95),
        p99_over=pct(e.clip(0), 99),
        coverage=np.mean(p[:, F.cal] <= d),
        danger=int(danger.sum()),
        miss_raw=int((danger & (p[:, F.raw] >= CFG["safe"])).sum()),
        miss_cal=int((danger & (p[:, F.cal] >= CFG["safe"])).sum()),
        collision=int(hit.sum()),
        miss_sign=int((hit & (p[:, F.raw] >= 0)).sum()),
        miss_sign_cal=int((hit & (p[:, F.cal] >= 0)).sum()),
        time_mae=abs(p[ok, F.time] - y[ok, F.t]).mean(),
        fallback=p[:, F.fallback].mean(),
        ties=int(y[:, F.ambiguous].sum()),
        zero=int(((norm <= 1e-6) | (ref <= 1e-6)).sum()),
        mean_cos=cos.mean(),
        angle=angles.mean(),
        p95_angle=pct(angles, 95),
        opposite=(cos < 0).mean(),
        norm_error=abs(norm[ok] - ref[ok]).mean(),
    )


def probes(d):
    by = defaultdict(list)
    soft = []
    steps = []
    cost = []
    grad = []
    failure = []
    probes = []
    for f in sorted((d / "raw").glob("*.npz")):
        data = json.loads(f.with_suffix(".json").read_text())
        name = data["name"]
        for run, trace in data["runs"].items():
            for fail in trace["failures"]:
                for z in fail["events"]:
                    failure.append(
                        dict(id=f.stem, run=run, attempt=fail["attempt"], **z)
                    )
        with np.load(f) as a:
            for mode in MODES:
                rows = a[mode].reshape(-1, 9, 20)
                by[name, mode].append(rows)
                if name in ["T", "long", "L", "circle"]:
                    norm, before, after, fb, n = a["step_" + mode]
                    steps.append(
                        dict(
                            id=f.stem,
                            shape=name,
                            mode=mode,
                            norm=norm,
                            before=before,
                            after=after,
                            fallback=fb,
                            rows=n,
                        )
                    )
                probes.append(dict(id=f.stem, **selection(rows, mode, name)))
            cost.append(a["cost_delta"].item())
            grad.append(a["grad_delta"].item())
            for beta in [50, 100, 200]:
                for m in ["adaptive", "all"]:
                    bias, bound, obs = a[m + str(beta)]
                    soft.append(
                        dict(
                            id=f.stem,
                            mode=m,
                            beta=beta,
                            bias_sum=bias,
                            bound_sum=bound,
                            cost=obs,
                        )
                    )
    write(d / "soft.csv", soft)
    write(d / "step.csv", steps)
    write(d / "probes.csv", probes)
    if failure:
        write(d / "failures.csv", failure)
    regions = []
    neural = []
    step_summary = []
    for m in MODES:
        values = {name: np.concatenate(a) for (name, k), a in by.items() if k == m}
        for name, a in list(values.items()) + [
            ("all", np.concatenate(list(values.values())))
        ]:
            regions.append(selection(a, m, name))
        supported = [
            a for name, a in values.items() if name in ["T", "L", "long", "circle"]
        ]
        if supported:
            all_net = np.concatenate(supported)
            for name, a in list(values.items()) + [("all", all_net)]:
                if (
                    name in ["T", "L", "long", "circle", "all"]
                    and a[:, :8, F.best].sum()
                ):
                    neural.append(network(a, m, name))
            for i in range(8):
                if all_net[:, i, F.selected].sum():
                    neural.append(network(all_net, m, "all", i))
        x = [
            a
            for a in steps
            if a["mode"] == m and a["norm"] > 1e-8 and a["before"] > 1e-10
        ]
        step_summary.append(
            dict(
                mode=m,
                n=len(x),
                down=sum(a["after"] < a["before"] - 1e-10 for a in x),
                up=sum(a["after"] > a["before"] + 1e-10 for a in x),
            )
        )
    write(d / "selection.csv", regions)
    write(d / "network.csv", neural)
    return dict(
        selection=[a for a in regions if a["shape"] == "all"],
        neural=[a for a in neural if a["shape"] == "all" and a["region"] == -1],
        step=step_summary,
        max_cost_delta=max(cost),
        max_gradient_delta=max(grad),
        failure_events=len(failure),
    )


if __name__ == "__main__":
    d = Path(sys.argv[1])
    a = plan(d)
    s = probes(d)
    dump(d / "summary.json", dict(planner=a, **s))
    for x in a:
        print(
            x["budget"],
            x["method"],
            x["success_n"],
            round(x["total_ms"], 2),
            round(x["rows"]),
            round(x["collision"], 3),
            round(x["line_failures"], 3),
        )
    for x in s["selection"]:
        print(x["mode"], x["miss"], x["recall"], x["mean_k"])
