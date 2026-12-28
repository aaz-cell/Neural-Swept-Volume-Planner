import argparse, csv, json, os, platform, subprocess, sys, multiprocessing as mp
from pathlib import Path
import scipy, shapely
from scenarios import make, CASES, clear_ends
from engine import CFG, F, FIELDS, MODES, np, evaluate
from solver import solve, objective


def default(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x.item()


def dump(path, d):
    path.write_text(json.dumps(d, default=default, allow_nan=False))


def write(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(task):
    case, seed, folder, cfg = task
    scene = make(case, seed)
    orig = scene[3].copy()
    if cfg.get("clear_endpoints"):
        scene = clear_ends(scene)
    name, q, t, o = scene
    key = f"{case}_{seed:03d}"
    raw = folder / "raw"
    audits = {}
    ref = None
    # Evaluate all modes against the same dense full-body and per-cell oracle, outside planner clocks.
    for mode in MODES:
        a = evaluate(
            *scene,
            mode,
            "multi_active",
            "audit",
            steps=cfg["reference_steps"],
            sub=cfg["sub"],
            depth=cfg["depth"],
            tol=cfg["tol"],
            margin=cfg["margin"],
            safe=cfg["safe"],
        )
        if ref is None:
            ref = a.r[:, :, :, F.d].copy()
        assert np.array_equal(ref, a.r[:, :, :, F.d])
        assert not ((a.r[:, :, :8, F.lower] > ref[:, :, :8] + 1e-8)).any()
        audits[mode] = a.r
        if mode == "all":
            full = a
        if mode == "adaptive":
            assert not (
                (a.r[:, :, :8, F.selected] == 0) & (ref[:, :, :8] <= cfg["safe"])
            ).any()
            np.testing.assert_allclose(full.g, a.g, rtol=1e-9, atol=1e-9)
            assert abs(full.cost - a.cost) < 1e-10
            audits.update(
                cost_delta=np.abs(full.cost - a.cost),
                grad_delta=np.max(abs(full.g - a.g)),
            )
    for beta in [50, 100, 200]:
        for mode in ["adaptive", "all"]:
            v = evaluate(
                *scene, mode, "soft_min", "local", beta=beta, steps=cfg["steps"]
            )
            assert v.m["bias"] <= v.m["soft_bound"] + 1e-10
            audits[mode + str(beta)] = np.array(
                [v.m["bias"], v.m["soft_bound"], v.m["obstacle"]]
            )
    # Small step along neural planner gradient, checked by independent whole-body geometry.
    truth = evaluate(
        *scene,
        "all",
        "hard_min",
        "global",
        steps=cfg["reference_steps"],
        jerk=0,
        dynamic=0,
    )
    for mode in MODES:
        v = evaluate(*scene, mode, "hard_min", "network", jerk=0, dynamic=0)
        z = q.copy()
        g = v.g
        norm = np.linalg.norm(g)
        z[1:-1] -= 0.001 * g / max(norm, 1e-10)
        check = evaluate(
            name,
            z,
            t,
            o,
            "all",
            "hard_min",
            "global",
            steps=cfg["reference_steps"],
            jerk=0,
            dynamic=0,
        )
        audits["step_" + mode] = np.array(
            [norm, truth.cost, check.cost, v.m["fallback_count"], v.m["rows"]]
        )
    audits["coeff"] = truth.c
    np.savez_compressed(raw / (key + ".npz"), **audits)
    data = dict(name=name, q=q, dt=t, obstacles=o, original_obstacles=orig, runs={})
    records = []
    rng = np.random.default_rng(seed * 100 + CASES.index(case))
    for budget in ["fixed", "long"]:
        for method in rng.permutation(list(cfg["groups"])):
            rec, trace = solve(scene, method, budget, cfg)
            data["runs"][budget + method] = trace
            records.append(dict(case=case, seed=seed, **rec))
    dump(raw / (key + ".json"), data)
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--clear-endpoints", action="store_true")
    p.add_argument("--matched", action="store_true")
    p.add_argument("--cases", nargs="+", default=CASES, choices=CASES)
    args = p.parse_args()
    folder = args.output
    CFG["clear_endpoints"] = args.clear_endpoints
    if args.matched:
        CFG["groups"]["G5"] = ["adaptive", "hard_min", "local"]
    (folder / "raw").mkdir(exist_ok=False, parents=True)
    dump(
        folder / "manifest.json",
        dict(
            config=CFG,
            fields=FIELDS,
            workers=args.workers,
            seeds=args.seeds,
            cases=args.cases,
            python=sys.version,
            platform=platform.platform(),
            cpu=next(x for x in open("/proc/cpuinfo") if "model name" in x).strip(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            shapely=shapely.__version__,
            threads={
                k: os.getenv(k) for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"]
            },
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
        ),
    )
    tasks = [(case, i, folder, CFG) for i in range(args.seeds) for case in args.cases]
    with mp.Pool(args.workers) as pool, (folder / "runs.csv").open("w") as f:
        for i, records in enumerate(pool.imap(run, tasks)):
            if not i:
                w = csv.DictWriter(f, fieldnames=list(records[0]))
                w.writeheader()
            w.writerows(records)
            f.flush()
            if i % 14 == 0:
                print(i + 1, "/", len(tasks), flush=True)
    print("complete", len(tasks) * 2 * len(CFG["groups"]))
