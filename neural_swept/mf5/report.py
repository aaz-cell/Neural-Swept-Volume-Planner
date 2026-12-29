from stats5 import *
import torch, scipy, osqp


def main():
    raw = read5("confirm")
    rows = []
    for split in ("test", "ood"):
        for key in ["R0", "Greedy", "Row", "Policy", "L2", "Blind"]:

            def arr(skip, k=key, col="ms"):
                r = sorted(
                    [
                        r
                        for r in raw
                        if r["split"] == split
                        and r["key"] == k
                        and int(r["skip"]) == skip
                    ],
                    key=lambda r: (r["id"], r["rep"]),
                )
                return v5(r, col).reshape(-1, 2).mean(1)

            t = arr(1)
            y = arr(1, col="success")
            rng = np.random.default_rng(801)
            ix = rng.integers(len(t), size=(3000, len(t)))
            m = dict(
                split=split,
                key=key,
                n=len(y),
                won=y.sum(),
                ms=t.mean(),
                original=arr(0).mean(),
                p95=np.percentile(t, 95),
                p99=np.percentile(t, 99),
                saved=1 - t.mean() / arr(0).mean(),
                queries=arr(1, col="queries").mean(),
                calls0=arr(0, col="queries").mean(),
            )
            for compare, base in [
                ("unoptimized", arr(0)),
                ("row", arr(1, "Row")),
                ("zero", arr(1, "R0")),
            ]:
                delta = t - base
                m[compare + "_lo"], m[compare + "_hi"] = np.percentile(
                    delta[ix].mean(1), [2.5, 97.5]
                )
            rows.append(m)
    save5("confirmation", rows)
    d = read5("deadline")
    dd = []
    for split in ["test", "ood"]:
        for k in sorted(set(r["key"] for r in d)):
            a = [r for r in d if r["id"].startswith(split) and r["key"] == k]
            dd.append(
                dict(
                    split=split,
                    key=k,
                    n=len(a),
                    won=v5(a, "success").sum(),
                    timeout=sum(r["reason"] == "timeout" for r in a),
                    ms=v5(a, "ms").mean(),
                )
            )
    save5("deadline_summary", dd)
    allrows = read5("bench")
    passed = [r for r in allrows if int(r["success"])]
    assert all(
        float(r["lower"]) >= 0.09
        and float(r["dynamic"]) <= 1.000001
        and float(r["join"]) < 1e-7
        for r in passed
    )
    phases = [
        "replay rerun",
        "oracle ceilings",
        "train val cal test ood action_train action_val",
        "network predictions",
        "bench effects",
        "confirm confirmation",
        "deadline deadline_summary dd blocks blocks_tight blocks_qp",
        "summary failures",
    ]
    for i, keys in enumerate(phases):
        dump(
            O / f"phase{i+1}.json",
            {k: len(read5(k)) for k in keys.split() if (O / (k + ".csv")).exists()},
        )
    files = [
        p
        for base in [Path(__file__).parent, M5, O]
        for p in base.iterdir()
        if p.is_file()
        and p.suffix not in [".log", ".zip", ".sha256"]
        and p.name != "manifest.json"
    ]
    dump(
        O / "manifest.json",
        dict(
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            cpu=next(
                s.strip() for s in open("/proc/cpuinfo") if s.startswith("model name")
            ),
            python=platform.python_version(),
            compiler=subprocess.check_output(
                ["g++", "--version"], text=True
            ).splitlines()[0],
            libraries={k.__name__: k.__version__ for k in [torch, scipy, sh, np, osqp]},
            workers=int(os.getenv("WORKERS", 12)),
            threads=os.getenv("OMP_NUM_THREADS"),
            device="CPU",
            train_seeds=[511, 661, 774],
            n=len(allrows),
            verified=len(passed),
            reasons=Counter(r["reason"] for r in allrows),
            hashes={
                (
                    str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name
                ): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in files
            },
        ),
    )


if __name__ == "__main__":
    main()
