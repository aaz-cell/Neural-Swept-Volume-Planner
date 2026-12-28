"""Record the source and data identity and produce phase-level evidence indices."""

from stats4 import *
import torch, scipy, matplotlib


def digest(p):
    with p.open("rb") as f:
        h = hashlib.sha256()
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def main():
    here = Path(__file__).parent
    versions = {
        m.__name__: m.__version__ for m in [np, torch, scipy, sh, matplotlib, osqp]
    }
    files = (
        [p for p in here.iterdir() if p.is_file()]
        + list(M4.glob("*.*"))
        + list((OUT / "data").glob("split*.npz"))
        + list(R4.glob("*.csv"))
        + list(R4.glob("*.so"))
        + [OUT / "data/E/weights.txt"]
    )
    ros = []
    for path in sorted(R4.glob("ros_*/*/runs.csv")):
        for r in csv.DictReader(path.open()):
            ros.append(
                dict(
                    folder=str(path.relative_to(R4)),
                    **{
                        k: r.get(k)
                        for k in [
                            "dataset_id",
                            "method",
                            "task_id",
                            "planner_status",
                            "executable",
                            "t_total_ms",
                            "t_risk_classification_ms",
                            "dynamics_valid",
                            "boundary_continuous",
                        ]
                    },
                )
            )
    if ros:
        save("ros_baseline", ros)
    base = []
    for group in ("B0", "B2", "B3", "B4", "SQP"):
        for split in ["clear", "hold"]:
            a = [
                r
                for r in rows("b0" if group == "B0" else "baseline")
                if r["group"] == group and r["id"].startswith(split)
            ]
            base.append(
                dict(
                    group=group,
                    suite=split,
                    n=len(a),
                    won=int(vec(a, "success").sum()),
                    **detail(vec(a, "total_ms"), "ms"),
                )
            )
    save("baseline_summary", base)
    summaries = rows("summary")
    sets = [
        "pilot",
        "paired",
        "deadline",
        "length",
        "ablation",
        "fresh",
        "confirm",
        "last",
        "strict",
    ]
    counts = {tag: sum(1 for _ in (R4 / (tag + ".csv")).open()) - 1 for tag in sets}
    groups = [
        "baseline_summary models times batch_summary geometry ros_baseline",
        "recall threshold geos contacts windows physical4 intervals",
        "pilot fd",
        "paired deadline",
        "length ablation",
        "fresh confirm last strict",
        "summary effects failures replay",
    ]
    for i, keys in enumerate(groups, 1):
        paths = [k + ".csv" for k in keys.split() if (R4 / (k + ".csv")).exists()]
        if i == 3:
            paths += ["checks.json"]
        records = [
            dict(file=p, bytes=(R4 / p).stat().st_size, sha256=digest(R4 / p))
            for p in paths
        ]
        dump(
            R4 / f"phase{i}.json",
            dict(
                evidence=records,
                summary=[
                    r
                    for r in summaries
                    if r["tag"] in keys.split()
                    and r["suite"]
                    in ["hold", "long", "last", "confirm", "strict", "fresh", "clear"]
                ],
            ),
        )
    gpu = (
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
            capture_output=True,
        )
        if __import__("shutil").which("nvidia-smi")
        else None
    )
    dump(
        R4 / "manifest.json",
        dict(
            base_commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            cpu=next(
                s.split(":", 1)[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            gpu=(
                gpu.stdout.strip()
                if gpu and not gpu.returncode
                else "GPU unavailable in sandbox; CPU training and inference"
            ),
            python=platform.python_version(),
            compiler=subprocess.check_output(
                ["g++", "--version"], text=True
            ).splitlines()[0],
            libraries=versions,
            training_seed=477,
            experiment_seeds=dict(
                length=[47000, 47002],
                fresh=[47030, 47059],
                confirm=[47060, 47089],
                last=[47090, 47119],
                strict=[47120, 47149],
            ),
            threads={
                k: os.getenv(k)
                for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]
            },
            counts=counts,
            failures=len(rows("failures")),
            hashes={
                str(f.relative_to(ROOT) if f.is_relative_to(ROOT) else f.name): digest(
                    f
                )
                for f in files
            },
        ),
    )
    print(counts, sum(counts.values()))


if __name__ == "__main__":
    main()
