"""Evidence beyond the selected domain. Include all numerical failures."""

from opt3 import *
from report import groups, save
import scipy, torch, matplotlib


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def audit():
    a = dict(np.load(OUT / "data/split3.npz"))
    p = np.load(OUT / "prediction.npz")
    y = a["y"]
    in_grid = p["in_grid"]
    # Multiple labels for exactly the same polynomial, time interval and obstacle.
    _, gid, counts = np.unique(
        a["x"][:, :23], axis=0, return_inverse=True, return_counts=True
    )

    def span(v):
        lo = np.full(len(counts), np.inf)
        hi = -lo
        np.minimum.at(lo, gid, v)
        np.maximum.at(hi, gid, v)
        return hi - lo

    good = (
        (counts > 1)
        & (span(in_grid.astype(float)) == 0)
        & (np.bincount(gid, weights=in_grid) > 0)
    )
    truth = span(y[:, 0])
    estimate = span(p["E"][:, 0])
    use = good & (truth > 0.01)
    records = dict(
        multiple=int(good.sum()),
        different=int(use.sum()),
        span_mae=abs(truth[use] - estimate[use]).mean(),
        span_detect=int(sum(estimate[use] > 0.01)),
        lb_violations=int(sum(y[:, 22] > y[:, 0] + 1e-8)),
    )
    rows = []
    for m in ["E", "E_cal", "Grid"]:
        z = p[m][:, 0]
        for label, mask in [
            ("grid", in_grid),
            ("seen", in_grid & (a["info"][:, 1] < 6)),
            ("unseen", in_grid & (a["info"][:, 1] >= 6)),
            ("switch", in_grid & (y[:, 19] > 0)),
            ("cut", in_grid & (y[:, 9] == 0)),
            ("multi", in_grid & (a["info"][:, 7] > 1)),
            ("fast", in_grid & (y[:, 13] > 0.001)),
            ("all_ood24", np.ones(len(y), bool)),
        ]:
            est = z.copy()
            if label == "all_ood24":
                for i, name in enumerate(NAMES):
                    ix = (~in_grid) & (a["info"][:, 1] == i)
                    if ix.any():
                        est[ix] = teach(name, a["x"][ix], 24)[0][:, 0]
            err = est[mask] - y[mask, 0]
            r = dict(
                model=m,
                segment=label,
                n=len(err),
                mae=abs(err).mean(),
                coverage=np.mean(err <= 0),
                risk99=np.quantile(err.clip(0), 0.99),
                max_over=err.max(),
            )
            for h, key in [(0, "collision"), (0.09, "danger")]:
                idx = mask & (y[:, 0] <= h)
                r[key] = int(sum(idx))
                r[key + "_miss"] = int(sum(est[idx] > h))
                r[key + "_false_alarm"] = int(sum((est[mask] <= h) & (y[mask, 0] > h)))
            rows.append(r)
    save("calibration", rows)
    counts = {}
    for file in ["baseline", "raw", "short_raw", "transfer_raw", "holdout_raw"]:
        with (OUT / (file + ".csv")).open() as f:
            data = list(csv.DictReader(f))
        assert all(
            not int(r["success"])
            or (
                float(r["lower_clearance"]) > 0
                and not int(r["timeout"])
                and not int(r["dynamics"])
            )
            for r in data
        )
        counts[file] = dict(
            n=len(data),
            failed=sum(1 - int(r["success"]) for r in data),
            timeout=sum(int(r["timeout"]) for r in data),
            returned_collision=sum(
                int(r["collision"]) * int(r["success"]) for r in data
            ),
        )
    files = (
        [f for f in D.iterdir() if f.suffix in {".py", ".cpp", ".sh"}]
        + list((OUT / "data").glob("*/best.pt"))
        + [
            OUT / "data/E/weights.txt",
            OUT / "data/E/margin.txt",
            ROOT / "results/top2/best.pt",
        ]
    )
    info = dict(
        baseline=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        cpu=next(
            s.strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        ),
        os=platform.platform(),
        python=platform.python_version(),
        compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[
            0
        ],
        libraries={
            m.__name__: m.__version__ for m in [scipy, np, torch, matplotlib, sh, osqp]
        },
        threads={
            k: os.getenv(k, "2" if k == "MF3_THREADS" else "")
            for k in [
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "MF3_THREADS",
            ]
        },
        methods=METHODS,
        config=CONFIG,
        teacher=json.loads((OUT / "data/teacher.json").read_text()),
        sha256={
            str(f.relative_to(ROOT) if f.is_relative_to(ROOT) else f): digest(f)
            for f in files
        },
        validation=counts,
        local=records,
    )
    dump(OUT / "environment.json", info)
    print(records, counts)


if __name__ == "__main__":
    audit()
