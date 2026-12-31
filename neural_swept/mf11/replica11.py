"""Validate a separately constructed MF11 experiment and independently exported arrays."""

import sys, csv, hashlib, os
import numpy as np
from pathlib import Path


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify(original, other, models, out):
    rows = []
    for f in (
        ["frozen.csv"]
        + [
            k + "_manifest.csv"
            for k in (
                "test",
                "independent",
                "shapes",
                "confirm",
                "barnshape",
                "scale",
                "ros2",
            )
        ]
        + ["unseen.csv"]
        + ["late/" + k + ".csv" for k in ("train", "validation", "test", "public")]
        + ["sealed/tasks.csv"]
    ):
        if f == "sealed/tasks.csv" and not (other / f).is_file():
            continue
        a = table(original / f)
        b = table(other / f)

        def logical(t):
            return sorted(
                tuple(sorted((k, v) for k, v in r.items() if k != "front_ms"))
                for r in t
            )

        equal = logical(a) == logical(b)
        print(f, len(a), equal, flush=True)
        if not equal:
            missing = set(logical(a)) - set(logical(b))
            if missing:
                u = dict(next(iter(missing)))
                for r in b:
                    if u.get("uid") == r.get("uid"):
                        print(
                            "field difference",
                            [(k, u[k], r.get(k)) for k in u if u[k] != r.get(k)][:3],
                        )
                        break
        rows.append(
            dict(
                name=f,
                n=len(a),
                equal=equal,
                kind="manifest",
                byte_equal=(original / f).read_bytes() == (other / f).read_bytes(),
            )
        )
    entries = list(sorted(models.glob("*.npz")))
    assert len(entries) == 9
    for p in entries:
        q = other / "models" / p.name
        with np.load(p, allow_pickle=False) as a, np.load(q, allow_pickle=False) as b:
            equal = set(a.files) == set(b.files) and all(
                a[k].shape == b[k].shape
                and a[k].dtype == b[k].dtype
                and np.array_equal(a[k], b[k])
                for k in a.files
            )
            n = sum(a[k].size for k in a.files)
            rows.append(
                dict(
                    name=p.name,
                    n=n,
                    equal=equal,
                    kind="array",
                    byte_equal=p.read_bytes() == q.read_bytes(),
                )
            )
            print(p.name, n, equal, flush=True)
    with out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    assert all(r["equal"] for r in rows)


if __name__ == "__main__":
    src = Path(os.getenv("MF11_OUT", "results/mf11"))
    verify(
        src,
        Path(sys.argv[1]),
        Path(os.getenv("MF11_MODEL", "models/mf11")),
        src / (sys.argv[2] if len(sys.argv) > 2 else "replicated.csv"),
    )
