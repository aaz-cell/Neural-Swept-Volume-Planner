"""Matched local-SDF Hard-Min control. Keep separate from the ten required profiles."""

from run import *


def control(task):
    case, seed, folder = task
    scene = make(case, seed)
    cfg = CFG | dict(groups={"G5": ["adaptive", "hard_min", "local"]})
    r, z = solve(scene, "G5", "long", cfg)
    return dict(case=case, seed=seed, **r), z


if __name__ == "__main__":
    d = Path(sys.argv[1])
    meta = json.loads((d / "manifest.json").read_text())
    with mp.Pool(meta["workers"]) as pool:
        rows, details = zip(
            *pool.map(
                control,
                [(case, i, d) for i in range(meta["seeds"]) for case in meta["cases"]],
            )
        )
    write(d / "matched.csv", rows)
    dump(d / "matched.json", details)
