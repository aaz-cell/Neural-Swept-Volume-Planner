from solve6 import *
import sys


def generate(job):
    split, i = job
    aug = split == "augment"
    scene, meta, ref = make6("train" if aug else split, i)
    r, _, tr = run6(
        scene,
        "M4" if aug else "O6",
        record=True,
        teach=True,
        predict=globals().get("nn6"),
    )
    previous = None
    for j, row in enumerate(tr):
        row.update(
            iteration_id=j,
            scene_id=meta["seed"],
            H="I",
            rho=200,
            previous_step=previous if previous is not None else np.zeros_like(row["z"]),
        )
        if row["accepted"]:
            previous = row["z"]
    return dict(scene=scene, meta=meta, reference=ref, rec=r, trace=tr)


def produce(split, n):
    if split == "augment":
        from train6 import loadall

        global nn6
        nn6 = loadall(["N2"])
    data = batch6(split, [(split, i) for i in range(n)], generate)
    rows = []
    for a in data:
        s = a["trace"]
        r = a["rec"]
        rows.append(
            dict(
                **a["meta"],
                reason=r["reason"],
                nsteps=len(s),
                contacts=sum(len(j["b"]) for j in s),
                sat=sum((abs(j["teacher"]["zs"]) >= j["r"] - 1e-7).sum() for j in s),
                worse=sum(j["after"] > j["before"] for j in s),
                added=sum((j["links"] < 0).sum() for j in s[1:])
            )
        )
    save6(split, rows)
    print(
        split,
        len(rows),
        sum(r["nsteps"] for r in rows),
        sum(r["contacts"] for r in rows),
    )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        split, n = arg.split(":")
        produce(split, int(n))
