from plan4 import *
from collections import defaultdict


def long_scene(n, density, i):
    seed = 47000 + i
    rng = np.random.default_rng(seed)
    name = ["rect", "L", "T", "long", "U", "comb", "wave", "star", "circle"][i % 9]
    top = partition(name)[0][:, 1].max()
    q = np.c_[np.arange(n + 1) * 0.68, np.zeros(n + 1), np.zeros(n + 1)]
    t = np.full(n, 1.6)
    ids = rng.choice(np.arange(n), max(1, round(n * density / 100)), replace=False)
    o = np.c_[(ids + 0.5) * 0.68, top + rng.uniform(-0.065, 0.035, len(ids))]
    return name, q, t, o


def fixtures(reps=3):
    for n in [10, 20, 50, 100]:
        for d in [1, 5, 10, 20, 40, 60, 80, 100]:
            for i in range(reps):
                yield f"long_{n}_{d}_{i}", long_scene(n, d, i)


def difficult(i):
    name, q, t, o = long_scene(20, 10, i)
    if i % 3 == 0:
        o = np.vstack([o, q[0, :2]])
    if i % 3 == 1:
        o = np.vstack([o, [[6.8, 0.01], [6.8, -0.05]]])
    if i % 3 == 2:
        o = np.vstack(
            [
                o,
                [
                    [6.8, partition(name)[0][:, 1].max() - 0.02],
                    [6.8, partition(name)[0][:, 1].min() + 0.02],
                ],
            ]
        )
    return name, q, t, o


def work(job):
    id, scene, keys, limit = job
    name, q, t, o = scene
    seed = int(hashlib.sha256(id.encode()).hexdigest()[:8], 16)
    rows = []
    tr = {}
    for k in np.random.default_rng(seed).permutation(keys):
        r, z = plan4(scene, k, limit)
        rows.append(dict(id=id, **r))
        tr[k] = z
    return id, dict(rows=rows, tr=tr, q=q, t=t, o=o, name=name)


def study(tag, reps=3):
    for name in NAMES:
        world(name)
    # Exclude cold model and solver import costs.
    plan4(long_scene(10, 5, 0), "Geo10")
    base = [f"E{i}" for i in range(12)] + ["Geo10", "Geo11", "Brent", "Screen"]
    jobs = []
    if tag == "paired":
        jobs = [(id, s, base, 3000) for id, s in scenes()]
        jobs += [(f"hard_{i}", difficult(i), base, 3000) for i in range(27)]
    if tag == "length":
        jobs = [(id, s, base, 3000) for id, s in fixtures(reps)]
    if tag == "ablation":
        keys = [k for k in policy if k[0] in "VWS"]
        jobs = [(id, s, keys, 3000) for id, s in list(scenes())[::14]]
        jobs += [
            (id, s, keys, 3000)
            for id, s in fixtures(reps)
            if len(s[2]) in [10, 20] and int(id.split("_")[2]) in (5, 20, 60)
        ]
    if tag == "deadline":
        jobs = [
            (id, s, ["E0", "E2", "E8", "E9", "E11", "Geo11"], 35)
            for id, s in list(scenes())[420:]
        ]
    if tag == "pilot":
        jobs = [
            (id, s, ["E0", "E2", "E4", "E6", "E8"], 3000)
            for id, s in fixtures(1)
            if len(s[2]) <= 20
        ]
    np.random.default_rng(406).shuffle(jobs)
    # Retain large traces on disk, aggregate just the rows.
    folder = R4 / tag
    folder.mkdir(exist_ok=True)
    rest = [j for j in jobs if not (folder / (j[0] + ".json")).exists()]
    with mp.Pool(int(os.getenv("WORKERS", "16"))) as pool:
        for i, (id, z) in enumerate(pool.imap_unordered(work, rest)):
            atomic(folder / (id + ".json"), z)
            if i % 20 == 0:
                print(tag, i, len(rest), flush=True)
    rows = [
        r
        for job in jobs
        for r in json.loads((folder / (job[0] + ".json")).read_text())["rows"]
    ]
    save(tag, rows)
    for key in jobs[0][2]:
        a = [r for r in rows if r["key"] == key]
        print(
            tag,
            key,
            len(a),
            sum(r["success"] for r in a),
            *[
                round(np.mean([r[j] for r in a]), 3)
                for j in "ms reduction global_used queries".split()
            ],
        )


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        study(tag, int(os.getenv("REPS", "3")))
