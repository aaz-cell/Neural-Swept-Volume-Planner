from opt3 import *
from scenarios import clear_ends

R4 = Path(os.getenv("MF4_OUT", ROOT / "results/mf4")).resolve()
M4 = Path(os.getenv("MF4_MODEL", ROOT / "models/mf4")).resolve()
R4.mkdir(exist_ok=True, parents=True)
M4.mkdir(exist_ok=True, parents=True)


def save(name, rows):
    path = R4 / (name + ".csv")
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        w.writeheader()
        w.writerows(rows)


def scenes():
    for file in inputs():
        yield "clear_" + file.stem, scene(file)
    for case in CASES:
        for i in range(30):
            yield f"hold_{case}_{i}", clear_ends(make(case, 731810 + i))


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    dump(tmp, data)
    tmp.replace(path)


def repeat(tag, jobs, fn, workers=12):
    folder = R4 / tag
    folder.mkdir(exist_ok=True)
    assert len({j[0] for j in jobs}) == len(jobs)
    rest = [j for j in jobs if not (folder / (j[0] + ".json")).exists()]
    with mp.get_context("fork").Pool(workers) as pool:
        for i, (id, z) in enumerate(pool.imap_unordered(fn, rest)):
            atomic(folder / (id + ".json"), z)
            if i % 100 == 0:
                print(tag, i, len(rest), flush=True)
    return [json.loads((folder / (j[0] + ".json")).read_text()) for j in jobs]


def baseline(job):
    id, s = job
    rows = []
    for key in np.random.default_rng(
        int(hashlib.sha256(id.encode()).hexdigest()[:8], 16)
    ).permutation(["B2", "B3", "B4", "SQP"]):
        r, _ = (
            solve(s, "E8", "long", CONFIG)
            if key == "B2"
            else plan(s, {"B3": "M2", "B4": "E0", "SQP": "SQP"}[key], "long", 8)
        )
        rows.append(dict(id=id, group=key, **r))
    return id, rows


if __name__ == "__main__":
    for n in NAMES:
        geo(n)
    jobs = list(scenes())
    rows = sum(repeat("baseline", jobs, baseline), [])
    save("baseline", rows)
    for group in ["B2", "B3", "B4", "SQP"]:
        for split in ["clear", "hold"]:
            a = [r for r in rows if r["group"] == group and r["id"].startswith(split)]
            print(
                group,
                split,
                len(a),
                sum(r["success"] for r in a),
                np.mean([r["total_ms"] for r in a]),
            )
