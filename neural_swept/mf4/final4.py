"""Last prospective comparison. No intermediate validation for Fast, same full final gate."""

from refine4 import *


def finalcase(job):
    id, s = job
    rec = []
    tr = {}
    for key in np.random.default_rng(
        int(hashlib.sha256(id.encode()).hexdigest()[:8], 16)
    ).permutation(["E2", "Screen", "Patch2", "FullFast", "Fast", "FastN", "FastQ"]):
        r, z = plan4(s, key) if key in policy else refine(s, key)
        rec.append(dict(id=id, **r))
        tr[key] = z
    name, q, t, o = s
    return id, dict(rows=rec, tr=tr, name=name, q=q, t=t, o=o)


if __name__ == "__main__":
    for name in NAMES:
        world(name)
    jobs = [
        (f"last_{n}_{d}_{i}", long_scene(n, d, i))
        for n in [20, 50, 100]
        for d in [1, 5, 20, 60]
        for i in range(90, 120)
    ]
    np.random.default_rng(726).shuffle(jobs)
    rows = repeat("last", jobs, finalcase, 16)
    save("last", [r for a in rows for r in a["rows"]])
