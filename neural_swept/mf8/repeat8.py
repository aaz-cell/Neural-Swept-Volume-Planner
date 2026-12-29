from online8 import *


def trial(job):
    sp, k = job
    sc, m, _ = scene8(sp, 10000 + k)
    group = "Geo Wide Same Fixed Old LegacyContinue B7 B9 M8 M9 M11 B4".split()
    np.random.default_rng(m["seed"]).shuffle(group)
    cache = {}
    return [
        dict(**m, **solve8(sc, key, 801, 35, total=8, replays=cache)[0])
        for key in group
    ]


if __name__ == "__main__":
    weights8(801)
    jobs = list(it.product(["hard", "Topology", "Combined", "ID"], range(300)))
    np.random.default_rng(881).shuffle(jobs)
    write("repeat", [x for row in runbatch("repeat", jobs, trial) for x in row])
