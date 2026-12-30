from base10 import *


def rerun(job):
    sp, i = job
    sc, m = scene(sp, i, 10000000)
    data = []
    for j in np.random.default_rng(m["seed"]).permutation(7):
        r, c = baseline(sc, j)
        data.append({**m, **r, "method": "B" + str(j)})
    return data


if __name__ == "__main__":
    jobs = [(sp, i) for sp, n in counts.items() for i in range(n)]
    write("regression", [r for x in runbatch("legacy10", jobs, rerun) for r in x])
