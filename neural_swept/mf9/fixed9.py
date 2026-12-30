from online9 import *


def fixed_job(job):
    sp, k, offset, actions = job
    sc, m = scene(sp, k, offset)
    pool = list(
        it.product(actions, ["Long"] if offset == 23000000 else ["Long", "R7", "Value"])
    )
    np.random.default_rng(m["seed"]).shuffle(pool)
    return [dict(**m, **solve(sc, a, key)[0]) for a, key in pool]


if __name__ == "__main__":
    params(801)
    weights8(801)
    rules()
    jobs = [(sp, i, 23000000, tuple(range(10, 22))) for sp in counts for i in range(45)]
    rows = [x for y in runbatch("freeze", jobs, fixed_job) for x in y]
    write("freeze", rows)
    totals = [
        (
            sum(r["success"] for r in rows if r["sel"] == a),
            -sum(r["ms"] for r in rows if r["sel"] == a),
            a,
        )
        for a in range(10, 22)
    ]
    winner = max(totals)[2]
    print(totals, winner, flush=True)
    jobs = [(sp, i, 25000000, (winner, 7)) for sp in counts for i in range(100)]
    write("confirm", [x for y in runbatch("confirm", jobs, fixed_job) for x in y])
