"""Independent seeds; never skip the last acceptance or any possible success."""

import repair, bench
from bench import *


def job5(job):
    id, split, i = job
    scene, meta = make5(split, i + 5000)
    methods = ["R0", "Row", "Greedy", "L2", "Blind", "Policy"]
    rows = []
    for rep in range(2):
        for j in np.random.default_rng(meta["seed"] + rep).permutation(
            2 * len(methods)
        ):
            k = methods[j // 2]
            repair.SKIP_WITNESSED = bool(j % 2)
            r, z, _ = run5(scene, k)
            rows.append(dict(r, key=k, split=split, id=id, rep=rep, skip=int(j % 2)))
            if r["success"]:
                assert reason(evaluate5(scene, z, Counter())) == "ok"
    for key in methods:
        pair = [r for r in rows if r["key"] == key]
        assert len(set(r["success"] for r in pair)) == 1
        if pair[0]["success"]:
            assert np.ptp([r["lower"] for r in pair]) < 1e-8
    return id, rows


if __name__ == "__main__":
    init_models()
    bench.policy_net = action_model()
    jobs = dataset("test", 120) + dataset("ood", 48)
    np.random.default_rng(44).shuffle(jobs)
    raw = [r for a in batch("confirm", jobs, job5) for r in a]
    save5("confirm", raw)
    for tag in ["test", "ood"]:
        for k in ["R0", "Row", "Greedy", "L2", "Blind", "Policy"]:
            rr = [r for r in raw if r["split"] == tag and r["key"] == k]

            def avg(j, what):
                return np.mean([r[what] for r in rr if r["skip"] == j])

            print(
                tag,
                k,
                sum(r["success"] for r in rr) // 4,
                *[
                    round(avg(i, key), 3)
                    for key in ["ms", "queries", "verify_ms"]
                    for i in range(2)
                ]
            )
