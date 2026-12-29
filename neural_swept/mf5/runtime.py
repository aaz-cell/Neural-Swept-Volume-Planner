"""Offline simulation interface. Rejected coefficients are not returned."""

import bench, repair
from bench import *


class LocalRepair:
    def __init__(self):
        init_models()
        bench.policy_net = action_model()
        for n in names:
            world(n)

    def solve(self, scene, method="Policy", budget_ms=35, accelerate=True):
        if method not in METHODS:
            raise ValueError(method)
        name, q, t, o = scene
        if (
            name not in names
            or len(t) < 2
            or q.shape != (len(t) + 1, 3)
            or o.shape != (len(o), 2)
            or not len(o)
        ):
            raise ValueError("invalid scene")
        if not all(np.isfinite(x).all() for x in [q, t, o]) or not (t > 0).all():
            raise ValueError("invalid data")
        # This process-local flag is scoped to the synchronous call (one worker per process).
        prior = repair.SKIP_WITNESSED
        try:
            repair.SKIP_WITNESSED = accelerate
            start = clock()
            r, z, _ = run5(scene, method, budget_ms)
            r["ms"] = 1000 * (clock() - start)
            if r["ms"] > budget_ms:
                r.update(success=0, reason="timeout")
            if r["success"] and (
                r["lower"] < 0.09 or r["dynamic"] > 1.000001 or r["join"] >= 1e-7
            ):
                raise RuntimeError("invalid gate receipt")
            return r, z if r["success"] else None
        finally:
            repair.SKIP_WITNESSED = prior


def deadline(job):
    id, split, i = job
    scene, _ = make5(split, i + 7000)
    rows = []
    for key in np.random.default_rng(i).permutation(
        ["Policy", "R0", "Row", "L2", "L9", "Greedy"]
    ):
        r, z = runtime.solve(scene, str(key), 35)
        assert (z is not None) == bool(r["success"])
        rows.append(dict(id=id, key=str(key), **r))
    return id, rows


if __name__ == "__main__":
    runtime = LocalRepair()
    save5(
        "deadline",
        [
            r
            for group in batch(
                "deadline", dataset("test", 120) + dataset("ood", 48), deadline
            )
            for r in group
        ],
    )
