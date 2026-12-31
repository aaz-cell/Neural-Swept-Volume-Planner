"""Cross the optimizer contact filter with the combined independent verifier."""

from pathlib import Path
import sys, json
import numpy as np
from subcover11 import backend
from oneclock11 import execute
from joint_trial11 import compare
from subcover_trial11 import accounting
from protocol import OUT, group, write, read

P = json.loads(Path(__file__).with_suffix(".json").read_text())


def attempt(g, sc, name, k, cap):
    proposal = k.removesuffix("_joint")
    return execute(
        g,
        sc,
        name,
        proposal,
        cap,
        backend=backend,
        verification="joint" if k != proposal else "chords",
    )


def effect(tag):
    """Additive paired effect. Bootstrap whole bitmaps including all their rows."""
    rows = read(OUT / (tag + ".csv"))
    directory = OUT / "tables" / tag
    checks = read(directory / "separate_veto.csv")
    if any(r["verified"] != "ok" for r in checks):
        raise ValueError("inconsistent extra replay")
    keys = P["primary_metrics"]
    estimates = []
    trials = []
    for (uid,), part in group(rows, "uid").items():
        r = {s["method"]: s for s in part}
        if sorted(r) != sorted(P["methods"]) or len(part) != 4:
            raise ValueError("incomplete")
        grid = part[0]["dataset"] + "/" + part[0]["map"]
        for v in r.values():
            v["inclusive"] = float(v["ms"]) + float(v["audit_ms"])
        trials.append(
            dict(
                uid=uid,
                grid=grid,
                **{
                    k: sum(
                        sign * float(r[m][k])
                        for m, sign in zip(P["methods"], (1, -1, -1, 1))
                    )
                    for k in keys
                }
            )
        )
    bymap = group(trials, "grid")
    clusters = sorted(bymap)
    size = np.array([len(bymap[t]) for t in clusters])
    means = np.array([[sum(x[k] for x in bymap[t]) for k in keys] for t in clusters])
    seeds = np.random.default_rng(P["seed"])
    # Independent maps, not estimates or trials, are resampled.
    weights = seeds.multinomial(len(size), np.ones(len(size)) / len(size), size=10000)
    raw = weights @ means / (weights @ size)[:, None]
    for i, k in enumerate(keys):
        lo, hi = np.quantile(raw[:, i], [0.025, 0.975])
        estimates.append(
            dict(
                metric=k,
                n=size.sum(),
                maps=len(size),
                mean=means[:, i].sum() / size.sum(),
                lower=lo,
                upper=hi,
            )
        )
    write(directory / "interaction.csv", estimates)
    write(directory / "interaction_rows.csv", trials)
    for k in read(directory / "identity.csv"):
        if int(k["common"]) != int(k["same"]) or int(k.get("unexpected") or 0):
            raise ValueError(("check trajectory differences", k))
    counts = group(rows, "method")
    for m in ["directional", "directional_joint"]:
        total = sum(int(r.get("tested") or 0) for r in counts[m,])
        skips = sum(int(r.get("skipped") or 0) for r in counts[m,])
        if not 0 < skips <= total:
            raise ValueError("counter missing")
    if tag == "factor_dev":
        effects = [
            r
            for r in read(directory / "map_signs.csv")
            if r["ref"] == "gate" and r["method"] == "directional_joint"
        ]
        if (
            len(effects) != 1
            or float(effects[0]["time_reduction"]) < 0.10
            or float(effects[0]["query_reduction"]) < 0.15
        ):
            raise ValueError("pilot effect too small for full measurement")
    print(estimates)


def tests():
    from entry11 import World, footprint
    from unittest.mock import patch

    a = np.zeros((14, 18), bool)
    a[7, 8] = True
    body = footprint([[-0.28, -0.22], [0.28, -0.22], [0.28, 0.22], [-0.28, 0.22]])
    q = np.linspace([4.5, 7.24, 0.0], [12.5, 7.24, 0.0], 9)
    t = np.full(8, 2.6)
    saved = []
    for discs in (False, True):
        world = World(a, 1.0, cylinders=discs)
        reference = None

        def propose(strategy="directional", review="joint"):
            result = world.repair(
                body, q, t, strategy=strategy, review=review, cap_ms=500.0
            )
            saved.append(dict(cylinder=discs, proposal=strategy, **result.stats))
            return result

        for strategy in ("gate", "directional"):
            for review in ("chords", "joint"):
                res = propose(strategy, review)
                b = res.plan
                if b is None:
                    raise ValueError(res.stats)
                k = b.coefficients.tobytes() + b.durations.tobytes()
                if reference is not None and reference != k:
                    raise ValueError("changed response")
                reference = k
                if strategy == "directional" and not res.stats["tested"]:
                    raise ValueError("missing counter")
        with patch("jointcover11.combined", return_value=("unresolved", {})):
            res = propose()
            if res.plan is not None or res.stats["reason"] != "veto_unresolved":
                raise ValueError("veto")
        with patch("oneclock11.ms", return_value=502.0):
            res = propose()
            if res.plan is not None or res.stats["reason"] != "timeout":
                raise ValueError("too late")
    write(OUT / "factor_tests.csv", saved)
    print(
        "Two obstacle representations, unchanged coefficient arrays, unresolved and late refusals"
    )


if __name__ == "__main__":
    for key in sys.argv[1:]:
        if key == "test":
            tests()
        elif key == "dev" or (OUT / "tables/factor_dev/interaction.csv").exists():
            if key != "dev":
                effect("factor_dev")
            tag = "factor_" + key
            compare(tag, key, P, P["sizes"][key], run=attempt)
            original = OUT / "tables" / tag / "counters.csv"
            (original.parent / "veto.csv").write_bytes(original.read_bytes())
            accounting(tag)
            effect(tag)
        else:
            raise ValueError("run factor11.py test dev first")
