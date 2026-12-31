"""Post hoc ceiling for a *single* choice of solver.

Freeze labels using the original order and costs. Separately rescore without
replacing a single one of them on any supplied remeasurement. Prevents a
common conflation of lucky clock noise with an attainable algorithmic gain.
"""

from pathlib import Path
from collections import Counter
import hashlib, json, sys
import numpy as np
from protocol import read, write, OUT, sha
from adviser11 import sources, solve, ARMS, PLAN

spec = json.loads(Path(__file__).with_suffix(".json").read_text())
path = OUT / "tables" / "transport"
ref = PLAN["thresholds"]


def compress(rows):
    """Digest every ordered choice and its target including failures."""
    return hashlib.sha256(
        json.dumps(rows, ensure_ascii=True, separators=(",", ":")).encode()
    ).hexdigest()


def check_inputs(root, tag):
    settings = json.loads((root / tag / "paired.json").read_text())
    cpu = settings.pop("cpu")
    if settings["cap"] != spec["budget"] or settings["methods"] != ARMS:
        raise ValueError("configuration")
    u, d = sources(root, tag, PLAN["splits"][tag.split("_", 1)[1]])
    if not all((d[key] == d[key][:, :1]).all() for key in ("map", "name")):
        raise ValueError("inconsistent within-UID map or body")
    return cpu, settings, u, d


def validation_samples(primary, replicas):
    cores, extra = [], []
    chip, settings, u, d = primary
    for trial in replicas:
        c, config, v, values = trial
        if (
            settings != config
            or v != u
            or not all(np.array_equal(values[k], d[k]) for k in ("map", "name"))
        ):
            raise ValueError("wrong task alignment")
        if c in [chip] + cores:
            raise ValueError("not a distinct timed repeat")
        cores.append(c)
        extra.append(values)
    return [(chip, d)] + list(zip(cores, extra))


def freeze(path=path, eligible=ARMS):
    cols = np.array([ARMS.index(k) for k in eligible], int)
    if not set(spec["controls"]).issubset(eligible) or len(cols) != len(set(cols)):
        raise ValueError("missing reference or repeated arm")
    labels = []
    rows = []
    for tag in spec["required"]:
        cpu, settings, u, d = check_inputs(OUT, tag)
        y = d["ok"]
        n = len(u)
        index = np.arange(n)
        for baseline in spec["controls"]:
            b = ARMS.index(baseline)
            first = int(y[:, b].sum())
            goals = dict(
                union=int(y[:, cols].max(1).sum()),
                equal=first,
                ni=first - int(n * ref["noninferiority"]),
            )
            for price in spec["prices"]:
                for level in spec["rules"]:
                    chosen = cols[solve(y[:, cols], d[price][:, cols], goals[level])]
                    group = [(uid, ARMS[k]) for uid, k in zip(u, chosen)]
                    stamp = compress(group)
                    for uid, method in group:
                        labels.append(
                            dict(
                                tag=tag,
                                ref=baseline,
                                price=price,
                                goal=level,
                                uid=uid,
                                pick=method,
                            )
                        )
                    rows.append(
                        dict(
                            tag=tag,
                            ref=baseline,
                            goal=level,
                            price=price,
                            threshold=goals[level],
                            passed=int(y[index, chosen].sum()),
                            n=n,
                            cpu=cpu,
                            digest=stamp,
                        )
                    )
    path.mkdir(exist_ok=True, parents=True)
    for name, data in [("labels", labels), ("freeze", rows)]:
        output = path / (name + ".csv")
        if output.exists():
            expected = [{k: str(v) for k, v in record.items()} for record in data]
            if read(output) != expected:
                raise ValueError("freeze lock differs")
        else:
            write(output, data)
        print(name, len(data), sha(output), flush=True)


def bootstrap(mask, seed):
    labels, group = np.unique(mask, return_inverse=True)
    sizes = np.bincount(group)
    rng = np.random.default_rng(seed)
    ids = rng.multinomial(
        len(labels), [1 / len(labels)] * len(labels), size=spec["tests"]
    )
    G = ids.astype(np.float64)
    count = G @ sizes

    def totals(x):
        return G @ np.bincount(group, weights=x)

    def estimate(effect, first, second):
        if effect == "gain":
            delta = first - second
            mean = delta.mean()
            a = totals(delta) / count
        else:
            mean = 1 - first.sum() / second.sum()
            q = totals(second)
            if np.any(q == 0):
                raise ValueError("no work in re-sample")
            a = 1 - totals(first) / q
        lo, hi = np.percentile(a, [2.5, 97.5])
        return {effect: mean, effect + "_lo": lo, effect + "_hi": hi}

    return estimate


def determine(tag, trials, choices, eligible=ARMS):
    u = trials[0][2]
    runs = validation_samples(trials[0], trials[1:])
    n = len(u)
    ix = np.arange(n)
    durations = bootstrap(runs[0][1]["map"][:, 0], spec["seed"])
    rows = []
    for base in spec["controls"]:
        b = ARMS.index(base)
        for level in spec["rules"]:
            for price in spec["prices"]:
                group = choices[tag, base, level, price]
                if list(group) != u:
                    raise ValueError("order differs")
                if not set(group.values()) <= set(eligible):
                    raise ValueError("ineligible method")
                chosen = np.array([ARMS.index(k) for k in group.values()])
                digest = compress(list(group.items()))
                for j, (cpu, v) in enumerate(runs):
                    yes, other = v["ok"][ix, chosen], v["ok"][:, b]
                    record = dict(
                        tag=tag,
                        ref=base,
                        goal=level,
                        price=price,
                        clock=cpu,
                        source=int(j == 0),
                        n=n,
                        ok=int(yes.sum()),
                        baseline=int(other.sum()),
                        wins=int((yes > other).sum()),
                        losses=int((yes < other).sum()),
                        digest=digest,
                    )
                    record.update(durations("gain", yes, other))
                    for cost in spec["prices"]:
                        a, r = v[cost][ix, chosen], v[cost][:, b]
                        record[cost] = a.mean()
                        record["ref_" + cost] = r.mean()
                        record.update(durations("drop_" + cost, a, r))
                        target = ref["time" if cost == "ms" else cost]
                        record["spare_" + cost] = (1 - target) * r.mean() - a.mean()
                    rows.append(record)
    # Even without any success criterion or classification cost, one method
    # must be selected for each UID in all replicates. The sum of the row-wise
    # minima of the mean costs is the exact optimum for that relaxed objective.
    floors = []
    for price in spec["prices"]:
        values = np.array([d[price] for _, d in runs])
        subset = values[:, :, [ARMS.index(k) for k in eligible]]
        relaxed = subset.mean(axis=0).min(axis=1).mean()
        lucky = subset.min(axis=2).mean()
        for base in spec["controls"]:
            b = ARMS.index(base)
            cost = values[:, :, b].mean()
            floors.append(
                dict(
                    tag=tag,
                    price=price,
                    n=n,
                    ref=base,
                    repeats=len(runs),
                    value=cost,
                    lower=relaxed,
                    lucky=lucky,
                    ceiling=1 - relaxed / cost,
                    per_clock_ceiling=1 - lucky / cost,
                )
            )
    return rows, floors


def score(folders, path=path, eligible=ARMS):
    locked = read(path / "labels.csv")
    groups = {}
    for r in locked:
        group = groups.setdefault(
            tuple(r[k] for k in ("tag", "ref", "goal", "price")), {}
        )
        if r["uid"] in group:
            raise ValueError("duplicate")
        group[r["uid"]] = r["pick"]
    seen = set()
    for r in read(path / "freeze.csv"):
        key = tuple(r[k] for k in ("tag", "ref", "goal", "price"))
        if r["digest"] != compress(list(groups[key].items())) or key in seen:
            raise ValueError("choice modified")
        seen.add(key)
    if seen != groups.keys():
        raise ValueError("incomplete")
    allrows = []
    allbounds = []
    for tag in spec["required"]:
        runs = [check_inputs(f, tag) for f in [OUT] + folders]
        choices, floors = determine(tag, runs, groups, eligible)
        allrows += choices
        allbounds += floors
    sub = path / ("repeat" + str(len(folders)))
    sub.mkdir(exist_ok=True, parents=True)
    write(sub / "rescore.csv", allrows)
    write(sub / "floor.csv", allbounds)
    print(
        len(allrows),
        "rescores",
        len(allbounds),
        "unconditional lower bounds",
        flush=True,
    )


if __name__ == "__main__":
    variants = {"path": path, "eligible": ARMS}
    cmds = sys.argv[1:]
    if cmds[:1] == ["--common"]:
        common = json.loads(
            Path(__file__).with_name("portfolio_limits11.json").read_text()
        )
        variants = {
            "path": OUT / "tables" / "common_transport",
            "eligible": common["eligible"],
        }
        cmds = cmds[1:]
    if cmds == ["freeze"]:
        freeze(**variants)
    elif cmds[:1] == ["rescore"]:
        score([Path(v).resolve(strict=True) for v in cmds[1:]], **variants)
    else:
        raise SystemExit(
            "[--common] freeze | rescore [alternate result directories...]"
        )
