"""Instrumentation-only measurements. Do not merge with budget timing."""

from protocol import *
from repair11 import *
from decision11 import execute
import cProfile, pstats


def main():
    cpu = pin()
    cases = []
    # Retain every task in the fixed diagnostic split, including endpoints.
    ids = {
        r["uid"]
        for r in read(OUT / "frozen.csv")
        if r["front"] == "repair" and r["dev"] == "1"
    }
    for job in old.spec():
        if job[0] == "barn" and job[1] % 5 != 2:
            continue
        g, records = load(job)
        cases.append((g, [sc for m, sc in records if key(m) in ids]))
    assert sum(len(v) for g, v in cases) == 327
    for policy in ["fast_base", "fast_bridge", "net1101"]:

        def run(g, sc):
            if policy == "net1101":
                return execute(g, sc, policy, cap=np.inf)
            return repair(g, sc, cfg(policy, cap=np.inf))

        g, part = cases[0]
        for sc in part:
            run(g, sc)
        cp = cProfile.Profile()
        for g, part in cases:
            for sc in part:
                cp.runcall(run, g, sc)
        stat = pstats.Stats(cp)
        rows = []
        for (file, line, fn), (cc, n, total, cum, _) in stat.stats.items():
            rows.append(
                dict(
                    file=Path(file).name,
                    line=line,
                    fn=fn,
                    calls=n,
                    seconds=total,
                    cumulative=cum,
                )
            )
        print(policy, cpu, stat.total_tt)
        for r in sorted(rows, key=lambda v: -v["seconds"])[:10]:
            print(r["fn"], r["calls"], round(r["seconds"] * 1e3, 2))
        write(
            OUT / "profile" / (policy + ".csv"),
            sorted(rows, key=lambda v: -v["cumulative"]),
        )


if __name__ == "__main__":
    main()
