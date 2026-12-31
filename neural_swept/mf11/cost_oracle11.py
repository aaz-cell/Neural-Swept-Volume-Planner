"""No online policy here. Measure which work an omniscient rejection could avoid."""

from exchange11 import *
from solid_data11 import samples


class Observer:
    def __init__(self):
        self.record = {}

    def consider(self, j, w, evidence, st, start, s):
        if j in (1, 2, 4, 6):
            self.record[f"t{j}"] = ms(start)
            self.record[f"q{j}"] = s.counts()["pairs"]
        return False


def oracle():
    pin()
    obs = []
    examples = list(samples("oracle", 900))
    for i, (g, m, sc) in enumerate(examples):
        r, _ = plan(g, sc, cfg("fast_bridge", cap=np.inf), decide=Observer())
        obs.append(dict(uid=m["uid"], dataset=m["dataset"], map=m["map"], **r))
        if i % 100 == 0:
            print(i, flush=True)
    write(OUT / "rejection_oracle.csv", obs)
    out = []
    for i in [1, 2, 4, 6]:
        bad = [r for r in obs if f"t{i}" in r and not r["success"]]
        need = [r for r in obs if f"t{i}" in r and r["success"]]
        save = sum(r["ms"] - r[f"t{i}"] for r in bad)
        saved = sum(r["queries"] - r[f"q{i}"] for r in bad)
        out.append(
            dict(
                j=i,
                failed=len(bad),
                needed=len(need),
                success=sum(r["success"] for r in obs),
                n=len(obs),
                frac_time=save / sum(r["ms"] for r in obs),
                frac_total=save / sum(r["ms"] + r["audit_ms"] for r in obs),
                frac_queries=saved / sum(r["queries"] for r in obs),
                ms=save / len(obs),
                value_per_invocation=save / max(1, len(bad) + len(need)),
            )
        )
        print(out[-1])
    write(OUT / "progress/rejection_oracle.csv", out)


if __name__ == "__main__":
    oracle()
