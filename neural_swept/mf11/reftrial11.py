"""Frozen external comparisons after tuning only on the registered diagnostic split."""

from reference11 import SPEC, startup, measure, paired11, report, recheck
from pathlib import Path
import sys, json
from protocol import OUT, write, read, dump, group
import numpy as np
import itertools

PLAN = json.loads(Path(__file__).with_suffix(".json").read_text())


def run(split):
    spec = dict(methods=PLAN["methods"], choices=SPEC, decision=PLAN["decision"])
    if split == "original":
        n = 3050
    elif split == "even4":
        from even4 import root, design

        n = sum(r["front"] == "repair" for r in read(root / "tasks.csv"))
        spec["scale_design"] = design
    else:
        raise ValueError("invalid partition")
    methods = PLAN["methods"]
    startup(methods)
    name = "reference_" + split
    paired11.compare(
        name,
        split,
        False,
        methods,
        PLAN["deadline"],
        PLAN["seed"],
        measure,
        recheck,
        stamp=spec,
        population=n,
    )
    analyse(name)
    if split == "original":
        omit = {
            r["uid"]
            for r in read(OUT / "frozen.csv")
            if r["dev"] == "1" and r["front"] == "repair"
        }
        rows = [r for r in read(OUT / (name + ".csv")) if r["uid"] not in omit]
        assert len(omit) == 327 and len(rows) == (3050 - 327) * len(methods)
        write(OUT / "reference_nondev.csv", rows)
        analyse("reference_nondev")


def analyse(name):
    report(name, PLAN["comparisons"])
    data = read(OUT / (name + ".csv"))
    out = []
    for (uid,), arms in group(data, "uid").items():
        chosen = {v["method"]: v for v in arms}
        assert len(arms) == len(chosen) and set(chosen) == set(PLAN["methods"])
        bits = {k: int(v["success"]) for k, v in chosen.items()}
        out.append(
            dict(
                uid=uid,
                map=arms[0]["map"],
                dataset=arms[0]["dataset"],
                name=arms[0]["name"],
                **bits,
                stochastic_mean=np.mean(
                    [bits[k] for k in ("draw", "draw_1", "draw_2")]
                ),
                fixed_union=max(v for k, v in bits.items() if k != "gate"),
                extra_wide=int(bits["wide"] and not bits["base"]),
                lost_wide=int(bits["base"] and not bits["wide"]),
                extra_stomp=int(bits["draw"] and not bits["base"]),
                lost_stomp=int(bits["base"] and not bits["draw"])
            )
        )
    write(OUT / "tables" / name / "coverage.csv", out)
    print(
        name,
        "count",
        len(out),
        "union",
        sum(v["fixed_union"] for v in out),
        "wins",
        sum(v["extra_wide"] for v in out),
        "losses",
        sum(v["lost_wide"] for v in out),
        flush=True,
    )


if __name__ == "__main__":
    for part in sys.argv[1:]:
        run(part)
