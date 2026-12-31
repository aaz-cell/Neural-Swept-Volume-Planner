"""Compare two different builds and CPU pins without mixing their clocks."""

import numpy as np
from collections import Counter
from pathlib import Path
import hashlib, sys, subprocess, tempfile, json
from replica11 import table, verify
from protocol import OUT, write, atomic, dump, sha
from stats11 import metrics11
import os

root = OUT / "replication"


def text_section(lib):
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "machine"
        # Use objcopy's output argument to avoid rewriting any input binary.
        subprocess.run(
            [
                "objcopy",
                "--dump-section",
                ".text=" + str(output),
                str(lib),
                tmp + "/copy",
            ],
            check=True,
        )
        return sha(output)


def summary(w):
    rows = []
    for other in sorted(w.glob("*.so")):
        base = OUT / other.name
        if base.exists():
            a, b = map(text_section, (base, other))
            rows.append(dict(name=other.name, same=int(a == b), primary=a, replica=b))
    write(root / "binary.csv", rows)

    def board(o):
        return {
            (x["protocol"], x["method"]): x
            for x in table(o / "tables" / "leaderboard.csv")
        }

    x = board(OUT)
    y = board(w)
    assert x.keys() == y.keys()
    for_print = []
    for key, a in x.items():
        b = y[key]
        assert a["n"] == b["n"]

        def num(r, k):
            return float(r[k] or 0)

        r = dict(
            tag=key[0],
            method=key[1],
            n=int(a["n"]),
            ok=int(a["ok"]),
            ok_again=int(b["ok"]),
            rate_gap=(int(b["ok"]) - int(a["ok"])) / int(a["n"]),
            ms=num(a, "ms"),
            ms_again=num(b, "ms"),
            p95=num(a, "p95"),
            p95_again=num(b, "p95"),
            timeouts=num(a, "timeout"),
            timeouts_again=num(b, "timeout"),
        )
        for_print.append(r)
    write(root / "repeat.csv", for_print)
    return for_print


def check(w, tags, label="paired", replica_alias=None):
    allrows = []
    deltas = []
    for tag in tags:

        def index(base):
            tag_read = (replica_alias or {}).get(tag, tag) if base == w else tag
            a = table(base / (tag_read + ".csv"))
            vals = [r for r in a if r.get("front") != "endpoint"]
            axes = {(r["uid"], r["method"]): r for r in vals}
            assert len(axes) == len(vals)
            return axes

        x = index(OUT)
        y = index(w)
        assert x.keys() == y.keys(), (tag, len(x), len(y))
        for method in sorted({m for _, m in x}):
            pairs = [(r, y[k]) for k, r in x.items() if k[1] == method]
            tst = Counter()
            for r, u in pairs:
                pair = (int(r["success"]), int(u["success"]))
                tst[pair] += 1
                if pair == (1, 1) and r.get("coef_sha") and u.get("coef_sha"):
                    tst["comparable"] += 1
                    tst["identical"] += int(r["coef_sha"] == u["coef_sha"])
                if pair[0] != pair[1]:
                    k = (
                        "timeout"
                        if "timeout" in (r["reason"], u["reason"])
                        else "other"
                    )
                    tst[k] += 1
                    deltas.append(
                        dict(
                            tag=tag,
                            method=method,
                            uid=r["uid"],
                            primary=pair[0],
                            replica=pair[1],
                            reason=r["reason"],
                            reason_again=u["reason"],
                            ms=r["ms"],
                            ms_again=u["ms"],
                            kind=k,
                        )
                    )
            allrows.append(
                dict(
                    tag=tag,
                    method=method,
                    n=len(pairs),
                    primary=tst[1, 1] + tst[1, 0],
                    replica=tst[1, 1] + tst[0, 1],
                    gain=tst[0, 1],
                    loss=tst[1, 0],
                    both=tst[1, 1],
                    timeout=tst["timeout"],
                    other=tst["other"],
                    comparable=tst["comparable"],
                    identical=tst["identical"],
                )
            )
    write(root / (label + ".csv"), allrows)
    write(root / (label + "_changes.csv"), deltas)
    print(
        "comparisons",
        len(allrows),
        "instances",
        sum(a["n"] for a in allrows),
        "changes",
        Counter(x["kind"] for x in deltas),
        "hashes",
        sum(a["identical"] for a in allrows),
        sum(a["comparable"] for a in allrows),
    )


def main(w):
    root.mkdir(exist_ok=True)
    verify(OUT, w, Path(os.getenv("MF11_MODEL", "models/mf11")), root / "inputs.csv")
    summary(w)
    commands = w / "logs" / "commands.txt"
    times = [r.name for r in (w / "done").iterdir() if r.is_file()]
    write(
        root / "stages.csv",
        [
            dict(stage=name, done=(w / "done" / name).read_text().strip())
            for name in sorted(times)
        ],
    )
    files = [
        commands,
        w / "tables" / "leaderboard.csv",
        w / "tables" / "release_costs.csv",
    ]
    for p in files:
        atomic(root / p.name, p.read_bytes())
    for tag in (
        "parity_original",
        "parity_sealed",
        "allroute_original",
        "allroute_sealed",
        "eval_independent",
        "sealed_window",
        "sealed_route",
    ):
        atomic(
            root / "paired_reports" / (tag + ".csv"),
            (w / "tables" / tag / "paired.csv").read_bytes(),
        )
    run = json.loads((w / "execution.json").read_text())
    summary_note = dict(
        pin=run["cpu_pin"],
        source=run["digest"],
        system=run["platform"],
        note="Temporary tree extracted from the application git archive. Execution metadata from early code inherited an unrelated ancestor Git root; exclude its branch and commit from evidence.",
        done=len(times),
        commands_sha=sha(commands),
        app_base="63ebcda36228725306bb231262240eb5c8279f5e",
    )
    dump(root / "replica.json", summary_note)
    check(
        w,
        """eval_independent eval_shapes eval_test eval_confirm extra_confirm cross_original cross_unseen
     route_original route_front flow_public route_recovery joint_original joint_unseen risk_original risk_challenge late_public late_test cert_original
     memo_original clock_original clock_unseen clock_ros2 parity_original parity_sealed sealed_window sealed_route
     allroute_original allroute_sealed""".split(),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
