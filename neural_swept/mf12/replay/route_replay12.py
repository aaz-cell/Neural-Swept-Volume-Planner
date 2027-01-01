"""Replay only the frozen MF11 bucket arm. Full routes are not repair windows."""

import argparse
import os

from replay12 import OUT, read
from protocol import sha
from wave11 import SPEC, evaluate, audit_route
from route_clock11 import cases
from paired11 import compare


def checked_routes(split):
    expected = {
        x["uid"]: x for x in read(OUT / "frozen.csv")
        if split == "original" or x["dev"] == "1"
    }
    for i, g, rows in cases(split):
        for m, task in rows:
            ref = expected.pop(m["uid"])
            if (int(ref["id"]) != task[0] or m["name"] != ref["name"]
                    or m["front"] != ref["front"] or str(m["src"]) != ref["src"]
                    or str(m["dst"]) != ref["dst"]):
                raise ValueError(f"route mismatch for {m['uid']}")
        yield i, g, rows
    if expected:
        raise ValueError(f"{len(expected)} missing raw requests")


def run(split):
    if len(os.sched_getaffinity(0)) != 1 or os.getenv("FULL_AUDIT") != "hull":
        raise RuntimeError("requires one core and the original full hull audit")
    tag = "bucket_" + split
    stamp = dict(spec=SPEC, inputs=sha(OUT / "locked_inputs.json"),
                 frozen=sha(OUT / "frozen.csv"), axial=sha(OUT / "axial11.so"))
    compare(tag, split, True, ["bucket"], SPEC["budget_ms"], SPEC["seed"],
            evaluate, audit_route, stamp=stamp, source=lambda: checked_routes(split))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("split", choices=["original", "dev"])
    run(cli.parse_args().split)
