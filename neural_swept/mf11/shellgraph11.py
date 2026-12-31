"""Exact per-turn work sharing, complete planner. All times include setup."""

from pathlib import Path
import sys, json
from activegraph11 import policy, run
from guard11 import solve
from shell11 import shell

S = json.loads(Path(__file__).with_suffix(".json").read_text())


def choose(arm, usage):
    return policy(arm, usage, options={"shell": shell})


def attempt(g, task, name, method, cap):
    return solve(g, task, name, method, cap, selector=choose)


if __name__ == "__main__":
    for op in sys.argv[1:]:
        run(op, "shellgraph", S, attempt, same_pairs=S["hypotheses"][:2])
