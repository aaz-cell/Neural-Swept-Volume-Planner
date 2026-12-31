"""All selected even-5 pairs, same geometry definition, disjoint queries."""

import json
from pathlib import Path
from even4 import Campaign, CURRENT, stream as walk, freeze
from protocol import OUT

config = Path(__file__).with_suffix(".json")
plan = Campaign(
    OUT / "even5",
    config,
    json.loads(config.read_text()),
    (*CURRENT.previous, "even4"),
    "e5",
)
for k in ("nfiles", "bay11", "bodies", "cell_m", "rows"):
    assert CURRENT.design[k] == plan.design[k]


def stream():
    yield from walk(plan)


if __name__ == "__main__":
    # Check compatibility of the unmodified original data before preparing new ones.
    freeze()
    freeze(plan)
    print(
        "even-5 archived inputs", sum(len(part) for _, _, part in stream()), flush=True
    )
