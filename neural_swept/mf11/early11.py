"""Replay pre-selection ablations, including the failed variants."""

from run11 import *
from synthetic11 import run as synthetic


def early():
    specs = json.loads(Path(__file__).with_suffix(".json").read_text())
    for tag, w in specs.items():
        args = tag, w["methods"], w["split"]
        if "count" in w:
            synthetic(*args, w["count"], **w["arguments"])
        else:
            public(*args, **w["arguments"])


if __name__ == "__main__":
    early()
