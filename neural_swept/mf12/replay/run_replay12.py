"""Fixed MF11 original single-arm replay on its unchanged original repair windows."""

import argparse
import json
import os
from pathlib import Path

from replay12 import OUT, attempt, cases, control
from joint_trial11 import startup, paired11
from protocol import sha


def run(split, solver):
    tag = solver + "_" + split
    methods = [solver]
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Run under taskset with a single CPU")
    startup([solver.removesuffix("_joint")])
    stamp = dict(
        inputs=sha(OUT / "locked_inputs.json"),
        previous=sha(OUT / "frozen.json"),
        replay=sha(Path(__file__).with_name("replay12.py")),
        original_spec=json.loads(Path("results/mf11/jointcover_original/paired.json").read_text()),
        FULL_AUDIT=os.environ["FULL_AUDIT"],
        MF11_TUBE=os.environ["MF11_TUBE"],
    )
    paired11.compare(tag, split, False, methods, 35., 121120, attempt, control,
                     stamp=stamp, source=lambda: cases(split))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("split", choices=["original", "dev"])
    cli.add_argument("--solver", choices=["base_joint", "gate_joint"], default="gate_joint")
    args = cli.parse_args()
    run(args.split, args.solver)
