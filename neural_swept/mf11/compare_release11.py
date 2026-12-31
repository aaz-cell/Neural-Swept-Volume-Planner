"""Compare a separate complete MF11 build to the recorded primary run.

Usage: with MF11_OUT pointing to the original, run this script ABSOLUTE_REPLICA_ROOT.
Never combine latencies from different runs and never count repeated UIDs as new tests.
"""

from collections import Counter
from pathlib import Path
import os
import json
import sys
from replica11 import table
import repeat11 as repeat
from protocol import OUT, write, dump, sha, atomic


def same_design(a, b, name):
    # Only CPU placement can change in the paired workload declaration.
    p = [t / name / "paired.json" for t in (a, b)]
    if not any(x.exists() for x in p):
        return None
    conf = [json.loads(x.read_text()) for x in p]
    old, new = [z.pop("cpu") for z in conf]
    if conf[0] != conf[1]:
        raise RuntimeError((name, "experiment protocol differs"))
    return dict(
        tag=name,
        pin=old,
        replica_pin=new,
        protocol=sha(p[0]),
        replica_protocol=sha(p[1]),
    )


def same_inputs(a, b):
    for rel in (
        "maps2/tasks.csv",
        "maps2/maps.csv",
        "junction/tasks.csv",
        "junction3/tasks.csv",
        "mf9_replay_manifest.csv",
        "city/tasks.csv",
        "transfer/manifest.csv",
        "exclusions_original.csv",
        "exclusions_sealed.csv",
        "exclusions_unseen.csv",
        "exclusions_maps2.csv",
        "closure.csv",
    ):
        aa = table(a / rel)
        bb = table(b / rel)
        keys = tuple(
            k
            for k in aa[0]
            if rel != "closure.csv"
            or k in ("uid", "book", "outcome", "initial_segments", "inputs")
        )

        def project(data):
            return Counter(tuple(x[k] for k in keys) for x in data)

        result = dict(
            file=rel,
            n=len(aa),
            same_records=int(project(aa) == project(bb)),
            raw=sha(a / rel),
            replica=sha(b / rel),
            keys=" ".join(keys),
        )
        if rel == "closure.csv":
            hashes = [
                {x["uid"]: x["hash"] for x in r if x.get("hash")} for r in (aa, bb)
            ]
            common = hashes[0].keys() & hashes[1].keys()
            result.update(
                positive_pairs=len(common),
                identical=sum(hashes[0][i] == hashes[1][i] for i in common),
            )
        yield result


def manifests(base):
    return {p.stem for p in (base / "dyadic_axial").glob("*.csv")}


def campaign(w, frozen_v5=False):
    w = w.resolve(strict=True)
    if OUT.resolve() == w or w.is_relative_to(OUT.resolve()):
        raise ValueError("refusing to compare within the same results tree")
    root = OUT / "replication" / "release"
    root.mkdir(exist_ok=True, parents=True)
    repeat.root = root
    repeat.verify(
        OUT, w, Path(os.getenv("MF11_MODEL", "models/mf11")), root / "inputs.csv"
    )
    records = list(same_inputs(OUT, w))
    write(root / "design.csv", records)
    if not all(x["same_records"] for x in records):
        raise RuntimeError("see design.csv for divergent tasks, evidence or labels")
    expected = manifests(OUT)
    if frozen_v5:
        # Frozen 11.97 job predates the optional seven-tag reference campaign.
        frozen = {row["tag"] for row in table(OUT / "replication/v97/book.csv")}
        if not frozen <= expected or len(frozen) != 112:
            raise ValueError("wrong original run for the 11.97 check")
        expected = frozen
    aliases = {}
    archived = manifests(w)
    if (
        frozen_v5
        and expected ^ archived == {"dual_pilot", "dual_dev"}
        and "dual_dev" in archived
    ):
        # The 11.97 driver used dual_dev for the same two-method pilot.
        # Compare the two workloads and later the actual (UID, method) keys.
        a = json.loads((OUT / "dual_pilot/config.json").read_text())
        b = json.loads((w / "dual_dev/config.json").read_text())
        cpus = a.pop("cpu"), b.pop("cpu")
        if a != b or a["split"] != "dev" or a["methods"] != ["fast_bridge", "fast_base"]:
            raise ValueError("incompatible dual pilot workloads")
        aliases["dual_pilot"] = "dual_dev"
        dump(root / "alias.json", dict(aliases=aliases, pins=cpus, config=a))
    elif expected != archived:
        raise RuntimeError(
            ("different coverage of integer audits", expected ^ manifests(w))
        )
    tags = sorted(expected)
    paired = [s for tag in tags if (s := same_design(OUT, w, tag))]
    write(root / "agreements.csv", paired)
    keys = tags + [
        "historic_6100",
        "eval_independent",
        "eval_shapes",
        "eval_test",
        "eval_confirm",
        "extra_confirm",
        "cross_original",
        "cross_unseen",
        "risk_original",
        "risk_challenge",
        "risk_holdout",
        "risk_transfer",
        "late_public",
        "late_test",
    ]
    repeat.check(w, sorted(set(keys)), replica_alias=aliases)
    results = repeat.summary(w)
    commands = w / "logs" / "commands.txt"
    times = [p for p in (w / "done").iterdir() if p.is_file()]
    write(
        root / "stages.csv",
        [dict(stage=p.name, done=p.read_text().strip()) for p in sorted(times)],
    )
    for source in (
        commands,
        w / "execution.json",
        w / "tables" / "book.json",
        w / "tables" / "resource.csv",
        w / "tables" / "leaderboard.csv",
    ):
        atomic(root / source.name, source.read_bytes())
    run = json.loads((w / "execution.json").read_text())
    paired_data = table(root / "paired.csv")
    summary = dict(
        pin=run["cpu_pin"],
        source=run["digest"],
        system=run["platform"],
        app_base=run["commit"],
        done=len(times),
        commands_sha=sha(commands),
        board=len(results),
        audit_groups=len(tags),
        workloads=len(paired),
        tags=len(set(keys)),
        rows=len(paired_data),
    )
    for name in [
        "n",
        "both",
        "gain",
        "loss",
        "timeout",
        "other",
        "comparable",
        "identical",
    ]:
        summary[name] = sum(int(row[name]) for row in paired_data)
    if summary["timeout"] + summary["other"] != summary["gain"] + summary["loss"]:
        raise AssertionError("paired counts")
    dump(root / "replica.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    if sys.argv[2:] not in ([], ["--v5"]):
        raise ValueError("optional argument: --v5")
    campaign(Path(sys.argv[1]), bool(sys.argv[2:]))
