"""Check the separately regenerated study and report clock-sensitive differences."""

import json, sys, os
from pathlib import Path
from compare_release11 import same_design, manifests
from replica11 import table, verify
import repeat11 as rep
from reference_report11 import TAGS
from protocol import OUT, sha, write, dump, atomic


def compare(w, mode="references"):
    if mode not in {
        "references",
        "capacity",
        "subcover",
        "jointcover",
        "lasers",
        "rooms",
        "handoff",
        "reserve",
        "order",
        "bins",
    }:
        raise ValueError(
            "expected references, capacity, subcover, jointcover, lasers, rooms, handoff, reserve, order or bins"
        )
    if not w.is_dir() or w.is_relative_to(OUT.resolve()):
        raise ValueError("supply a separate reproduction folder")
    root = OUT / "replication" / mode
    root.mkdir(parents=True, exist_ok=True)
    rep.root = root
    verify(OUT, w, Path(os.getenv("MF11_MODEL", "models/mf11")), root / "inputs.csv")
    tags = sorted(TAGS + ["uniform_boxes"])
    if mode == "capacity":
        tags += ["capacity_original", "capacity_even4"]
    if mode == "bins":
        tags = ["bins_window"]
    if mode == "order":
        tags = ["ordering_fine", "ordering_stress"] + [
            "order2_" + n
            for n in ("fine", "stress", "ros2", "bonn", "laserhold", "ipa")
        ]
    if mode == "reserve":
        tags = ["reserve_dev", "reserve_original", "reserve_even5"]
    if mode == "handoff":
        tags = ["referral_dev", "referral_original", "referral_even4"]
    if mode == "subcover":
        tags = ["subcover_dev", "subcover_original", "subcover_even4"]
    if mode == "jointcover":
        tags = [
            "jointcover_dev",
            "jointcover_original",
            "jointcover_even4",
            "jointcover_ros2",
        ]
    if mode == "lasers":
        tags = [
            "factor_dev",
            "factor_original",
            "factor_even4",
            "bonn_window",
            "bonn_route",
            "bonn_extra_window",
            "laserhold_window",
            "laserhold_route",
            "laserextra_window",
        ]
        tags += [
            key + "_" + area + "_route"
            for key in (
                "pages",
                "bands",
                "cornerlinks",
                "pull",
                "phase",
                "guard",
                "angular",
            )
            for area in ("ros2", "bonn")
        ]
    if mode == "rooms":
        tags = ["ipa_window", "ipa_route", "shellgraph_ipa_route"]
    if mode == "lasers" and (w / "shellgraph_laserhold_route.csv").is_file():
        tags += [
            m + "_" + s + "_route"
            for m in ("activegraph", "shellgraph")
            for s in ("ros2", "bonn", "laserhold")
        ]
    if not set(tags) <= manifests(w):
        raise ValueError(("missing", set(tags) - manifests(w)))
    labels = []
    registered = [
        "maps2/maps.csv",
        "maps2/tasks.csv",
        "junction/tasks.csv",
        "junction3/tasks.csv",
        "even4/tasks.csv",
    ]
    if mode == "bins":
        registered = ["ipa/tasks.csv", "bins/tasks.csv", "bins/grids.csv"]
        if sha(w / "bins" / "lock.json") != sha(OUT / "bins" / "lock.json"):
            raise ValueError("new endpoint split mismatch")
    if mode == "order":
        registered = [
            "bonn/tasks.csv",
            "laserhold/tasks.csv",
            "ipa/tasks.csv",
            "ipa/grids.csv",
        ]
        for name in ("bonn", "laserhold", "ipa"):
            if sha(w / name / "lock.json") != sha(OUT / name / "lock.json"):
                raise ValueError(("source mismatch", name))
    if mode == "reserve":
        registered += ["even5/tasks.csv"]
        if sha(OUT / "even5/lock.json") != sha(w / "even5/lock.json"):
            raise ValueError("fifth query digest differs")
        for tag in tags:

            def margins(base):
                rec = {
                    (r["uid"], a): {k: v for k, v in r.items() if k != "arms"}
                    for r in table(base / "portable" / tag / "checks.csv")
                    for a in r["arms"].split(",")
                }
                expected = {
                    (r["uid"], r["method"]): r["coef_sha"]
                    for r in table(base / (tag + ".csv"))
                    if int(r["success"])
                }
                if expected != {k: r["sha"] for k, r in rec.items()}:
                    raise ValueError("supplementary audit missing")
                return rec

            a, b = margins(OUT), margins(w)
            common = a.keys() & b.keys()
            if not common or any(a[k] != b[k] for k in common):
                raise ValueError(("additional clearance mismatch", tag))
            dump(
                root / (tag + "_comparison.json"),
                dict(original=len(a), replicated=len(b), same=len(common)),
            )
    if mode == "lasers":
        registered += ["bonn/tasks.csv", "laserhold/tasks.csv"]
        for cohort in ("bonn", "laserhold"):
            rel = Path(cohort) / "lock.json"
            if sha(w / rel) != sha(OUT / rel):
                raise ValueError(("laser manifest mismatch", rel))
    if mode == "rooms":
        registered = [
            "ipa/tasks.csv",
            "ipa/grids.csv",
            "ipa/geometry_tests.csv",
            "ipa/outer_tests.csv",
        ]
        rel = Path("ipa/lock.json")
        if sha(w / rel) != sha(OUT / rel):
            raise ValueError(("room manifest mismatch", rel))
    for path in registered:
        left, right = OUT / path, w / path
        if table(left) != table(right):
            raise ValueError(("inconsistent task manifests", path))
        labels.append(
            dict(
                file=path, size=len(table(left)), primary=sha(left), replica=sha(right)
            )
        )
    write(root / "design.csv", labels)
    agreements = [same_design(OUT, w, k) for k in tags]
    if not all(agreements):
        raise ValueError("a missing paired protocol")
    write(root / "agreements.csv", agreements)
    rep.check(w, tags)
    # The nondev rows are a subset of original and must not count twice.
    if mode in ("references", "capacity"):
        rep.check(w, ["reference_nondev"], "nondev")
    rows = table(root / "paired.csv")
    binary = []
    for f in sorted(w.glob("*.so")):
        if not (OUT / f.name).exists():
            continue
        left, right = rep.text_section(OUT / f.name), rep.text_section(f)
        binary.append(
            dict(file=f.name, primary=left, replica=right, identical=int(left == right))
        )
    write(root / "binary.csv", binary)
    record = json.loads((w / "execution.json").read_text())
    times = [p for p in (w / "done").iterdir() if p.is_file()]
    write(
        root / "stages.csv",
        [dict(stage=p.name, done=p.read_text().strip()) for p in sorted(times)],
    )
    sources = [w / "logs" / "commands.txt", w / "execution.json"]
    if mode in ("references", "capacity"):
        sources += [
            w / "tables" / "reference_checks.json",
            w / "tables" / "reference_checks.csv",
            w / "dependencies" / "references.sha256",
        ]
    if mode == "order":
        sources += [w / "ordering_tests.csv", w / "subset_screen_tests.csv"]
    if mode in ("jointcover", "reserve"):
        sources += [
            w / "dependencies" / "references.sha256",
            w
            / ("jointcover_tests.csv" if mode == "jointcover" else "reserve_tests.csv"),
        ]
    if mode in ("jointcover", "reserve", "order", "bins"):
        for tag in tags:
            checks = table(w / "tables" / tag / "separate_veto.csv")
            required = {
                x["coef_sha"]
                for x in table(w / (tag + ".csv"))
                if x["method"].endswith("_joint") and int(x["success"])
            }
            if {x["coef_sha"] for x in checks} != required or not all(
                x["verified"] == "ok" for x in checks
            ):
                raise ValueError((tag, "disagreement in extra vetoes"))
    if mode == "rooms":
        checks = table(w / "tables/ipa_window/separate_veto.csv")
        required = {
            x["coef_sha"] for x in table(w / "ipa_window.csv") if int(x["success"])
        }
        if {x["coef_sha"] for x in checks} != required or not all(
            x["verified"] == "ok" for x in checks
        ):
            raise ValueError("disagreement in paired room vetoes")
        for stage in range(2):
            # Extra exclusions depend on which rows remain undecided after the timed run.
            # Compare the input of every common graph. Never require equal timings.
            fn = f"ipa/bounds_{stage}.csv"

            def graph_rows(base):
                return {
                    (x["uid"], x["part"]): {
                        k: v for k, v in x.items() if k != "seconds"
                    }
                    for x in table(base / fn)
                }

            a, b = graph_rows(OUT), graph_rows(w)
            if stage == 0 and a.keys() != b.keys():
                raise ValueError("room graph coverage differs")
            common = a.keys() & b.keys()
            if not common or any(a[k] != b[k] for k in common):
                raise ValueError(("room graph disagreement", fn))
            dump(
                root / ("graph_" + str(stage) + ".json"),
                dict(original=len(a), replicated=len(b), same=len(common)),
            )
        for p in sorted((w / "tables/ipa").glob("*.csv")):
            atomic(root / "ipa" / p.name, p.read_bytes())
    if mode == "lasers":
        for tag in tags:
            if not (tag.startswith("factor") or tag.endswith("window")):
                continue
            checks = table(w / "tables" / tag / "separate_veto.csv")
            required = {
                x["coef_sha"]
                for x in table(w / (tag + ".csv"))
                if x["method"].endswith("_joint") and int(x["success"])
            }
            if {x["coef_sha"] for x in checks} != required or not all(
                x["verified"] == "ok" for x in checks
            ):
                raise ValueError((tag, "repeat independent replay discrepancy"))
        for rel in (
            "bonn/closed.csv",
            "extension.csv",
            "spliceproof.csv",
            "caliper/proofs.csv",
        ):
            src = w / rel
            if not src.exists():
                raise ValueError(("missing experiment", str(src)))
            atomic(root / rel, src.read_bytes())

        def results(src):
            return {
                (x["uid"], x["part"]): x["outcome"]
                for x in table(src / "bonn/closed.csv")
            }

        if results(OUT) != results(w):
            raise ValueError("inconsistent offline Bonn verdicts")
    if mode == "capacity":
        sources += [w / "tables" / "transport" / "freeze.csv"]
    for source in sources:
        atomic(root / source.name, source.read_bytes())
    for k in tags:
        for label in [
            "map_signs",
            "summary",
            "scale_shape",
            "by_design",
            "identity",
            "counters",
            "handoff",
            "shared",
            "margin_counts",
            "margin_pairs",
            "reserve_cause",
            "preview",
            "order",
            "views_front",
            "screen_pairs",
            "screen_summary",
        ]:
            p = w / "tables" / k / (label + ".csv")
            if p.exists():
                atomic(root / k / p.name, p.read_bytes())
    summary = dict(
        cpu=record["cpu_pin"],
        source=record["digest"],
        base=record["commit"],
        done=len(times),
        procedures=len(agreements),
        rows=len(rows),
        native=len(binary),
        same_native=sum(x["identical"] for x in binary),
    )
    for k in [
        "n",
        "both",
        "gain",
        "loss",
        "timeout",
        "other",
        "comparable",
        "identical",
    ]:
        summary[k] = sum(int(row[k]) for row in rows)
    assert summary["timeout"] + summary["other"] == summary["gain"] + summary["loss"]
    dump(root / "replica.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    choice = parser.add_mutually_exclusive_group()
    for key in [
        "capacity",
        "subcover",
        "jointcover",
        "lasers",
        "rooms",
        "handoff",
        "reserve",
        "order",
        "bins",
    ]:
        choice.add_argument("--" + key, action="store_const", const=key, dest="mode")
    args = parser.parse_args()
    compare(args.folder.resolve(strict=True), args.mode or "references")
