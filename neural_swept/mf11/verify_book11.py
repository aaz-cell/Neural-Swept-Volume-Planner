"""Fail closed if a stored release, timer, proof or task denominator disagrees.

Checks the actual unsigned arrays and native proof manifests. This is for
experiment integrity only. To regenerate the mathematical checks use
dyadic11.py on the independent build. Never consult these files at solve time.
"""

from __future__ import annotations
from decimal import Decimal, InvalidOperation
from collections import Counter
from pathlib import Path
from protocol import OUT, SAFE, sha, write, dump, read, group
import json, sys, hashlib
import numpy as np


def require(condition, *key):
    if not condition:
        raise ValueError(key)


def mapping(lines, *keys):
    rows = {tuple(item[k] for k in keys): item for item in lines}
    require(len(rows) == len(lines), "duplicate", keys)
    return rows


def integer(r, k):
    # Query accounting also serializes integral doubles, e.g. "879.0".
    s = r.get(k) or 0
    try:
        return int(s)
    except ValueError:
        try:
            v = Decimal(s)
        except InvalidOperation as exc:
            raise ValueError((k, s)) from exc
        require(v.is_finite() and v == v.to_integral_value(), k, s)
        return int(v)


def window_labels():
    frozen = read(OUT / "frozen.csv")
    require(
        len(mapping(frozen, "uid")) == 3850
        and Counter(x["front"] for x in frozen)
        == {"direct": 245, "repair": 3050, "endpoint": 555},
        "MF10 raw population",
    )
    fix = {x["uid"]: x for x in frozen if x["front"] == "repair"}
    maps = {x["uid"]: x for x in frozen if x["front"] != "endpoint"}
    summary = {}
    for title, name, reference in [
        ("local", "closure", fix),
        ("route", "bracket_audit", maps),
    ]:
        labels = read(OUT / (name + ".csv"))
        require(
            len(mapping(labels, "uid")) == len(reference)
            and {v["uid"] for v in labels} == set(reference),
            name,
        )
        for r in labels:
            j = reference[r["uid"]]
            require(
                r["dataset"] == j["dataset"] and r["map"] == j["map"], name, r["uid"]
            )
            if title == "local" and r["outcome"] == "feasible":
                require(
                    all(r[a] == "ok" for a in ["integer", "independent", "review"])
                    and integer(r, "dynamics") == 1
                    and float(r["lower"]) >= SAFE
                    and float(r["legacy_lower"]) >= SAFE
                    and float(r["independent_lower"]) >= SAFE,
                    name,
                    r["uid"],
                )
            if title == "route" and integer(r, "success"):
                require(
                    r["certificate"] == "verified" and float(r["lower"]) >= SAFE,
                    name,
                    r["uid"],
                )
        key = "outcome" if title == "local" else "certificate"
        summary[title] = dict(Counter(r[key] for r in labels))
        options = (
            {"feasible", "fixed_endpoint", "geometry_path", "nav_ball", "duration"}
            if title == "local"
            else {"verified", "cspace", "nav_ball"}
        )
        require(summary[title].keys() <= options, "unknown claim", summary[title])
    return summary


def audit_tag(tag, unique, checker, arrays=True):
    stage = OUT / tag
    approvals = read(OUT / (tag + ".csv"))
    recorded = read(OUT / "dyadic_axial" / (tag + ".csv"))
    all_rows = mapping(approvals, "method", "uid")
    proofs = mapping(recorded, "method", "uid")
    sets = group(approvals, "method")
    population = {v["uid"] for v in approvals}
    require(
        all({x["uid"] for x in g} == population for g in sets.values()),
        tag,
        "unpaired tasks",
    )
    require(
        set(proofs) == {k for k, v in all_rows.items() if integer(v, "success")},
        tag,
        "proof coverage",
    )
    caps = stage / "paired.json"
    cap = float(json.loads(caps.read_text())["cap"]) if caps.exists() else np.inf
    if tag.startswith("resource_"):
        arm = tag.removeprefix("resource_")
        design = json.loads(Path(__file__).with_name("resource11.json").read_text())
        limit, quota, expected_cap, cohort = design["arms"][arm]
        require(
            json.loads(caps.read_text())["spec"] == design and cap == expected_cap,
            tag,
            "incorrect cap or schema",
        )
        require(
            set(x[0] for x in sets) == set(design["methods"][cohort])
            and population
            == {r["uid"] for r in read(OUT / "frozen.csv") if r["front"] == "repair"},
            tag,
            "resource experiment incomplete",
        )
    bad = 0
    for key, row in all_rows.items():
        if key not in proofs:
            require(
                not row.get("record") and not row.get("coef_sha"),
                tag,
                key,
                "failed row with plan",
            )
            bad += bool(integer(row, "wrong"))
            continue
        cert = proofs[key]
        for x in ("coef_sha", "archive", "record", "dataset", "map", "name"):
            require(row[x] == cert[x], tag, key, x)
        # triple_memo times the archival GEOS check inside its deadline.
        timed_replay = row["method"].startswith("triple_") and 0 < float(
            row["third_inside"]
        ) <= float(row["ms"])
        require(
            row["reason"] == "ok"
            and (float(row["audit_ms"]) > 0 or timed_replay)
            and float(row["ms"]) <= cap
            and not integer(row, "wrong")
            and float(row.get("over") or 0) == 0,
            tag,
            key,
            "deadline or audit",
        )
        require(
            float(row["lower"]) >= SAFE
            and (not row.get("area_lower") or float(row["area_lower"]) >= SAFE),
            tag,
            key,
            "clearance",
        )
        require(
            row.get("integer_code", "") in ("", "1")
            and row.get("replay_code", "") in ("", "ok"),
            tag,
            key,
            "sweep",
        )
        if tag.startswith("resource_"):
            require(
                row["method"] == "gate" or integer(row, "steps") <= limit,
                tag,
                key,
                "step cap",
            )
            require(
                not integer(row, "quota_excess")
                and (quota is None or integer(row, "queries") <= quota),
                tag,
                key,
                "query cap",
            )
        if tag.startswith(
            (
                "oneclock_",
                "veto_",
                "together_",
                "maps2_window",
                "resource_",
                "junction_",
                "uniform_",
                "reference_",
                "controlled_",
                "capacity_",
                "subcover_",
                "jointcover_",
                "referral_",
                "factor_",
                "bonn_window",
                "bonn_extra_window",
                "laserhold_window",
                "laserextra_window",
                "ipa_window",
                "reserve_",
                "ordering_",
                "order2_",
                "bins_window",
            )
        ):
            # nearest uses the original GEOS replay as the timed check, then
            # repeats it outside the clock. The other arms call veto11.finish.
            geos_ok = (
                float(row.get("veto_ms") or 0) > 0
                if row["method"] == "nearest"
                else row.get("veto_code") == "ok"
            )
            require(
                geos_ok
                and integer(row, "integer_code") == 1
                and row.get("replay_code") == "ok",
                tag,
                key,
                "release gate",
            )
        if tag.startswith(
            (
                "angular_",
                "guard_",
                "laserhold_route",
                "activegraph_",
                "shellgraph_",
                "ipa_route",
            )
        ):
            require(
                row["guard_code"] == "ok"
                and float(row["guard_lower"]) >= SAFE
                and integer(row, "guard_checks") >= 1
                and integer(row, "integer_code") == 1,
                tag,
                key,
                "in-clock full-route geometry",
            )
        require(
            cert["tag"] == tag
            and cert["status"] == "ok"
            and int(cert["code"]) == 1
            and cert["checker"] == checker
            and int(cert["join_units"]) <= 1.0e-7 * 2**40,
            tag,
            key,
            "interval checker",
        )
        unique.add((cert["grid_sha"], cert["body_sha"], cert["coef_sha"]))
    files = group(recorded, "archive")
    for (name,), part in files.items():
        path = stage / name
        require(Path(name).name == name and not path.is_symlink(), tag, name)
        sig = sha(path)
        require(
            all(r["archive_sha"] == sig for r in part), tag, name, "changed archive"
        )
        with np.load(path, allow_pickle=False) as source:
            expected = {r["record"] + suffix for r in part for suffix in ("_c", "_t")}
            require(
                len(source.files) == 2 * len(part) and set(source.files) == expected,
                tag,
                name,
                "records",
            )
            if arrays:
                for v in part:
                    index = v["record"]
                    c = source[index + "_c"]
                    t = source[index + "_t"]
                    digest = hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
                    require(
                        digest == v["coef_sha"]
                        and c.dtype == t.dtype == np.float64
                        and c.shape == (len(t), 6, 3)
                        and t.ndim == 1
                        and len(t) == int(v["segments"])
                        and (t > 0).all()
                        and np.isfinite(t).all()
                        and np.isfinite(c).all(),
                        tag,
                        name,
                        index,
                    )
    counts = Counter(r["method"] for r in recorded)
    summary = OUT / "tables" / tag / "summary.csv"
    if summary.exists():
        table = {r["method"]: r for r in read(summary) if r["dataset"] == "all"}
        # joint_original's table also joins the earlier route_front comparison.
        joined = {"halt", "still", "turn"} if tag == "joint_original" else set()
        require(set(table) == {k[0] for k in sets} | joined, tag, "summary labels")
        for (m,) in sets:
            r = table[m]
            expected = sum(b.get("front") != "endpoint" for b in sets[m,])
            require(
                int(r["n"]) == expected and int(r["ok"]) == counts[m],
                tag,
                m,
                expected,
                r["n"],
                r["ok"],
                counts[m],
            )
    return dict(
        tag=tag,
        methods=len(sets),
        raw=len(population),
        rows=len(approvals),
        archived=len(recorded),
        archives=len(files),
        rejections_flagged=bad,
        arrays_verified=int(arrays),
        sha=sha(OUT / (tag + ".csv")),
        proof_sha=sha(OUT / "dyadic_axial" / (tag + ".csv")),
    )


def check(tags, complete=True):
    require(__debug__, "run with assertions enabled")
    labels = window_labels()
    print("evidence", labels, flush=True)
    sig = sha(OUT / "axial11.so")
    recorded = {name.stem for name in (OUT / "dyadic_axial").glob("*.csv")}
    if complete:
        expected = {
            p.name
            for p in OUT.iterdir()
            if p.is_dir() and next(p.glob("accepted_*.npz"), None)
        }
        require(
            expected == recorded,
            "pending archives",
            expected - recorded,
            recorded - expected,
        )
    unique = set()
    rows = []
    for t in tags or sorted(recorded):
        stat = audit_tag(t, unique, sig, arrays=complete or bool(tags))
        rows.append(stat)
        print(t, stat["rows"], stat["archived"], stat["rejections_flagged"], flush=True)
    report = dict(
        proofs=len(rows),
        rows=sum(s["rows"] for s in rows),
        checks=sum(s["archived"] for s in rows),
        rejected_flags=sum(s["rejections_flagged"] for s in rows),
        distinct_grid_body_trajectory=len(unique),
        axial11=sig,
        classification=labels,
    )
    if complete:
        from noncontradiction11 import coherence

        coherence(OUT, OUT / "tables" / "no_contradiction.csv")
        write(OUT / "tables" / "book.csv", rows)
        dump(OUT / "tables" / "book.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    check([n for n in sys.argv[1:] if n != "quick"], complete=len(sys.argv) == 1)
