"""Cross over proposal source and the same fixed-duration fallback machinery."""

from functools import partial
import json, sys
from pathlib import Path
import numpy as np
from protocol import OUT, read, write, group
from reference11 import (
    SPEC,
    search,
    startup,
    execute,
    reference_backend,
    recheck,
    paired11,
    report,
)
from fused11 import Fused
from integer11 import window
from door11 import screen
from exchange11 import plan, cfg, now, ms

DESIGN = json.loads(Path(__file__).with_suffix(".json").read_text())


def baseline(g, sc, config):
    return plan(g, sc, cfg("fast_base", cap=config.cap))


class Exchange(Fused):
    fixed_support_proposal = staticmethod(baseline)


class Gradient(Fused):
    fixed_support_proposal = staticmethod(
        partial(search, method="wide", seed=SPEC["draw_seeds"][0])
    )


class Samples(Fused):
    fixed_support_proposal = staticmethod(
        partial(search, method="draw", seed=SPEC["draw_seeds"][0])
    )


class Default(Fused):
    pass


PROVIDERS = {
    "refine_base": Exchange,
    "refine_wide": Gradient,
    "refine_draw": Samples,
    "refine_bridge": Default,
}


def backend(g, sc, name, k, cap):
    if k not in PROVIDERS:
        return reference_backend(g, sc, name, k, cap)
    start = now()
    bad = screen(g, sc)[0]
    dt = ms(start)
    if bad or dt >= cap:
        r, p = (
            dict(
                success=0,
                reason="gate_cut" if bad else "timeout",
                wrong=0,
                queries=0,
                steps=0,
                audit_ms=0.0,
            ),
            None,
        )
    else:
        r, p = window(g, sc, name, "axial", cap - dt, review=PROVIDERS[k])
    elapsed = ms(start)
    r.update(ms=elapsed, over=max(0.0, elapsed - cap), pre_ms=dt)
    if elapsed > cap:
        r.update(success=0, reason="timeout")
        p = None
    return r, p


def measure(g, sc, name, k, cap):
    return execute(g, sc, name, k, cap, backend=backend, verification="chords")


def trial(split):
    tag = "controlled_" + split
    people = DESIGN["arms"]
    startup(people)
    decl = dict(plan=DESIGN, settings=SPEC)
    if split == "even4":
        from even4 import root, design

        decl["scale_design"] = design
        n = sum(r["front"] == "repair" for r in read(root / "tasks.csv"))
    else:
        n = None
    paired11.compare(
        tag,
        split,
        False,
        people,
        DESIGN["budget_ms"],
        DESIGN["seed"],
        measure,
        recheck,
        stamp=decl,
        population=n,
    )
    report(tag, DESIGN["contrasts"])
    checks = []
    for (uid,), rows in group(read(OUT / (tag + ".csv")), "uid").items():
        methods = {w["method"]: w for w in rows}
        for k in ("wide", "base", "draw"):
            before = methods[k]
            after = methods["refine_" + k]
            stage = after["reason"] if not after.get("initial") else after["initial"]
            b, a = int(before["success"]), int(after["success"])
            common = a * b
            retry = int(after.get("repair_front") or 0)
            same = int(common and after["coef_sha"] == before["coef_sha"])
            if common and not retry:
                assert same, (uid, k, after["reason"], stage)
            checks.append(
                dict(
                    uid=uid,
                    method=k,
                    dataset=before["dataset"],
                    name=before["name"],
                    map=before["map"],
                    fixed=b,
                    reconstructed=a,
                    retry=retry,
                    common=common,
                    same=same,
                    improved=int(a > b),
                    lost=int(b > a),
                    before=before["reason"],
                    first=stage,
                    after=after["reason"],
                )
            )
    write(OUT / "tables" / tag / "first.csv", checks)
    for (k,), rows in sorted(group(checks, "method").items()):
        print(
            tag,
            k,
            len(rows),
            {
                key: sum(r[key] for r in rows)
                for key in (
                    "fixed",
                    "reconstructed",
                    "common",
                    "same",
                    "retry",
                    "improved",
                    "lost",
                )
            },
            flush=True,
        )


def test():
    from clock11 import dataset

    startup([])
    records = []
    for i, g, items in dataset("dev"):
        for meta, sc in items:
            if sc is None:
                continue

            def get(k):
                r, p = measure(g, sc, meta["name"], k, 3000.0)
                assert int(p is not None) == r["success"]
                if p is not None:
                    recheck(g, sc, meta["name"], k, r, p)
                    assert (
                        r["success"]
                        and r["integer_code"] == 1
                        and r["veto_code"] == "ok"
                    )
                return r, p

            a, pa = get("gate")
            b, pb = get("refine_bridge")
            assert a["reason"] == b["reason"]
            if pa is not None:
                assert np.array_equal(pa.coefficients, pb.coefficients)
            record = dict(uid=meta["uid"], reason=b["reason"])
            for k in ("base", "wide", "draw"):
                z, p = get(k)
                w, t = get("refine_" + k)
                record[k] = w["reason"]
                record[k + "_refit"] = int(w.get("repair_front") or 0)
                if p is not None:
                    assert t is not None and np.array_equal(
                        p.coefficients, t.coefficients
                    )
                r, plan0 = measure(g, sc, meta["name"], "refine_" + k, 1.0e-8)
                assert plan0 is None and r["reason"] == "timeout"
            records.append(record)
        if len(records) >= 18 and sum(r["wide_refit"] for r in records) > 0:
            break
    assert any(r["wide_refit"] for r in records)
    write(OUT / "controlled_tests.csv", records)
    print("provider crossed checks", len(records), flush=True)


if __name__ == "__main__":
    for split in sys.argv[1:]:
        if split == "test":
            test()
        elif split in ("dev", "even4", "original"):
            trial(split)
        else:
            raise ValueError(split)
