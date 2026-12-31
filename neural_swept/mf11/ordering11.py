"""11.180. Spend on a connectivity cut only when search becomes necessary.

The cut can only veto a proposal. Neither an endpoint probe nor a proof of
connectivity is sufficient for a release. Independent acceptance always stays.
"""

import json, sys
from pathlib import Path
from collections import Counter
import numpy as np
from protocol import OUT, Grid, SAFE, read, write, partition
from flat11 import Wider, shadow, bypass, now, ms, window
from oneclock11 import execute, control, startup
from joint_trial11 import compare
from block import joints

S = json.loads(Path(__file__).with_suffix(".json").read_text())
LIMIT = SAFE - S["endpoint_eps_m"]


def before(s, ends):
    start = now()
    d = s.query(ends, 0.1)
    denied = d[:, 0].min() < LIMIT
    pairs = s.counts()["pairs"]
    probe = ms(start)
    if denied:
        code, report = 0, dict(portal_code=-1)
    else:
        code, report = shadow(s, ends)
    report.update(at_end=int(denied), end_ms=probe, end_pairs=pairs)
    return code, report


def after(s, q, cap):
    tic = now()
    code, report = shadow(s, q[[0, -1]])
    elapsed = ms(tic)
    report.update(late_ms=elapsed, late_code=int(code))
    # A cut is a refusal even if another branch did not need to compute it.
    if code == 0 or elapsed >= cap:
        return (
            dict(report, found=(0 if code == 0 else -1), expanded=0, graph_edges=0),
            None,
        )
    desc, path = Wider.local_arcs(s, q, cap - elapsed)
    return {**desc, **report}, path


class Endpoint(Wider):
    portal_screen = staticmethod(before)


class NoCut(Wider):
    portal_screen = staticmethod(bypass)


class Defer(NoCut):
    local_arcs = staticmethod(after)


PROVIDERS = {"pin": Endpoint, "defer": Defer, "no_cut": NoCut}


def backend(g, sc, name, mode, cap):
    if not (g.r < 0.1 and not g.discs):
        raise ValueError("study restricted to fine whole-cell inputs")
    r, p = window(g, sc, name, "axial", cap, review=PROVIDERS[mode])
    if mode == "pin":
        r["queries"] = r.get("queries", 0) + r.get("end_pairs", 0)
        if r.get("at_end") and r["reason"] == "disconnected":
            r.update(reason="endpoint", initial="endpoint")
    if r.get("late_code") == 0 and r["reason"] == "front":
        r.update(reason="disconnected")
    return r, p


def attempt(g, sc, name, arm, cap):
    if arm not in S["methods"]:
        raise ValueError(arm)
    # Oneclock dispatches 'detour' to the unchanged MF11.76 fine-grid arm.
    return execute(
        g,
        sc,
        name,
        arm.removesuffix("_joint"),
        cap,
        verification="joint",
        backend=backend,
    )


def stress():
    """A procedural size control. No public maps or selected failure seeds."""
    from trial11 import shapes

    shapes()
    for i in range(24):
        rng = np.random.default_rng(S["seed"] + i)
        a = np.zeros((960, 1280), bool)
        a[:, 640:646] = True
        a[130:209, 640:646] = False
        # For the two short proposals place shallow non-endpoint contacts.
        # The other two have a fixed end or a separating wall, respectively.
        # None of these generation labels enters the repair code.
        a[470:485, 305:310] = True
        a[749:755, 540:545] = True
        a[330:333, 266:270] = True
        # Close the whole wall for the separated task by adding a 2nd wall.
        a[:, 919:923] = True
        for _ in range(180):
            y, x = rng.integers([10, 0], [941, 1265])
            if 200 <= x <= 1080:
                continue
            a[y : y + 11, x : x + 8] = True
        rot = rng.uniform(-3.0, 3.0)
        g = Grid(a, 0.05, [1.0, 4.0, rot]).setup()
        items = []
        for k, (y, l, h) in enumerate(
            [(490, 239, 383), (743, 471, 606), (331, 267, 385), (501, 839, 991)]
        ):
            xy = g.world(np.linspace([y, l], [y, h], 10))
            q = np.column_stack([xy, np.full(len(xy), rot)])
            name = ("rect", "chisel11", "recess11")[i % 3]
            job = (name, q, np.full(len(q) - 1, 2.50), np.empty((0, 2)))
            row = dict(
                uid=f"pressure-{i}-{k}",
                id=k,
                dataset="procedural_large",
                map=str(i),
                name=name,
                front="fit",
            )
            items.append((row, job))
        yield i, g, items


def tests():
    from unittest.mock import patch

    startup([])
    rows = []
    for rot in (0.0, 0.62, -1.43):
        for case in ("safe", "middle", "end", "cut"):
            a = np.zeros((120, 185), bool)
            if case == "end":
                a[60, 21] = True
            if case == "middle":
                a[44:57, 85:93] = True
            if case == "cut":
                a[:, 91] = True
            g = Grid(a, 0.05, [-2.0, 3.0, rot]).setup()
            q = np.column_stack(
                [g.world(np.linspace([60, 21], [60, 162], 10)), np.full(10, rot)]
            )
            t = np.full(len(q) - 1, 2.6)
            sc = ("rect", q, t, np.empty((0, 2)))
            old = q.copy()
            arm_data = {}
            for arm in S["methods"]:
                r, plan = attempt(g, sc, "rect", arm, 1500.0)
                assert np.array_equal(q, old)
                assert bool(r["success"]) == (plan is not None)
                if case in ("safe", "middle"):
                    assert plan is not None
                else:
                    assert plan is None
                if case == "end" and arm == "pin_joint":
                    assert r["reason"] == "endpoint" and r["at_end"]
                if case == "cut" and arm == "defer_joint":
                    assert r["reason"] == "disconnected" and r["late_code"] == 0
                if plan is not None:
                    control(g, sc, "rect", arm, r, plan)
                    assert r["success"] and not r["wrong"] and r["veto_code"] == "ok"
                    assert (
                        not plan.durations.flags.writeable
                        and not plan.coefficients.flags.writeable
                    )
                    assert abs(t.sum() - plan.durations.sum()) < 1.0e-7
                    j = joints(plan.coefficients, plan.durations)
                    assert np.max(abs(j[0, :-1] - j[1, 1:])) < 1.0e-7
                    arm_data[arm] = (
                        plan.coefficients.tobytes() + plan.durations.tobytes()
                    )
                    with patch(
                        "jointcover11.combined", return_value=("unresolved", {})
                    ):
                        z, forbidden = attempt(g, sc, "rect", arm, 1500.0)
                        assert forbidden is None and z["reason"] == "veto_unresolved"
                short, no = attempt(g, sc, "rect", arm, 1.0e-9)
                assert no is None and short["reason"] == "timeout"
                rows.append(dict(rotation=rot, case=case, arm=arm, **r))
            assert len(set(arm_data.values())) <= 1
    write(OUT / "ordering_tests.csv", rows)
    print("fine-grid order checks", len(rows), Counter(r["reason"] for r in rows))


def costs(tag, methods=None):
    if methods is None:
        methods = S["methods"]
    rows = read(OUT / (tag + ".csv"))

    def number(row, key):
        return float(row.get(key) or 0)

    by = {}
    for r in rows:
        by.setdefault(r["uid"], {})[r["method"]] = r
    output = []
    for kind in ["all", "ok", "endpoint", "disconnected", "other"]:

        def select(c):
            if kind == "all":
                return True
            why = c["detour_joint"]["reason"]
            return (
                why == kind
                if kind != "other"
                else why not in ("ok", "endpoint", "disconnected")
            )

        selected = [t for t in by.values() if select(t)]
        for arm in methods:
            part = [x[arm] for x in selected]
            if not part:
                continue
            z = dict(
                arm=arm,
                source=kind,
                n=len(part),
                ok=sum(int(r["success"]) for r in part),
                early=sum(int(number(r, "at_end")) for r in part),
                late=sum(bool(r.get("late_code")) for r in part),
                lift=sum(int(number(r, "repair_front")) for r in part),
            )
            for (
                name
            ) in "ms queries portal_ms end_ms front_ms late_ms area_ms integer_ms veto_ms steps audit_ms".split():
                z[name] = float(np.mean([number(r, name) for r in part]))
            output.append(z)
    write(OUT / "tables" / tag / "order.csv", output)
    # Equal successful plans are a diagnostic, not a release condition.
    checks = read(OUT / "tables" / tag / "identity.csv")
    print("matched identities", tag, checks, flush=True)


def run(split):
    label = "ordering_" + split
    config = (
        S
        if split != "stress"
        else dict(
            S,
            study="24 layouts of 960x1280 cells; 2 near contacts, 1 obstructed endpoint and 1 separated input per layout. Not a prediction of population frequency.",
            populations={"stress": 96},
        )
    )
    compare(label, split, config, config["populations"][split], run=attempt)
    costs(label)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "test":
            tests()
        else:
            run(arg)
