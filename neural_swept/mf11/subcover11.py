"""Extra proof only in the exchange loop. Never turn a plane into a repair event."""

import ctypes as ct, sys, json
from collections import Counter
from functools import partial
from pathlib import Path
import numpy as np

from solid11 import P, I, arr, ptr, bern, Solid
from protocol import pin, partition, OUT, Grid, read, write, group
from exchange11 import plan, now, ms
from common11 import common
from door11 import screen
from fused11 import Fused
from integer11 import window
from oneclock11 import execute, control, paired11, startup

PARAM = json.loads(Path(__file__).with_suffix(".json").read_text())
bind = ct.CDLL(str(OUT / "subcover11.so")).subcover11
bind.argtypes = [P, P, P, I, I, P, P, P, I, P]
bind.restype = I


class Cover(Solid):
    mode = 1

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.work = np.zeros(5, dtype=np.int64)

    def check(self, c, t, depth=11, all_segments=False):
        t = arr(t)
        if (
            t.ndim != 1
            or not 0 <= depth <= 24
            or c.shape != (len(t), 6, 3)
            or len(t) < 1
            or (t <= 0).any()
            or not np.isfinite(t).all()
            or not np.isfinite(c).all()
        ):
            raise ValueError("invalid curve")
        b = bern(c, t)
        hit = np.zeros(13)
        values = np.empty(3)
        output = np.zeros(len(t), np.int32) if all_segments else None
        state = bind(
            self.handle,
            ptr(b),
            ptr(t),
            len(t),
            depth,
            ptr(hit),
            ptr(values),
            ptr(output) if all_segments else None,
            self.mode,
            ptr(self.work),
        )
        if state == -2:
            raise ValueError("invalid native curve")
        return state, hit, values, output


class Planes(Cover):
    mode = 2


class Slabs(Fused):
    exchange_geometry = Cover


class Directions(Fused):
    exchange_geometry = Planes


class CountedPlanes(Planes):
    def counts(self):
        rec = super().counts()
        rec.update(
            zip(
                (
                    "tested",
                    "skipped",
                    "broad_cells",
                    "broad_occupied",
                    "direction_pairs",
                ),
                map(int, self.work),
            )
        )
        return rec


class CountedDirections(Fused):
    exchange_geometry = CountedPlanes


def fixed(geo, g, task, config):
    def factory(*x, **y):
        nonlocal s
        s = geo(*x, **y)
        return s

    s = None
    r, c = plan(g, task, config, geometry=factory)
    if isinstance(s, Cover):
        r.update(
            zip(
                (
                    "tested",
                    "skipped",
                    "broad_cells",
                    "broad_occupied",
                    "direction_pairs",
                ),
                map(int, s.work),
            )
        )
    return r, c


def backend(g, sc, name, method, cap):
    if method in ("base", "box", "plane"):
        provider = {"base": Solid, "box": Cover, "plane": Planes}[method]
        return common(g, sc, name, "base", cap, fixed_backend=partial(fixed, provider))
    policy = {
        "gate": Fused,
        "box_lift": Slabs,
        "plane_lift": Directions,
        "directional": CountedDirections,
    }[method]
    start = now()
    bad = screen(g, sc)[0]
    overhead = ms(start)
    if bad or overhead >= cap:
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
        r, p = window(g, sc, name, "axial", cap - overhead, review=policy)
    dt = ms(start)
    r.update(pre_ms=overhead, ms=dt, over=max(0.0, dt - cap))
    if dt > cap:
        r.update(success=0, reason="timeout")
        p = None
    return r, p


def measure(g, sc, name, method, cap):
    return execute(g, sc, name, method, cap, verification="chords", backend=backend)


def test_pair(g, b, c, t, depth):
    s = Solid(b, g, gate=1)
    flag, w, stats, segments = s.check(c, t, depth, True)
    record = dict(code=flag, n=len(c), depth=depth, queries=s.counts()["pairs"])
    for mode, var in [("box", Cover), ("plane", Planes)]:
        z = var(b, g, gate=1)
        rc, x, info, seg = z.check(c, t, depth, True)
        if rc != flag or not np.array_equal(seg, segments) or not np.array_equal(w, x):
            raise RuntimeError((mode, rc, flag, seg, segments, x, w))
        if rc == 1 and info[0] < 0.09:
            raise ValueError("lower bound")
        record[mode + "_queries"] = z.counts()["pairs"]
        record[mode + "_pruned"] = z.work[1]
        record[mode + "_tested"] = z.work[0]
    if flag == 1:
        samples = (np.arange(17) * 0.0625) * t[:, None]
        poses = ((samples[:, :, None] ** np.arange(6)) @ c).reshape(-1, 3)
        if g.distances(b, poses).min() < 0.09:
            raise ArithmeticError("sampled disagreement")
    return record


def test():
    pin()
    random = np.random.default_rng(PARAM["dev_seed"])
    results = []
    for j in range(PARAM["random_n"]):
        n = 1 + j % 4
        body = partition(
            ("rect", "circle", "long", "jackal", "L", "U", "asym", "hook")[j % 8]
        )[0]
        mask = random.random((23, 24)) < random.uniform(0, 0.25)
        origin = random.uniform([-50, -50, -9], [50, 50, 9])
        g = Grid(
            mask, [0.16, 0.52, 1.28, 1.6, 1.0][j % 5], origin, bool((j // 4) % 2)
        ).setup()
        t = random.uniform(0.2, 3.2, n)
        c = (
            random.normal(size=(n, 6, 3))
            * random.uniform(0.005, 0.32)
            / t[:, None, None] ** np.arange(6)[None, :, None]
        )
        c[:, 0, :2] = g.world(random.uniform([0, 0], g.size, (n, 2)))
        c[:, 0, 2] += random.uniform(-20, 20, n)
        if j % 11 == 0:
            c[:, 1, 2] += random.normal(0, 14, n)
        b = body * random.uniform(0.45, 1.55)
        row = test_pair(g, b, c, t, 3 if j % 13 == 0 else 11)
        results.append(dict(trial=j, **row))
    # Grazing paths and wall-parallel translations. A tight physical
    # clearance may be safe but leave the original depth test undecided.
    mask = np.zeros((24, 24), bool)
    g = Grid(mask, 0.5).setup()
    b = partition("rect")[0]
    for e in [-1.0e-5, 0.0, 1.0e-10, 0.00001, 0.0001, 0.0003, 0.0004, 0.001, 0.01]:
        c = np.zeros((1, 6, 3))
        c[0, 0] = [0.49 + e, 2.0, 0.0]
        c[0, 1, 1] = 1.0
        row = test_pair(g, b, c, np.ones(1), 11)
        results.append(dict(trial="wall", eps=e, **row))
    if not {0, 1, -1} <= {r["code"] for r in results}:
        raise ValueError("no undecided case")
    mask = np.zeros((25, 25), bool)
    mask[9, 10] = 1
    g = Grid(mask, 0.2).setup()
    b = partition("long")[0]
    c = np.zeros((1, 6, 3))
    c[0, 0] = [1.7, 1.9, -np.pi / 2]
    c[0, 1, 2] = np.pi
    row = test_pair(g, b, c, np.ones(1), 11)
    if row["code"] != 0:
        raise ValueError("rotational intersample collision")
    results.append(dict(trial="rotate", **row))
    write(OUT / "subcover_checks.csv", results)
    print("checked", Counter(r["code"] for r in results), flush=True)


def compare(tag, split, arms, contrasts, seed, n, params):
    from subcover_trial11 import report

    startup(arms)
    paired11.compare(
        tag,
        split,
        False,
        arms,
        params["cap"],
        seed,
        measure,
        control,
        stamp=params,
        population=n,
    )
    report(tag, contrasts)
    integrity = []
    costs = []
    for left, right in contrasts:
        counts = Counter()
        for (uid,), rows in group(read(OUT / (tag + ".csv")), "uid").items():
            R = {v["method"]: v for v in rows}
            a, b = R[left], R[right]
            ok, ref = int(a["success"]), int(b["success"])
            counts["win"] += ok > ref
            counts["loss"] += ok < ref
            counts["common"] += ok * ref
            counts["stops"] += a["reason"] == "timeout" or b["reason"] == "timeout"
            counts["same"] += ok * ref and a["coef_sha"] == b["coef_sha"]
            if ok != ref and "timeout" not in (a["reason"], b["reason"]):
                counts["unexpected"] += 1
            costs.append(
                dict(
                    method=left,
                    ref=right,
                    uid=uid,
                    ms=a["ms"],
                    ref_ms=b["ms"],
                    area_ms=a.get("area_ms", ""),
                    ref_area_ms=b.get("area_ms", ""),
                    queries=a["queries"],
                    ref_queries=b["queries"],
                    both=ok * ref,
                )
            )
        integrity.append(dict(method=left, ref=right, **counts))
        print(tag, left, counts, flush=True)
    write(OUT / "tables" / tag / "identity.csv", integrity)
    write(OUT / "tables" / tag / "costs.csv", costs)


def dev():
    compare(
        "subcover_dev",
        "dev",
        PARAM["comparators"],
        PARAM["contrasts"],
        PARAM["dev_seed"],
        PARAM["dev_n"],
        PARAM,
    )


def regression():
    import hashlib, repair11
    from unittest.mock import patch
    from clock11 import dataset
    from integer11 import exact
    from threshold11 import threshold
    from subcover_trial11 import PLAN

    wanted = set(PLAN["history"])
    require = len(wanted)
    if require != 4:
        raise ValueError("wrong development controls")
    pin()
    output = []
    for _, grid, items in dataset("dev"):
        for m, sc in items:
            if sc is None or m["uid"] not in wanted:
                continue
            ref = None
            for method, impl in (
                ("prune", Solid),
                ("planes", Solid),
                ("box", Cover),
                ("plane", Planes),
            ):
                # Dependency substitution only for the historical experiment.
                # All production solvers use their respective native constructors.
                with patch.object(repair11, "Solid", impl):
                    trace = []
                    res, c = repair11.repair(
                        grid,
                        sc,
                        repair11.cfg(
                            "planes" if method == "planes" else "prune", cap=20000.0
                        ),
                        trace=trace,
                    )
                body = partition(m["name"])[0]
                hx = lambda x: hashlib.sha256(x.tobytes()).hexdigest()
                out = dict(
                    uid=m["uid"],
                    method=method,
                    status=res["reason"],
                    steps=res["steps"],
                    queries=res["queries"],
                    sha=hx(trace[-1]["c"]),
                    depth=res["depth"],
                )
                if method == "planes":
                    if res["reason"] != "audit_unresolved" or c is not None:
                        raise ValueError(out)
                    skip, w, _, _ = Solid(body, grid, gate=1).check(
                        trace[-1]["c"], sc[2]
                    )
                    out.update(
                        first_gate=skip,
                        critical_segment=w[-1],
                        critical_d=w[0],
                        alternative_exact=exact.verify(
                            grid, body, trace[-1]["c"], sc[2]
                        )["status"],
                    )
                else:
                    if c is None or not res["success"]:
                        raise ValueError(out)
                    if ref is None:
                        ref = out["sha"]
                    if hx(c) != ref or out["sha"] != ref:
                        raise ValueError("feedback changed")
                    if threshold(grid, body, c, sc[2])[0] != "ok":
                        raise ValueError("GEOS")
                    if exact.verify(grid, body, c, sc[2])["status"] != "ok":
                        raise ValueError("Q40")
                output.append(out)
    if len(output) != 4 * require:
        raise ValueError("missing case")
    write(OUT / "subcover_recovery.csv", output)
    print(Counter((r["method"], r["status"]) for r in output))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        {"test": test, "dev": dev, "regression": regression}[name]()
