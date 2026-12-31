"""11.85. Separate transporting a certificate from reoptimizing a path."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from entry11 import World, footprint, exact
from protocol import OUT, pin, write, read, dump, partition, sha, SAFE
from repair11 import audit
from solid_data11 import samples
from threshold11 import threshold

SPEC = json.loads(Path(__file__).with_suffix(".json").read_text())


def rigid(xytheta, angle, dx, extra=0.0):
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    x = np.array(xytheta, dtype=float, copy=True)
    x[..., :2] = x[..., :2] @ rot.T + dx
    x[..., 2] += angle + extra
    return x, rot


def lift(c, angle, dx, extra):
    y = np.array(c, dtype=float, copy=True, order="C")
    y[:, 0], rot = rigid(y[:, 0], angle, dx, extra)
    y[:, 1:, :2] = y[:, 1:, :2] @ rot.T
    return y


def positions(c, t, sample):
    # Coefficients use physical time in the current polynomial segment.
    u = np.r_[0.0, np.cumsum(t)]
    j = np.clip(np.searchsorted(u, sample, side="right") - 1, 0, len(t) - 1)
    tau = sample - u[j]
    return np.einsum("ij,ijk->ik", tau[:, None] ** np.arange(6), c[j])


def cases(g, b, q, i):
    rnd = np.random.default_rng([SPEC["seed"], i])
    phi = rnd.uniform(-np.pi, np.pi)
    shift = rnd.uniform(*SPEC["translation"], size=2)
    for kind in SPEC["measures"]:
        body = b
        angle = phi if kind == "rotate" else 0.0
        dx = shift if kind == "shift" else np.zeros(2)
        extra = 2.0 * np.pi if kind == "yaw_lift" else 0.0
        if kind == "cycle":
            body = np.roll(b, rnd.integers(1, len(b)), axis=0)
        elif kind == "subdivide":
            body = np.repeat(b, 2, axis=0)
            body[1::2] = 0.5 * (b + np.roll(b, -1, axis=0))
        p, _ = rigid(q, angle, dx, extra)
        origin, _ = rigid(g.origin, angle, dx)
        h = World(g.a, g.r, origin, cylinders=g.discs)
        yield kind, h, body, p, (angle, dx, extra)


def checked(world, name, q, plan, change):
    grid = world._grid
    body = partition(name)[0]
    c = lift(plan.coefficients, *change)
    t = plan.durations
    exact_proof = exact.verify(grid, body, c, t)
    step, values = audit(grid, (name, q, t, None), c)
    why, lo, _, calls, _ = threshold(grid, body, c, t)
    passed = (
        exact_proof["status"] == "ok"
        and step == why == "ok"
        and min(lo, values.get("lower", -1.0)) >= SAFE
    )
    fields = dict(
        transport_exact=exact_proof["status"],
        transport_legacy=step,
        transport_geos=why,
        transport_success=int(passed),
        transport_bound=lo,
        transport_checks=calls,
    )
    return c, fields


def check_case(g, m, sc, mode):
    shape, q, t, _ = sc
    b = partition(shape)[0]
    initial = g.distances(b, q)
    rows = []
    original = None
    for kind, h, body, p, change in cases(g, b, q, int(m["map"])):
        a, d, e = change
        name = footprint(body)
        err = float(np.max(np.abs(h._grid.distances(body, p) - initial)))
        if not np.isfinite(err) or err > 1.0e-7:
            raise ValueError("inconsistent initial geometry", m["uid"], kind, err)
        if mode == "native":
            result = h.repair(
                name,
                p,
                t,
                strategy=SPEC["action"],
                cap_ms=SPEC["cap_ms"],
                review=SPEC["review"],
            )
        else:
            from frame11 import repair_aligned

            result = repair_aligned(h, name, p, t, mode=mode, cap_ms=SPEC["cap_ms"])
        r, answer = result.stats, result.plan
        if kind == "identity":
            original = answer
        prior = int(original is not None)
        later = int(answer is not None)
        fields = dict(
            uid=m["uid"],
            family=m["dataset"],
            label=shape,
            source_sha=m["sha"],
            variant=kind,
            dx=d[0],
            dy=d[1],
            angle=a,
            offset=e,
            origin_yaw=g.origin[2],
            vertices=len(body),
            knot_error=err,
            success=later,
            original=prior,
            change=later - prior,
            reason=r["reason"],
            iterations=r.get("steps"),
            queries=r.get("queries"),
            ms=r["backend_with_adapter_ms"],
            replay=r.get("replay_code"),
        )
        if mode != "native":
            fields.update(
                correction_max=r.get("correction_max"), world_ms=r.get("world_ms")
            )
        if answer is not None:
            fields["output_sha"] = hashlib.sha256(
                answer.coefficients.tobytes() + answer.durations.tobytes()
            ).hexdigest()
            assert r["success"] and not r["wrong"] and r["lower"] >= SAFE
        if original is not None:
            reference, transport = checked(h, name, p, original, change)
            fields.update(transport)
            if answer is not None:
                points = np.linspace(0.0, t.sum(), SPEC["samples"])
                baseline = positions(reference, original.durations, points)
                output = positions(answer.coefficients, answer.durations, points)
                error = baseline - output
                fields["resampled_xy"] = np.linalg.norm(error[:, :2], axis=1).max()
                fields["resampled_yaw"] = np.abs(error[:, 2]).max()
                fields["segments_changed"] = int(
                    len(answer.durations) != len(original.durations)
                )
        rows.append(fields)
    return rows


def summary(rows):
    res = []
    for k in SPEC["measures"]:
        a = [r for r in rows if r["variant"] == k]
        joint = [r for r in a if r.get("resampled_xy")]
        base = [r for r in a if int(r["original"])]
        stat = dict(
            variant=k,
            n=len(a),
            ok=sum(int(r["success"]) for r in a),
            gained=sum(int(r["change"]) > 0 for r in a),
            lost=sum(int(r["change"]) < 0 for r in a),
            initial_error=max(float(r["knot_error"]) for r in a),
            late=sum(r["reason"] == "timeout" for r in a),
            source=len(base),
            transport=sum(int(r["transport_success"]) for r in base),
            joint=len(joint),
        )
        if joint:
            for key in ("resampled_xy", "resampled_yaw"):
                x = np.array([float(r[key]) for r in joint])
                stat[key + "_q50"] = float(np.median(x))
                stat[key + "_q95"] = float(np.quantile(x, 0.95))
                stat[key + "_max"] = float(x.max())
                stat[key + "_worst"] = joint[int(x.argmax())]["uid"]
        res.append(stat)
        print(
            k,
            stat["n"],
            stat["ok"],
            stat["gained"],
            stat["lost"],
            stat["source"],
            stat["transport"],
            stat.get("resampled_xy_max"),
            flush=True,
        )
    return res


def main(mode="native"):
    cpu = pin()
    if mode not in ("native", "map", "canonical"):
        raise ValueError(mode)
    tag = "isometry" if mode == "native" else "isometry_" + mode
    dest = OUT / tag
    protocol = dest / "protocol.json"
    inputs = OUT / "solids" / (SPEC["split"] + ".csv")
    fixed = dict(spec=SPEC, cpu=cpu, manifest=sha(inputs))
    if mode != "native":
        fixed.update(mode=mode, source=sha(Path(__file__).with_name("frame11.py")))
    if protocol.exists():
        assert json.loads(protocol.read_text()) == fixed
    else:
        dump(protocol, fixed)
    rows = []
    for g, m, sc in samples(SPEC["split"], SPEC["raw"]):
        f = dest / (m["uid"] + ".csv")
        if not f.exists():
            write(f, check_case(g, m, sc, mode))
        a = read(f)
        assert [r["variant"] for r in a] == SPEC["measures"]
        assert all(r["uid"] == m["uid"] and r["source_sha"] == m["sha"] for r in a)
        rows += a
    count = Counter(r["front"] for r in read(inputs))
    assert len(rows) == len(SPEC["measures"]) * count["repair"]
    print(count)
    write(OUT / (tag + ".csv"), rows)
    write(OUT / "tables" / (tag + ".csv"), summary(rows))


if __name__ == "__main__":
    for mode in sys.argv[1:] or ["native"]:
        main(mode)
