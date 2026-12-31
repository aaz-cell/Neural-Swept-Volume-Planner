"""11.66. One wall clock per trial. Shared interval tests including on legacy solvers."""

from fused11 import Fused, measure as engine, valid
from integer11 import *
from trial11 import startup
from exchange11 import plan as exchange
from frozen_base import legacy

SET = json.loads(Path(__file__).with_suffix(".json").read_text())


def common(
    g,
    sc,
    name,
    method,
    cap,
    *,
    k=8,
    quota=np.inf,
    proposal="fast_base",
    fixed_backend=exchange
):
    if method in ("axial", "batch", "gate"):
        # The reconstruction method can search a different number of knots.
        # It must never be described as the fixed support K-step experiment.
        if k != 8 or quota != np.inf or proposal != "fast_base":
            raise ValueError(
                "A variable-support search has no fixed-step interpretation"
            )
        return engine(g, sc, name, method, cap)
    if method not in BASES and method != "base":
        raise ValueError(method)
    start = now()
    check_map(g)
    key, q, t, obstacles = sc
    if not np.isfinite(cap) or cap <= 0 or key != name:
        raise ValueError("invalid call")
    gate = Fused(g)
    body = partition(name)[0]
    out = None
    if method == "base":
        r, c = fixed_backend(gate, sc, cfg(proposal, cap=cap, steps=k, quota=quota))
        r.update(inner_ms=r["ms"], third_inside=r["audit_ms"])
    else:
        r, c = legacy.repair(sc, method, cap, k, quota)
        r.update(
            legacy_ms=r["ms"],
            point_ok=r["success"],
            legacy_inside=r["audit_ms"],
            area_ms=0.0,
            area_checks=0,
            point_lower=r.get("lower"),
            point_clearance=r.get("clearance"),
        )
        if c is not None:
            tic = now()
            status, lo, hi, n = gate.review_trajectory(body, c, t)
            r.update(
                grid_lower=lo,
                grid_upper=hi,
                lower=lo,
                clearance=hi,
                area_lower=lo,
                area_upper=hi,
                grid_calls=n,
                grid_reason=status,
                area_checks=1,
                area_ms=ms(tic),
            )
            if status != "ok":
                r.update(success=0, reason="grid_" + status)
                c = None
    r.update(
        audit_ms=0.0,
        review_poses=gate.n,
        review_pairs=gate.pairs,
        review_cells=gate.cells,
        raw_reason=r["reason"],
    )
    if c is not None:
        status, info = limits(c, t)
        ends = joints(c, t)
        fixed = bc0(q)
        if (
            abs(ends[0, -1] - fixed[3:]).max() > 1.0e-7
            or abs(ends[1, 0] - fixed[:3]).max() > 1.0e-7
        ):
            r.update(success=0, reason="endpoints")
        elif not (status == 1).all():
            r.update(success=0, reason="continuous_limits")
        else:
            tic = now()
            proof = exact.verify(g, body, c, t)
            r.update(
                integer_ms=ms(tic),
                derivative_upper=info[:, 1].max(),
                **{"integer_" + k: v for k, v in proof.items()}
            )
            if proof["code"] != 1:
                r.update(success=0, reason="integer_" + proof["status"])
            elif (
                not r["success"]
                or r["wrong"]
                or min(r["lower"], r["area_lower"]) < SAFE
            ):
                raise AssertionError("admission disagreement")
            else:
                out = Plan(c, t)
    dt = ms(start)
    r.update(ms=dt, over=max(0.0, dt - cap))
    if dt > cap:
        r.update(success=0, reason="timeout")
        out = None
    return r, out


def run(split):
    startup(SET["methods"])
    ext = {"population": 451} if split == "city" else {}
    paired11.compare(
        "common_" + split,
        split,
        False,
        SET["methods"],
        SET["cap"],
        SET["seed"],
        common,
        valid,
        stamp=SET,
        **ext
    )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        run(s)
