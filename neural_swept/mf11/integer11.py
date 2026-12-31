"""11.55. An independent, timed interval gate. The extra replay is a veto only."""

import os

os.environ.setdefault("MF11_TUBE", "axial")
import dyadic11 as exact
from route11 import AxialMap, full_audit
from route_clock11 import solve as route_engine, supplement
from clock11 import *
import paired11
from certified11 import stacked, threshold, joints, limits

SPEC = json.loads(Path(__file__).with_suffix(".json").read_text())


def check_map(g):
    if (
        not isinstance(g, Grid)
        or not hasattr(g, "tree")
        or g.a.dtype != np.bool_
        or type(g.discs) not in (bool, np.bool_)
    ):
        raise ValueError("initialized static whole-cell grid required")
    if exact.tube != "axial":
        raise RuntimeError("choose MF11_TUBE=axial")


def window(g, sc, name, kind, cap, *, review=Review):
    if kind == "memo":
        return timed(g, sc, "memo", cap)
    start = now()
    check_map(g)
    if kind not in ("axial", "extra") or not np.isfinite(cap) or cap <= 0:
        raise ValueError("bad method or budget")
    key, q, t, o = sc
    body = partition(name)[0]
    q = arr(q)
    t = arr(t)
    if (
        key != name
        or t.ndim != 1
        or len(t) < 2
        or q.shape != (len(t) + 1, 3)
        or not np.isfinite(q).all()
        or not np.isfinite(t).all()
        or t.min() <= 0
        or not sh.Polygon(body).is_valid
    ):
        raise ValueError("bad trajectory")
    if kind == "extra":
        r, p = dispatch(g, (key, q, t, o), "memo", cap)
    else:
        result = {}
        gate = review(g)
        r, c = stacked(gate, (key, q, t, o), "memo", cap, record=result)
        r.update(
            review_poses=gate.n,
            review_pairs=gate.pairs,
            review_cells=gate.cells,
            third_inside=r["audit_ms"],
            inner_ms=r["ms"],
            audit_ms=0.0,
            raw_reason=r["reason"],
        )
        p = None
        if c is not None:
            d = result["durations"]
            status, info = limits(c, d)
            ep = joints(c, d)
            if (
                abs(d.sum() - t.sum()) > 1.0e-7
                or np.max(abs(ep[0, -1] - bc0(q)[3:])) > 1.0e-7
                or np.max(abs(ep[1, 0] - bc0(q)[:3])) > 1.0e-7
            ):
                r.update(success=0, reason="endpoints")
            elif not (status == 1).all():
                r.update(success=0, reason="continuous_limits")
            else:
                r.update(derivative_upper=info[:, 1].max())
                p = Plan(c, d)
    if p is not None:
        tic = now()
        proof = exact.verify(g, body, p.coefficients, p.durations)
        r.update(integer_ms=ms(tic), **{"integer_" + k: v for k, v in proof.items()})
        if proof["code"] != 1:
            r.update(success=0, reason="integer_" + proof["status"])
            p = None
        elif not r["success"] or r["wrong"] or min(r["lower"], r["area_lower"]) < SAFE:
            raise AssertionError("proof chain disagreement")
    elapsed = ms(start)
    r.update(ms=elapsed, over=max(0.0, elapsed - cap))
    if elapsed > cap:
        r.update(success=0, reason="timeout")
        p = None
    return r, p


def audit_window(g, sc, name, kind, r, p):
    tic = now()
    replay_candidate(g, sc, r, p)
    if kind == "axial" and r["success"]:
        why, lo, _, calls, _ = threshold(
            g, partition(name)[0], p.coefficients, p.durations
        )
        r.update(extra_why=why, extra_calls=calls)
        if why != "ok" or lo < SAFE:
            r.update(success=0, reason="geos_" + why, wrong=int(why == "witness"))
    r.update(audit_ms=ms(tic))


def route(g, task, name, kind, cap):
    if kind == "bracket":
        return route_engine(g, task, name, kind, cap)
    start = now()
    check_map(g)
    if kind not in ("axial", "multi"):
        raise ValueError(kind)
    r, p = route_engine(
        AxialMap(g), task, name, "bracket" if kind == "axial" else "expand", cap
    )
    if p is not None:
        if r["integer_code"] != 1:
            raise AssertionError("missing sweep enclosure")
        r["integer_ms"] = r["independent_inside"]
    elapsed = ms(start)
    r.update(ms=elapsed, over=max(0.0, elapsed - cap))
    if elapsed > cap:
        r.update(success=0, reason="timeout")
        p = None
    return r, p


def audit_route(g, task, name, k, r, p):
    tic = now()
    if k != "bracket":
        ep = np.c_[
            g.world(np.array(task[1:3])),
            np.repeat(np.pi / 2 if g.discs else g.origin[2], 2),
        ]
        status, measure = full_audit(
            g, partition(name)[0], p.coefficients, p.durations, ep
        )
        if status != "ok":
            r.update(
                reason="geos_" + status,
                success=0,
                wrong=int(status == "witness"),
                audit_ms=ms(tic),
            )
            return
        r.update(measure)
        r["hulls_ms"] = ms(tic)
    supplement(g, name, r, p)
    r.update(audit_ms=ms(tic))


def run(kind, split):
    assert kind in ("window", "route")
    local = kind == "window"
    paired11.compare(
        "bound" + kind + "_" + split,
        split,
        not local,
        SPEC[kind][split],
        SPEC["budgets"][kind],
        SPEC["seeds"][kind],
        window if local else route,
        audit_window if local else audit_route,
        stamp=SPEC,
    )


if __name__ == "__main__":
    for key in sys.argv[1:]:
        run(*key.split(":"))
