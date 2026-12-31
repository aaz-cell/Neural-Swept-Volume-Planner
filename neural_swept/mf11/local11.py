"""Local rescue with an optional online conservative disconnection test."""

from lift11 import *
from portal11 import screen


def pipeline(g, sc, method, cap=35.0, trace=None, record=None):
    if method in ("phase", "walls"):
        return rescue(g, sc, method, cap, trace, record)
    start = now()
    negative = False
    extra = {}
    name, q, t, o = sc
    if callable(method) or method in ("screen", "censor"):
        if g.r <= 0.5:
            s = Solid(partition(name)[0], g, gate=1)
            code, extra = getattr(type(g), "portal_screen", screen)(s, q[[0, -1]])
            negative = code == 0
        variant = (
            method if callable(method) else ("walls" if method == "censor" else "phase")
        )
    else:
        raise ValueError(method)
    inspection = ms(start)
    if negative or inspection >= cap:
        elapsed = ms(start)
        why = "disconnected" if elapsed <= cap else "timeout"
        return (
            dict(
                **extra,
                ms=elapsed,
                over=max(0.0, elapsed - cap),
                reason=why,
                initial=why,
                success=0,
                wrong=0,
                repair_front=0,
                steps=0,
                area_checks=0,
                queries=0,
                audit_ms=0.0,
                portal_ms=inspection,
                front_ms=0.0
            ),
            None,
        )
    out = {}
    r, c = rescue(g, sc, variant, cap - inspection, trace, out)
    elapsed = ms(start) - r["audit_ms"]
    r.update(extra, portal_ms=inspection, ms=elapsed, over=max(0.0, elapsed - cap))
    if elapsed > cap:
        r.update(reason="timeout", success=0)
        return r, None
    if record is not None:
        record.update(out)
    return r, c


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], sys.argv[3:], engine=pipeline)
