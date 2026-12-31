"""Ablate one extra type of edge. No changes to a measured benchmark.

The C++ search follows each continuous edge of a turn in the original
frame. Every constructed trajectory subsequently runs all archive audits.
"""

from collections import Counter
import ctypes as ct
import io, hashlib, sys
import numpy as np
from protocol import OUT, pin, Grid, partition, write, atomic, sha
from solid11 import I, D, P, ptr, Solid
from quick11 import now, ms
from ramp11 import ramps, stretch
from closure11 import check
from retrospect11 import folder, problems
from lift11 import restrict

bend = ct.CDLL(str(OUT / "bend11.so")).bend11
bend.argtypes = [P, P, I, D, I, P, I, P]
bend.restype = I


def propose(s, e, shift, watchdog_ms=120000, budget=1500000, *, diagnostic=True):
    p = np.empty((4096, 3))
    params = np.zeros(4)
    ep = np.ascontiguousarray(e, dtype=np.float64)
    assert ep.shape == (2, 3) and np.isfinite(ep).all()
    code = bend(
        s.handle,
        ptr(ep),
        int(shift),
        watchdog_ms * 0.001,
        budget,
        ptr(p),
        len(p),
        ptr(params),
    )
    if code == -1 and diagnostic:
        raise RuntimeError("Postmortem timeout")
    if code > 1:
        p = p[:code].copy()
        assert np.max(abs(p[[0, -1]] - ep)) < 1.0e-10
    else:
        p = None
    return p, dict(
        code=code,
        expanded=int(params[0]),
        checked=int(params[1]),
        proposals=int(params[2]),
        shifts=int(params[3]),
        pairs=s.counts()["pairs"],
    )


def solve(g, name, ends, sc, shift):
    tic = now()
    s = Solid(partition(name)[0], g, gate=1)
    p, r = propose(s, ends, shift)
    r.update(name=name, enabled=int(shift), search_ms=ms(tic), reason="front")
    if p is None:
        return r, None
    c, t = ramps(p)
    r.update(
        ramp_s=t.sum(), length=np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum()
    )
    if sc is None:
        sc = (name, ends, t, np.empty((0, 2)))
    else:
        r.update(window_s=sc[2].sum())
        vt = stretch(c, t, sc[2])
        if vt is None:
            r.update(reason="time_law")
            return r, None
        c, t = vt
    r.update(plan_ms=ms(tic))
    ok, detail = check(g, sc, c, t)
    if not ok:
        c, t = restrict(c, t, np.repeat(t / 8.0, 8))
        ok, detail = check(g, sc, c, t)
    r.update(detail)
    r.update(reason="verified" if ok else "verification", elapsed_ms=ms(tic))
    return r, (p, c, t) if ok else None


def test():
    # Four-way dead-end corridors. Centred rotation clips the corners.
    rows = []
    for family in ("U", "rect"):
        for k in range(4):
            for direction in (-1, 1):
                occ = np.ones((9, 9), bool)
                occ[4, :] = False
                occ[:, 4] = False
                g = Grid(occ, 1.0).setup()
                a = np.array([k, k + direction]) * np.pi * 0.5
                ends = np.c_[
                    4.5 + np.array([-2.0, 2.0])[:, None] * np.c_[np.cos(a), np.sin(a)],
                    a,
                ]
                for shift in (0, 1):
                    r, z = solve(g, family, ends, None, shift)
                    if shift:
                        assert z is not None, r
                    if family == "U":
                        assert bool(z) == bool(shift), r
                    rows.append(dict(r, quarter=k, direction=direction))
    write(OUT / "bend_tests.csv", rows)
    print(Counter((z["name"], z["enabled"], z["reason"]) for z in rows))


def diagnose():
    rows = []
    for i, g, selected in problems():
        for v, e, sc in selected:
            for mode in (0, 1):
                r, z = solve(
                    g, v["name"], e, sc if v["kind"] == "window" else None, mode
                )
                r.update(uid=v["uid"], map=v["map"], kind=v["kind"])
                if z is not None:
                    p, c, t = z
                    archive = (
                        "bend_"
                        + hashlib.sha256(
                            (v["uid"] + "_" + v["kind"] + str(mode)).encode()
                        ).hexdigest()
                        + ".npz"
                    )
                    stream = io.BytesIO()
                    np.savez_compressed(stream, path=p, c=c, t=t)
                    atomic(folder / archive, stream.getvalue())
                    with np.load(folder / archive, allow_pickle=False) as data:
                        assert np.array_equal(data["c"], c) and np.array_equal(
                            data["t"], t
                        )
                    r.update(
                        file=archive,
                        archive_sha=sha(folder / archive),
                        hash=hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest(),
                    )
                rows.append(r)
        print(
            i, Counter((z["kind"], z["enabled"], z["reason"]) for z in rows), flush=True
        )
    write(folder / "bend.csv", rows)


if __name__ == "__main__":
    pin()
    for option in sys.argv[1:]:
        {"test": test, "diagnose": diagnose}[option]()
