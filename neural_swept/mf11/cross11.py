"""Factorial ablation. Same QP, duration, knot support and verification gates.
Geometry used to propose rows and access to a failed proof are separate switches.
A point-only proposal can never bypass the closed-region gate.
"""

from repair11 import *
from trial11 import check_lock
from run11 import summary

STYLES = ("proxy", "proxy_cut", "solid", "solid_cut", "escalate")


def cross(g, sc, style, cap=35.0, trace=None):
    start = now()
    assert style in STYLES
    name, q, t, o = sc
    config = cfg("fast_base")
    b = partition(name)[0]
    s = Solid(b, g, gate=1)
    proposal = s if style.startswith("solid") else Solid(b, dots=o, gate=1)
    feedback = style.endswith("_cut") or style == "escalate"
    v = collections.Counter()
    c = coeff(q, t)
    cache = np.empty((0, 13))
    J = None
    why = "endpoint" if min(s.query(q[[0, -1]], 0.1)[:, 0]) < SAFE else ""
    lo = hi = None
    if not why:
        for j in range(config.steps + 1):
            if ms(start) > cap:
                why = "timeout"
                break
            tic = now()
            status, w, score, _ = s.check(c, t)
            v["area_ms"] += ms(tic)
            v["area_checks"] += 1
            why = {-2: "invalid", -1: "unresolved", 0: "witness", 1: "ok"}[status]
            if trace is not None:
                trace.append(dict(i=j, c=c.copy(), t=t.copy(), w=w.copy(), code=status))
            if status == -2:
                break
            tic = now()
            h = contacts(
                proposal,
                c,
                t,
                config.band,
                config.bins,
                config.neighbors,
                config.refine,
                config.merge,
            )
            if len(cache):
                h = np.vstack((h, refresh(s, c, cache)))
            v["events_ms"] += ms(tic)
            ready = np.min(h[:, 0], initial=config.band) >= SAFE
            # An actual point pass is measured at all proposed terminations, including
            # the last step. The true-area test has already been run on that same c.
            if ready or status == 1 or j == config.steps:
                tic = now()
                passed, cost = points(sc, c)
                v["point_calls"] += cost
                v["point_ms"] += ms(tic)
                v["point_checks"] += 1
                if passed:
                    if v["point_ok"] == 0:
                        v["first_leak"] = int(status == 0)
                        v["first_pending"] = int(status < 0)
                    v["point_ok"] += 1
                    v["point_leak"] += int(status == 0)
                if status == 1:
                    lo, hi = score[:2]
                    tic = now()
                    valid = valid_dynamics(c, t)
                    v["dyn_ms"] += ms(tic)
                    if not valid:
                        why = "dynamics"
                    elif not passed:
                        why = "point_unresolved"
                    break
            if j == config.steps:
                break
            if ready:
                # The no-feedback control stops when its proxy is clear and the full
                # verifier disagrees. Every other operation is the same in the four arms.
                if not feedback or w[ENTITY] == -10:
                    break
                if style == "escalate" and proposal is not s:
                    v["proxy_queries"] = proposal.counts()["pairs"]
                    proposal = s
                    v["escalations"] += 1
                    tic = now()
                    h = contacts(
                        s,
                        c,
                        t,
                        config.band,
                        config.bins,
                        config.neighbors,
                        config.refine,
                        config.merge,
                    )
                    v["events_ms"] += ms(tic)
                h = np.vstack((w, h))
                v["new_witness"] += 1
                cache = np.vstack(
                    (
                        w,
                        cache[
                            ~(
                                (cache[:, SEG] == w[SEG])
                                & (abs(cache[:, TIME] - w[TIME]) < 1.0e-3)
                            )
                        ],
                    )
                )[:16]
            if not len(h):
                break
            if trace is not None:
                trace[-1]["h"] = h.copy()
            if ms(start) > cap:
                why = "timeout"
                break
            tic = now()
            if J is None:
                J = control(t)
            c, info = step(c, t, J, s, h, config, j=j)
            v["qp_ms"] += ms(tic)
            v["steps"] += 1
            v["constraints"] += len(h)
            v["active"] += info["active"]
            if info["step_norm"] < 1.0e-9:
                why = "stalled"
                break
    if proposal is not s:
        v["proxy_queries"] = proposal.counts()["pairs"]
    elapsed = ms(start)
    if elapsed > cap:
        why = "timeout"
    counts = s.counts()
    r = dict(
        reason=why,
        success=int(why == "ok"),
        wrong=0,
        ms=elapsed,
        audit_ms=0.0,
        over=max(0.0, elapsed - cap),
        queries=counts["pairs"] + int(v["proxy_queries"]) + int(v["point_calls"]),
        area_lower=lo,
        area_upper=hi,
        **counts,
        **{
            k: v[k]
            for k in "point_checks point_calls proxy_queries point_ok point_leak first_leak first_pending steps area_ms area_checks events_ms qp_ms point_ms dyn_ms new_witness constraints active escalations".split()
        },
    )
    if r["success"]:
        tic = now()
        other, values = audit(g, sc, c)
        r.update(values, audit_ms=ms(tic))
        if other != "ok":
            r.update(
                reason="audit_" + other,
                success=0,
                wrong=int(other in ("witness", "independent")),
            )
    return r, c if r["success"] else None


def inputs(split):
    if split == "unseen":
        from bracket11 import heldout, cache, load_new

        for i, job in enumerate(heldout()):
            g, _ = load_new(job)
            yield i, g, cache(job)
        return
    allowed = {
        e["uid"]
        for e in read(OUT / "frozen.csv")
        if e["front"] == "repair" and (split == "original" or e["dev"] == "1")
    }
    for i, j in enumerate(old.spec()):
        if split == "dev" and j[0] == "barn" and j[1] % 5 != 2:
            continue
        g, data = load(j)
        yield i, g, [(dict(m, uid=key(m)), sc) for m, sc in data if key(m) in allowed]


def run(split):
    check_lock()
    assert split in ("dev", "original", "unseen")
    cpu = pin()
    tag = "cross_" + split
    root = OUT / tag
    cfgpath = root / "settings.json"
    config = dict(split=split, cap=35.0, steps=8, cpu=cpu, styles=list(STYLES))
    if cfgpath.exists():
        assert json.loads(cfgpath.read_text()) == config
    dump(cfgpath, config)
    rows = []
    warm = False
    for i, g, cases in inputs(split):
        path = root / f"{i}.csv"
        if not path.exists():
            out = []
            for m, sc in cases:
                if sc is None:
                    continue
                if not warm:
                    for k in STYLES:
                        cross(g, sc, k)
                    warm = True
                for k in np.random.default_rng(
                    113300 + i * 100 + int(m["id"])
                ).permutation(STYLES):
                    r, c = cross(g, sc, k)
                    assert r["steps"] <= 8 and (c is not None) == bool(r["success"])
                    if c is not None:
                        assert r["lower"] >= SAFE and r["point_ok"] and r["ms"] <= 35.0
                    out.append(
                        dict(
                            uid=m["uid"],
                            method=str(k),
                            dataset=m["dataset"],
                            map=m["map"],
                            name=m["name"],
                            **r,
                        )
                    )
            write(path, out)
        rows.extend(read(path))
        if i % 25 == 0 or i >= 300:
            print(i, len(rows), flush=True)
    assert (
        len(rows) == len(STYLES) * {"dev": 327, "original": 3050, "unseen": 833}[split]
    )
    write(OUT / (tag + ".csv"), rows)
    summary(rows)


if __name__ == "__main__":
    for split in sys.argv[1:]:
        run(split)
