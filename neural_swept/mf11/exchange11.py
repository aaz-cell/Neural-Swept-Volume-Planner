"""Certificate-first exchange. Candidate generation, corrections and retries share the budget."""

from repair11 import *
import strip11


def seed(s, q, t, method, stat, trace=None):
    if method.startswith("strip_"):
        return strip11.prior(s, q, method[6:], stat)[0]
    if method.startswith("policy"):
        from predict11 import predict

        return predict(s, q, t, method, stat, trace)
    if method in ("elastic", "polish"):
        from elastic11 import propose

        return propose(s, q, t, method, stat, trace)
    if method.startswith("pose"):
        from pose11 import propose

        return propose(s, q, t, method, stat, trace)
    raise KeyError(method)


def settings(method):
    if method in (
        "base",
        "face",
        "reserve",
        "corridor",
        "insert",
        "split",
        "tight",
        "adapt",
        "critical",
        "bridge",
    ):
        return "none"
    if method in ["near", "full", "lazy", "risk", "wide"] or method.startswith("band"):
        return "strip_" + method
    if method.startswith(("policy", "pose", "elastic", "polish")):
        return method
    raise ValueError(method)


def plan(
    g,
    sc,
    conf,
    trace=None,
    *,
    solution=None,
    second=False,
    decide=None,
    correction=step,
    geometry=Solid,
    initial=None
):
    start = now()
    st = collections.Counter()
    name, q, t, o = sc
    n = len(t)
    body = partition(name)[0]
    s = geometry(body, g, None if g is not None else o, gate=conf.gate)
    if initial is None:
        c = coeff(q, t)
    else:
        # An inherited point-safe iterate may have non-global MINCO derivatives.
        # Keep its polynomial coefficients. Never infer a plan from knots alone.
        c = np.array(initial, copy=True, dtype=np.float64, order="C")
        if (
            conf.name != "fast_base"
            or c.shape != (len(t), 6, 3)
            or not np.isfinite(c).all()
        ):
            raise ValueError("unexpected handoff")
        from block import joints as join_at

        ep = join_at(c, t)
        bc = bc0(q)
        if (
            max(np.max(abs(ep[0, -1] - bc[3:])), np.max(abs(ep[1, 0] - bc[:3])))
            > 1.0e-7
        ):
            raise ValueError("handoff endpoints")
    J = None
    cache = np.empty((0, 13))
    evidence = [] if decide is not None else None
    why = "endpoint" if s.query(q[[0, -1]], 0.1)[:, 0].min() < SAFE else "init"
    proposal = settings(conf.name[5:])
    lo = hi = None
    if why == "init":
        for j in range(conf.steps + 1):
            if ms(start) > conf.cap:
                why = "timeout"
                break
            if s.counts()["pairs"] > conf.quota:
                why = "query"
                break
            tic = now()
            code, w, bounds, _ = s.check(c, t)
            st["area_ms"] += ms(tic)
            st["area_checks"] += 1
            if trace is not None:
                trace.append(
                    dict(
                        t=t.copy(),
                        c=c.copy(),
                        w=w.copy(),
                        code=code,
                        upper=bounds[1],
                        i=j,
                    )
                )
            if code == 1:
                tic = now()
                dyn = valid_dynamics(c, t)
                st["dyn_ms"] += ms(tic)
                why = "ok" if dyn else "dynamics"
                lo, hi = bounds[:2]
                if why == "ok" and (conf.pointgate or g is None):
                    tic = now()
                    passed, used = points(sc, c)
                    st["point_calls"] += used
                    st["point_ms"] += ms(tic)
                    if not passed:
                        why = "point_unresolved"
                break
            why = {
                -2: "invalid",
                -1: "unresolved",
                0: "overlap" if w[0] < 0 else "witness",
            }[code]
            if j == conf.steps or code == -2:
                break
            if ms(start) > conf.cap:
                why = "timeout"
                break
            if decide is not None and j > 0:
                if decide.consider(j, w, evidence, st, start, s):
                    why = "request_window"
                    break
            dynamic_grid = conf.name in ("fast_adapt", "fast_critical", "fast_bridge")
            if (
                j == 4 and conf.name in ("fast_insert", "fast_split", "fast_tight")
            ) or (dynamic_grid and j in (2, 5)):
                from knot11 import insert

                tic = now()
                if conf.name == "fast_split":
                    ids = np.arange(len(t))
                else:
                    state, w, bounds, codes = s.check(c, t, all_segments=True)
                    st["area_checks"] += 1
                    ids = np.flatnonzero(codes != 1)
                fraction = 0.5
                if dynamic_grid:
                    from knot11 import support

                    ids = ids[t[ids] >= 1.8]
                    if len(ids):
                        ids, fraction = support(s, c, t, ids, conf.name)
                if len(ids):
                    q, t, c = insert(q, t, c, ids, fraction)
                    st["inserted"] += len(ids)
                    sc = (name, q, t, o)
                    J = None
                    cache = np.empty((0, 13))
                    code, w, bounds, _ = s.check(c, t)
                    st["area_checks"] += 1
                    if trace is not None:
                        trace[-1].update(t=t.copy(), c=c.copy(), w=w.copy(), code=code)
                st["refit_ms"] += ms(tic)
            if proposal != "none" and j == conf.seed_at:
                tic = now()
                q1 = seed(s, q, t, proposal, st, trace)
                st["ribbon_ms"] += ms(tic)
                if (
                    q1.shape != q.shape
                    or not np.isfinite(q1).all()
                    or not np.array_equal(q1[[0, -1]], q[[0, -1]])
                ):
                    st["bad_proposal"] += 1
                elif np.max(abs(q1 - q)) > 1.0e-8:
                    c = coeff(q1, t)
                    st["steps"] += 1
                    st["jump"] += 1
                    cache = np.empty((0, 13))
                    continue
            tic = now()
            h = contacts(
                s, c, t, conf.band, conf.bins, conf.neighbors, conf.refine, conf.merge
            )
            if len(cache):
                h = np.vstack((h, refresh(s, c, cache)))
            if np.min(h[:, 0], initial=1) >= SAFE and w[ENTITY] != -10:
                h = np.vstack((w, h))
                st["new_witness"] += 1
                if conf.cache:
                    cache = np.vstack(
                        (
                            w,
                            cache[
                                ~(
                                    (cache[:, SEG] == w[SEG])
                                    & (abs(cache[:, TIME] - w[TIME]) < 1e-3)
                                )
                            ],
                        )
                    )[: conf.cache]
            st["events_ms"] += ms(tic)
            if trace is not None:
                trace[-1].update(h=h.copy())
            if not len(h):
                break
            if ms(start) > conf.cap:
                why = "timeout"
                break
            tic = now()
            if J is None:
                J = control(t)
            local = conf
            if conf.name in ("fast_corridor", "fast_reserve") and j >= 3:
                # Retain 90 mm acceptance. In narrow gaps trade surplus reserve for
                # feasibility and limit yaw/translation change to reduce switching.
                local = replace(conf, target=0.094, trust=0.065)
            if conf.name in ("fast_face", "fast_corridor"):
                from bundle11 import faces

                raw = len(h)
                h = faces(s, c, h)
                st["face_rows"] += len(h) - raw
            if (conf.name == "fast_tight" and j >= 4) or (
                dynamic_grid and st["inserted"]
            ):
                local = replace(conf, dynrow=True)
            c, a = correction(c, t, J, s, h, local, j=j)
            st["qp_ms"] += ms(tic)
            st["constraints"] += len(h)
            st["steps"] += 1
            for k in ("inner", "active", "rows"):
                st[k] += a[k]
            if decide is not None:
                evidence.append((w, h, a))
            if a["step_norm"] < 1e-9:
                why = "stalled"
                break
    if second and why == "ok":
        from hull11 import audit_hulls
        from block import joints

        tic = now()
        ep = joints(c, t)
        if (
            np.max(abs(ep[0, -1] - bc0(q)[3:])) > 1e-7
            or np.max(abs(ep[1, 0] - bc0(q)[:3])) > 1e-7
        ):
            why = "second_pva"
        elif g is None:
            raise ValueError("independent solid gate needs full geometry")
        else:
            result2, lo2, hi2, total2, extra = audit_hulls(g, body, c, t)
            st["dual_queries"] = total2
            st["dual_refined"] = extra
            if result2 != "ok":
                why = "second_" + result2
            else:
                lo = max(lo2, lo)
                hi = min(hi2, hi)
        st["dual_ms"] = ms(tic)
    counts = s.counts()
    queries = counts["pairs"] + int(st["point_calls"])
    dt = ms(start)
    if queries > conf.quota:
        why = "query"
    if dt > conf.cap:
        why = "timeout"
    result = dict(
        ms=dt,
        over=max(0.0, dt - conf.cap),
        reason=why,
        success=int(why == "ok"),
        wrong=0,
        audit_ms=0.0,
        queries=queries,
        area_lower=lo,
        area_upper=hi,
        **counts,
        **{
            k: st[k]
            for k in "steps dual_ms dual_queries dual_refined inserted refit_ms face_rows constraints active inner events_ms area_checks area_ms dyn_ms new_witness qp_ms ribbon_ms jump bad_proposal rows oracle_ms oracle_pairs passes touched point_ms point_calls inference feature_ms decoder_ms network_calls expand_dp".split()
        }
    )
    if decide is not None:
        result.update(decide.record)
    if why == "ok":
        tic = now()
        outcome, v = audit(g, sc, c)
        result.update(v, audit_ms=ms(tic))
        if outcome != "ok":
            result.update(
                success=0,
                reason="audit_" + outcome,
                wrong=int(
                    outcome in ["collision", "below90", "witness", "independent"]
                ),
            )
    if solution is not None and result["success"]:
        solution.update(coefficients=c, durations=t)
    return result, c if result["success"] else None
