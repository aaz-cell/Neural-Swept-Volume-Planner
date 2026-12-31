"""Remaining cases are a failure census, never a new generalization split."""

from exchange11 import *


def negative(local=True):
    field = "local_blocked" if local else "blocked"
    cuts = ("route_topology", "atlas_24_128", "atlas_48_256", "atlas_96_512")
    neg = {
        r["uid"] for t in cuts for r in read(OUT / (t + ".csv")) if r.get(field) == "1"
    }
    if local:
        neg.update(
            x["uid"] for x in read(OUT / "frozen.csv") if x["endpoint_bad"] == "1"
        )
    return neg


def sample(c, t, m=128):
    tt = (np.arange(m) / m * t[:, None]).reshape(-1)
    u = (basis(tt)[:, None, :] @ np.repeat(c, m, axis=0))[:, 0, :]
    return np.vstack((u, basis(t[-1]) @ c[-1]))


def residual(s, a):
    c = a["c"]
    t = a["t"]
    p = sample(c, t)
    values = s.query(p, 0.16)
    ix = values[:, 0].argmin()
    w = a["w"]
    grad = contacts(s, c, t, 0.115, 14, 4, 3, 0.12)
    vis = grad[grad[:, 0] < 0.1]
    model = {}
    if len(vis) > 0:
        G = adjoint(vis, control(t), s.radius)
        Y = G / np.linalg.norm(G, axis=1, keepdims=True).clip(min=1e-12)
        gap = 0.09 - vis[:, 0]
        # Convex combinations produce valid dual bounds even with soft rows:
        # max_i[b_i - G_i z] >= w^T b - ||sum_i w_i G_i||_{1,r}.
        r = np.minimum(0.22, 0.075 * np.minimum(t[1:], t[:-1]) ** 2).repeat(3)
        worst = np.max(gap - abs(G) @ r)
        model = dict(
            rows=len(vis),
            corr=float(max(0, -np.min(Y @ Y.T))),
            deficit=worst,
            invalid_row=int(worst > 0),
        )
    return dict(
        sample_d=float(values[ix, 0]),
        sample_arg=ix / (len(values) - 1),
        unsafe_samples=int((values[:, 0] < SAFE).sum()),
        area_upper=a["upper"],
        seg=int(w[SEG]),
        actual_witness=w[0] if w[1] != -10 else None,
        dt_min=t.min(),
        n=len(t),
        dynamic=metrics(c, t)["dynamic"],
        **model,
    )


def job(j):
    grid, data = load(j)
    rows = []
    curves = []
    for m, sc in data:
        uid = key(m)
        if uid not in remaining:
            continue
        s = Solid(partition(sc[0])[0], grid, gate=1)
        flow = []
        r, z = plan(grid, sc, cfg("fast_bridge", cap=np.inf, steps=16), trace=flow)
        rows.extend(
            dict(
                uid=uid,
                dataset=m["dataset"],
                map=m["map"],
                name=m["name"],
                round=x["i"],
                **residual(s, x),
            )
            for x in flow
        )
        history = rows[-len(flow) :]
        initial, stop, final = history[0], history[8], history[-1]
        curves.append(
            dict(
                uid=uid,
                name=sc[0],
                dataset=m["dataset"],
                map=m["map"],
                initial=initial["sample_d"],
                at8=stop["sample_d"],
                last=final["sample_d"],
                stop8=remaining[uid]["reason"],
                reason16=r["reason"],
                success16=r["success"],
                rounds=r["steps"],
                bad_row=stop.get("invalid_row", 0),
                dyn8=stop["dynamic"],
                colliding_at8=int(stop["sample_d"] < 0.0),
                near_at8=int(stop["sample_d"] >= 0.088),
                conflict=int(stop.get("corr", 0) > 0.8),
                interior=int(0.1 < stop["sample_arg"] < 0.9),
            )
        )
    return rows, curves


def main():
    global remaining
    neg = negative()
    remaining = {
        x["uid"]: x
        for x in read(OUT / "extra_original.csv")
        if x["method"] == "fast_bridge" and x["success"] == "0" and x["uid"] not in neg
    }
    print(len(remaining), flush=True)
    pairs = parallel(
        job,
        [
            j
            for j in old.spec()
            if any(e.startswith(f"{j[0]}.{j[1]}.") for e in remaining)
        ],
        4,
    )
    a = [e for r, v in pairs for e in v]
    assert len(a) == len(remaining)
    write(OUT / "residual_states.csv", [x for r, v in pairs for x in r])
    write(OUT / "residual_summary.csv", a)
    for (d,), p in list(group(a, "dataset").items()) + [(("all",), a)]:
        print(
            d,
            len(p),
            *[
                sum(z[k] for z in p)
                for k in [
                    "success16",
                    "bad_row",
                    "colliding_at8",
                    "near_at8",
                    "conflict",
                    "interior",
                ]
            ],
            sum(z["dyn8"] > 1 for z in p),
            collections.Counter(z["reason16"] for z in p),
        )


if __name__ == "__main__":
    main()
