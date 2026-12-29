"""Online-only features. Labels and reference trajectories never enter encode()."""

from repair import *


def context(scene, c, a):
    name, q, t, o = scene
    poly = partition(name)[0]
    radius = np.linalg.norm(poly, axis=1).max()
    ids = np.arange(1, len(t))
    R = rot(-q[ids, 2])
    local = (R @ (o[None] - q[ids, None, :2]).transpose(0, 2, 1)).transpose(0, 2, 1)
    dist = np.linalg.norm(local, axis=2)
    left, right = [
        np.where(sign * local[:, :, 1] > 0, dist, 3).min(1).clip(0, 3)
        for sign in [1, -1]
    ]
    v = c[1:, 1]
    acc = 2 * c[1:, 2]
    rel = q[1:-1] - q[0]
    u = np.c_[
        ids / len(t),
        np.sin(rel[:, 2]),
        np.cos(rel[:, 2]),
        rel[:, :2] @ rot(q[0, 2]) / len(t),
        (R @ v[:, :2, None])[:, :, 0],
        v[:, 2],
        (R @ acc[:, :2, None])[:, :, 0],
        acc[:, 2],
        left,
        right,
        t[1:],
        np.linalg.norm(c[1:, 3], axis=1),
        1.25 - np.linalg.norm(v[:, :2], axis=1),
    ]
    d = a[:, 8]
    b = np.maximum(0.09 - d, 0)
    g = a[:, 13:15] @ rot(q[0, 2])
    conflict = 1 - np.linalg.norm(g.sum(0)) / max(len(a), 1)
    glob = np.r_[
        np.ptp(poly, axis=0),
        radius,
        np.log1p(len(t)),
        np.log1p(len(o)),
        np.log1p(len(a)),
        len(np.unique(a[:, 22])) / len(t),
        b.max(initial=0),
        np.linalg.norm(b),
        conflict,
        left.min(),
        right.min(),
        np.abs(v[:, 2]).max(),
        np.abs(acc).max(),
        np.mean(t),
        len(np.unique(a[:, 0])) / len(o),
    ]
    return u, glob, radius


def encode(scene, c, a, lift, ctx, graph=True):
    name, q, t, o = scene
    u, glob, radius = ctx
    ids = lift.ids
    J = lift.grad(a).reshape(len(a), len(ids), 3)
    J[:, :, :2] = np.einsum("mni,nij->mnj", J[:, :, :2], rot(q[ids, 2]))
    J[:, :, 2] /= radius
    b = 0.096 - a[:, 8]
    norm = np.linalg.norm(J, axis=2)
    cap = 0.16 * abs(J).sum((1, 2))
    agg = (J * b[:, None, None].clip(0)).sum(0)
    ratio = np.linalg.norm(agg) / (1e-8 + (norm * b[:, None].clip(0)).sum())
    f = np.r_[
        glob,
        len(ids) / len(t),
        len(lift.blocks) / len(t),
        ratio,
        (b - cap).max(initial=0),
        np.mean(cap) if len(a) else 0,
        np.linalg.norm(agg),
        np.log1p(len(ids)),
        ids.min() / len(t),
        ids.max() / len(t),
    ]
    if not graph:
        return f
    aidx = a[:, 22].astype(int)
    p = (basis(a[:, 7])[:, None, :] @ c[aidx])[:, 0]
    rotp = rot(-p[:, 2])

    def local(v):
        return (rotp @ v[:, :, None])[:, :, 0]

    contacts = np.c_[
        b,
        a[:, 8],
        aidx / len(t),
        local(a[:, 9:11] - p[:, :2]),
        local(a[:, 11:13]),
        a[:, 15] / radius,
        a[:, 8] < 0,
        cap,
    ]
    prior = (
        (J * (b.clip(0) / np.maximum((norm**2).sum(1), 0.03))[:, None, None])
        .sum(0)
        .clip(-0.16, 0.16)
    )
    support = np.c_[
        u[ids - 1],
        agg,
        norm.max(0, initial=0),
        norm.sum(0),
        prior,
        np.tile(glob, (len(ids), 1)),
    ]
    timing = aidx + a[:, 7] / t[aidx]
    edges = np.concatenate(
        [J, norm[:, :, None], np.tanh((timing[:, None] - ids) / 3)[:, :, None]], axis=2
    )
    return dict(
        f=f, u=support, v=contacts, e=edges, b=b, ids=ids, rad=radius, prior=prior
    )


def localize(x, scene, g, back=False):
    z = x.copy()
    ang = scene[1][g["ids"], 2]
    z[..., :2] = np.einsum("nij,...nj->...ni", rot(ang if back else -ang), x[..., :2])
    z[..., 2] *= 1 / g["rad"] if back else g["rad"]
    return z


def sample(path):
    d = json.loads(path.read_text())
    scene = d["name"], np.array(d["q"]), np.array(d["t"]), np.array(d["o"])
    a = np.array(d["a"]).reshape(-1, 23)
    t = scene[2]
    c = spline(t, bc0(scene[1]), scene[1][1:-1], False)[0]
    ctx = context(scene, c, a)
    r = {x["key"]: x for x in d["rows"]}
    X = []
    Y = []
    for w in range(10):
        l = Lift(t, windows(a, t, w))
        X.append(encode(scene, c, a, l, ctx, False))
        z = r[f"W{w}_zero"]
        Y.append(
            [
                z["success"],
                np.log1p(z["ms"]),
                np.log1p(z["jerk"]),
                z["lower"],
                z["success"] and z["ms"] <= 20,
            ]
        )
        if w == 1:
            g = encode(scene, c, a, l, ctx)
    labels = [
        localize(np.array(d["aux"][k]["x"]), scene, g)
        for k in r
        if k.startswith("W1_") and r[k]["success"]
    ]
    g.update(X=np.array(X), Y=np.array(Y), labels=labels)
    return g


def samples(split):
    return [sample(p) for p in sorted((O / split).glob("*.json"))]
