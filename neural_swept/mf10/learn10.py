from oracle10 import *
from torch import nn
import torch.nn.functional as F


def pack(st, rel=True, global_frame=False):
    # Common frame, no generator or outcome fields. Each support pools the unordered event set.
    name, q, t, o = st.sc
    a = st.a
    ids = st.l.ids
    R = st.R
    fr = rot(0 if global_frame else q[0, 2])
    p = at(st.c, a)
    vel = at(st.c, a, 1)
    g = st.l.grad(a).reshape(len(a), -1, 3)
    g[:, :, :2] = g[:, :, :2] @ fr
    g[:, :, 2] /= R
    n = len(a)
    norm = np.linalg.norm(g.reshape(n, -1), axis=1)
    times = np.r_[0, t.cumsum()]
    tm = times[a[:, 22].astype(int)] + a[:, 7]
    tc = now()
    if rel:
        unit = g.reshape(n, -1) / np.maximum(1e-9, norm[:, None])
        K = (-unit @ unit.T).clip(0, 1)
        overlap = (np.linalg.norm(g, axis=2) > 0.03).astype(float)
        W = K * np.exp(-abs(tm[:, None] - tm) / t.mean()) * ((overlap @ overlap.T) > 0)
        feedback = np.c_[
            K.max(1),
            K.mean(1),
            W.max(1),
            W @ (0.096 - a[:, 8]).clip(0) / R,
            W @ (a[:, 11:13] @ fr),
        ]
    else:
        feedback = np.zeros((n, 6))
    conflict_ms = elapsed(tc)
    x = np.c_[
        a[:, 8] / R,
        (0.09 - a[:, 8]).clip(0) / R,
        tm / times[-1],
        a[:, 11:13] @ fr,
        (a[:, 9:11] - p[:, :2]) @ fr / R,
        (o[a[:, 0].astype(int)] - p[:, :2]) @ fr / R,
        a[:, 15] / R,
        norm,
        vel[:, :2] @ fr,
        vel[:, 2],
        feedback,
    ]
    c = st.c[ids]
    yaw = c[:, 0, 2] - (0 if global_frame else q[0, 2])
    foot = partition(name)[0]
    ma = np.linalg.norm(g, axis=2).T
    w = ma / np.maximum(1e-9, ma.sum(1, keepdims=True))
    grad = np.einsum("ij,ijk,i->jk", np.ones_like(ma.T), g, (0.096 - a[:, 8]).clip(0))
    support = np.c_[
        times[ids] / times[-1],
        c[:, 1, :2] @ fr,
        c[:, 1, 2],
        np.sin(yaw),
        np.cos(yaw),
        st.lin[2][::3] / R,
        np.tile(np.r_[np.ptp(foot, axis=0) / R, R], (len(ids), 1)),
        grad / R,
        ma.max(1),
        np.log1p(len(ids)) * np.ones(len(ids)),
    ]
    return x.astype("f"), support.astype("f"), w.astype("f"), fr, conflict_ms


def saved(tag):
    for p in sorted((O / tag).glob("*.pkl")):
        yield pickle.loads(p.read_bytes())


def dataset10(tag):
    sets = []
    records = []
    for rows, labs, sc, c, a in saved(tag):
        if not labs:
            continue
        st = State(sc, c, a)
        x, s, w, fr, _ = pack(st)
        y = []
        for key in [1, 2, 3]:
            z = np.stack([l[key].reshape(-1, 3) for l in labs])
            z[:, :, :2] = z[:, :, :2] @ fr
            y.append((z / st.lin[2][::3, None]).clip(-1, 1))
        y = np.stack(y).astype("f")
        vec = y[1].reshape(y.shape[1], -1)
        u = vec / np.linalg.norm(vec, axis=1, keepdims=True).clip(1e-7)
        records.append(
            dict(
                seed=rows[0]["seed"], modes=len(vec), mincos=(u @ u.T).min(), name=sc[0]
            )
        )
        sets.append((x, s, w, y))
    write(tag + "_modes", records)
    return sets


def batch10(rows, target):
    # Buckets share padded dimensions only within a mini-batch.
    b = len(rows)
    m = max(len(v[0]) for v in rows)
    n = max(len(v[1]) for v in rows)
    h = max(len(v[3][target]) for v in rows)
    x = np.zeros((b, m, 20), "f")
    s = np.zeros((b, n, 15), "f")
    w = np.zeros((b, n, m), "f")
    y = np.zeros((b, h, n, 3), "f")
    mask = np.zeros((b, n), "f")
    valid = np.zeros((b, h), bool)
    for j, (a, c, p, t) in enumerate(rows):
        x[j, : len(a)] = a
        s[j, : len(c)] = c
        w[j, : len(c), : len(a)] = p
        y[j, : t.shape[1], : len(c)] = t[target]
        mask[j, : len(c)] = 1
        valid[j, : t.shape[1]] = 1
    return tuple(map(torch.from_numpy, (x, s, w, y, mask, valid)))


configs = {
    "C3": (0, 1, 1),
    "C4": (1, 1, 1),
    "C5": (2, 1, 1),
    "C6": (2, 2, 1),
    "Four": (2, 4, 1),
    "Initial": (2, 1, 0),
    "Final": (2, 1, 2),
}


def build(net, k):
    return nn.ModuleDict(
        {
            "event": nn.Sequential(nn.Linear(20, 32), nn.SiLU()),
            "out": nn.Sequential(
                nn.Linear(15 + (20 if net == 0 else 32), 64),
                nn.SiLU(),
                nn.Linear(64, 32),
                nn.SiLU(),
                nn.Linear(32, k * 4),
            ),
        }
    )


def loss(net, kind, k, b):
    x, s, w, y, mask, valid = b
    if kind < 2:
        x = x.clone()
        x[:, :, 14:] = 0
    feat = w @ (net["event"](x) if kind else x)
    out = (
        net["out"](torch.cat((s, feat), 2)).reshape(*s.shape[:2], k, 4).transpose(1, 2)
    )
    pred = out[:, :, :, :3].tanh()
    err = ((pred[:, :, None] - y[:, None]).square().mean(-1) * mask[:, None, None]).sum(
        -1
    ) / mask.sum(-1)[:, None, None]
    # Single candidate uses first verified teacher. Set-valued supervision for multiple hypotheses.
    if k == 1:
        return err[:, 0, 0].mean()
    score = (out[:, :, :, 3] * mask[:, None]).sum(-1) / mask.sum(-1)[:, None]
    return (
        (err.min(1).values * valid).sum() / valid.sum()
        + 0.25 * err[:, :, 0].min(1).values.mean()
        + 0.05 * F.cross_entropy(score, err[:, :, 0].detach().argmin(1))
    )


def train(job):
    name, seed = job
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    kind, k, target = configs[name]
    net = build(kind, k)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    best = np.inf
    log = []
    for ep in range(18):
        errs = []
        for ids in np.array_split(
            rng.permutation(len(trainset)), max(1, len(trainset) // 40)
        ):
            b = batch10([trainset[j] for j in ids], target)
            v = loss(net, kind, k, b)
            opt.zero_grad()
            v.backward()
            opt.step()
            errs.append(v.item())
        with torch.no_grad():
            val = np.mean(
                [
                    loss(net, kind, k, batch10(validset[j : j + 40], target)).item()
                    for j in range(0, len(validset), 40)
                ]
            )
        log.append(dict(name=name, seed=seed, epoch=ep, train=np.mean(errs), val=val))
        if val < best:
            best = val
            np.savez(ROOT / f"{name}-{seed}.npz", **weights(net))
    return log


if __name__ == "__main__":
    trainset = dataset10("train")
    validset = dataset10("val")
    print(len(trainset), len(validset), flush=True)
    if "--smoke" in sys.argv:
        for name, (kind, k, target) in configs.items():
            print(
                name,
                loss(build(kind, k), kind, k, batch10(trainset[:7], target)).item(),
            )
    else:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(7) as pool:
            write(
                "training",
                [
                    r
                    for log in pool.map(train, it.product(configs, [1001, 1002, 1003]))
                    for r in log
                ],
            )
