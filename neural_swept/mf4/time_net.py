"""Offline interpolation through 33 exact body distances. No gradient through polygon SDF."""

from data4 import *
import torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(1)


def tensor(split):
    a = data(split)
    i = a["ok"]
    return [
        torch.as_tensor(a[k][i], dtype=torch.float32)
        for k in ["s", "curve", "d", "u", "tied"]
    ]


def net(key):
    return nn.Sequential(nn.Linear(10, 24), nn.SiLU(), nn.Linear(24, 12))


def predict(model, s, key):
    b, j = s.min(1)
    i = j.clamp(1, 7)
    ix = torch.arange(len(j))
    l = s[ix, i - 1]
    r = s[ix, i + 1]
    off = ((l - r) * 0.5 / (l + r - 2 * b).clamp_min(1e-7)).clamp(-0.5, 0.5) * (
        (j > 0) & (j < 8)
    )
    v = model(torch.cat([12 * (s - b[:, None]), j[:, None] / 8], 1))
    d = b + 0.01 * v[:, 0]
    sd = 0.005 * F.softplus(v[:, 1])
    st = 0.05 * F.softplus(v[:, 2])
    if key == "A":
        t = v[:, 3].sigmoid()[:, None]
    elif key == "C":
        t = (v[:, 4:].argmax(1) + v[:, 3].sigmoid())[:, None] / 8
    elif key == "D":
        t = (s.topk(3, largest=False).indices + v[:, 3:6]) / 8
    else:
        t = (j + (off if key == "E" else 0) + v[:, 3])[:, None] / 8
    return d, t.clamp(0, 1), sd, st, v


def objective(model, key, a):
    s, c, y, u, tie = a
    d, t, sd, st, v = predict(model, s, key)
    i = (t * 32).long().clamp_max(31)
    at = torch.lerp(c.gather(1, i), c.gather(1, i + 1), t * 32 - i)
    # Equivalent times supervised by distance alone.
    err = (at - y[:, None]).relu()
    td = (t - u[:, None]).abs()
    best = (td * (1 - tie[:, None]) + 5 * err).min(1).values
    e = d - y
    loss = (
        best.mean()
        + 3 * err.min(1).values.mean()
        + 4 * e.abs().mean()
        + 8 * e.relu().square().mean()
    )
    loss += (
        0.2
        * (
            (sd - e.detach().abs()).abs() * 8
            + (st - td[:, 0].detach()).abs() * (1 - tie)
        ).mean()
    )
    if key == "C":
        loss += (
            F.cross_entropy(v[:, 4:], (u * 8).long().clamp_max(7), reduction="none")
            * (1 - tie)
        ).mean() * 0.1
        loss += (
            0.03
            * (
                (v[:, 3].sigmoid() - (u * 8 - (u * 8).floor().clamp_max(7))).abs()
                * (1 - tie)
            ).mean()
        )
    return loss


def train(key, epochs):
    torch.manual_seed(477)
    tr, val = tensor(0), tensor(1)
    m = net(key)
    op = torch.optim.AdamW(m.parameters(), lr=0.006)
    last = M4 / (key + ".ckpt")
    best = 1e9
    start = 0
    curve = []
    if last.exists():
        ck = torch.load(last, weights_only=True)
        m.load_state_dict(ck["model"])
        op.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["rng"])
        best = ck["best"]
        curve = ck["curve"]
        start = len(curve)
    for epoch in range(start, epochs):
        for g in op.param_groups:
            g["lr"] = 0.006 * (1 - epoch / epochs) + 0.0003
        for ix in torch.randperm(len(tr[0])).split(2048):
            loss = objective(m, key, [x[ix] for x in tr])
            op.zero_grad()
            loss.backward()
            op.step()
        with torch.no_grad():
            score = objective(m, key, val).item()
        curve.append(score)
        if score < best:
            best = score
            torch.save(m.state_dict(), M4 / (key + ".pt"))
        torch.save(
            dict(
                model=m.state_dict(),
                opt=op.state_dict(),
                curve=curve,
                best=best,
                rng=torch.get_rng_state(),
            ),
            last.with_suffix(".tmp"),
        )
        last.with_suffix(".tmp").replace(last)
    m.load_state_dict(torch.load(M4 / (key + ".pt"), weights_only=True))
    s, _, y, u, tie = tensor(2)
    with torch.no_grad():
        d, t, sd, st, _ = predict(m, s, key)
        ok = tie == 0
        mult = [
            float(torch.quantile((y - d).abs() / sd.clamp_min(0.0001), 0.95)),
            float(
                torch.quantile((t[ok, 0] - u[ok]).abs() / st[ok].clamp_min(0.001), 0.95)
            ),
        ]
    np.savetxt(
        M4 / (key + ".txt"),
        np.r_[
            np.concatenate([p.detach().numpy().ravel() for p in m.parameters()]), mult
        ],
    )
    print(key, best, mult, flush=True)


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]))
