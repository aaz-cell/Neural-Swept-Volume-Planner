"""LCDE. Supervise per-contact multipliers and unroll projected ascent in padded QPs."""

from dual6 import *
import sys, pickle, torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(1)


def data(split):
    return [
        r
        for p in sorted((out / split).glob("*.pkl"))
        for r in pickle.loads(p.read_bytes())["trace"]
    ]


def packs(rows):
    ordered = sorted(rows, key=lambda r: (len(r["b"]) // 6, len(r["r"])))
    groups = []
    for i in range(0, len(rows), 64):
        a = ordered[i : i + 64]
        pad = lambda xs: torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(x, dtype=torch.float32) for x in xs], batch_first=True
        )
        n = max(len(r["r"]) for r in a)
        G = pad([np.pad(r["G"], ((0, 0), (0, n - len(r["r"])))) for r in a])
        X, b, r = [pad([d[k] for d in a]) for k in ("X", "b", "r")]
        ys, zs = [pad([d["teacher"][k] for d in a]) for k in ("ys", "zs")]
        mask = pad([np.ones(len(d["b"])) for d in a])
        groups.append((X, G, b, r, ys, zs, mask))
    return groups


class LCDE(nn.Module):
    def __init__(self, key):
        super().__init__()
        self.key = key
        self.register_buffer("mean", torch.zeros(28))
        self.register_buffer("std", torch.ones(28))
        self.first = nn.Linear(28, 32)
        self.head = nn.Sequential(
            nn.Linear(64 if key == "N4" else 32, 32), nn.SiLU(), nn.Linear(32, 1)
        )

    def forward(self, x, mask):
        a = x[:, :, 27]
        h = F.silu(self.first(((x - self.mean) / self.std).clamp(-6, 6)))
        if self.key == "N4":
            pooled = (h * mask[:, :, None]).sum(1, keepdim=True) / mask.sum(1)[
                :, None, None
            ]
            h = torch.cat([h, pooled.expand_as(h)], 2)
        v = self.head(h).squeeze(-1)
        if self.key == "N3":
            a = 0.85 * x[:, :, 24] * x[:, :, 19] + (1 - x[:, :, 24]) * a
        y = F.softplus(v) if self.key == "N1" else (a + v).relu()
        return y * mask


def loss6(net, batch):
    x, G, b, r, y, z, mask = batch
    h = net(x, mask)
    d = mask.sum()
    mv = lambda A, v: torch.bmm(A, v.unsqueeze(-1)).squeeze(-1)
    recover = lambda a: mv(G.transpose(1, 2), a).clamp(-r, r)
    p = recover(h)
    slack = b - mv(G, p)

    def dualval(w, v):
        return (b * w - 0.0025 * w.square()).sum(1) + (
            0.5 * v.square() - v * mv(G.transpose(1, 2), w)
        ).sum(1)

    alpha = 1 / (G.abs().sum(1).amax(1) * G.abs().sum(2).amax(1) + 0.005)
    w = h
    for _ in range(3):
        w = (w + alpha[:, None] * (b - mv(G, recover(w)) - 0.005 * w)).relu()
    scale = (r > 0).sum()
    terms = torch.stack(
        [
            F.smooth_l1_loss(h, y, reduction="sum") / d,
            ((p - z) ** 2).sum() * 40 / scale,
            ((0.005 * h - slack.relu()) ** 2).sum() * 5 / d,
            (dualval(y, z) - dualval(h, p)).sum() / d,
            ((recover(w) - z) ** 2).sum() * 50 / scale,
        ]
    )
    return terms


def train(key, N, small=False):
    torch.manual_seed(606)
    rows = data("smoke" if small else "train")
    if key == "Aug":
        rows += data("augment")
    tr = packs(rows)
    val = packs(data("smoke" if small else "val"))
    x = np.concatenate([d["X"] for d in rows])
    net = LCDE(key)
    net.mean.copy_(torch.tensor(x.mean(0)))
    net.std.copy_(torch.tensor(x.std(0).clip(0.01)))
    if key == "Aug":
        net.load_state_dict(torch.load(models6 / "N2.pt", weights_only=True))
    opt = torch.optim.AdamW(net.parameters(), lr=0.001 if key == "Aug" else 0.003)
    best = np.inf
    curve = []
    pre = "smoke" if small else key
    path = models6 / (pre + ".ckpt")
    if path.exists():
        state = torch.load(path, weights_only=True)
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        curve = state["curve"]
        best = state["best"]
    weights = torch.tensor(
        dict(
            Dual=[1, 0, 0, 0, 0],
            Primal=[1, 1, 0, 0, 0],
            KKT=[1, 1, 1, 0, 0],
            Gap=[1, 1, 1, 1, 0],
        ).get(key, [1] * 5),
        dtype=torch.float32,
    )
    for epoch in range(len(curve), N):
        for j in np.random.default_rng(6000 + epoch).permutation(len(tr)):
            opt.zero_grad()
            v = loss6(net, tr[j])
            (v @ weights).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3)
            opt.step()
        with torch.no_grad():
            scores = torch.stack([loss6(net, b) for b in val]).mean(0)
        score = float(scores @ weights)
        curve.append(scores.tolist())
        if score < best:
            best = score
            torch.save(net.state_dict(), models6 / (pre + ".pt"))
        torch.save(
            dict(model=net.state_dict(), opt=opt.state_dict(), best=best, curve=curve),
            path.with_suffix(".tmp"),
        )
        path.with_suffix(".tmp").replace(path)
    net.load_state_dict(torch.load(models6 / (pre + ".pt"), weights_only=True))
    np.savez(
        models6 / (pre + ".npz"), **{k: v.numpy() for k, v in net.state_dict().items()}
    )
    (models6 / (pre + ".json")).write_text(json.dumps(curve))
    print(pre, len(rows), len(curve), best, flush=True)


def loadall(keys=("N1", "N2", "N3", "N4", "Dual", "Primal", "KKT", "Gap", "Aug")):
    tables = {k: dict(np.load(models6 / (k + ".npz"))) for k in keys}

    def predict(key, X, G, an, warm):
        t = tables[key]
        h = np.clip((X.astype("f") - t["mean"]) / t["std"], -6, 6)
        for layer in ["first", "head.0", "head.2"]:
            h = h @ t[layer + ".weight"].T + t[layer + ".bias"]
            if layer != "head.2":
                h = h / (1 + np.exp(-h.clip(-70, 70)))
            if key == "N4" and layer == "first":
                h = np.c_[h, np.broadcast_to(h.mean(0), h.shape)]
        v = h[:, 0].astype(float)
        return (
            np.logaddexp(0, v)
            if key == "N1"
            else np.maximum(0, (warm if key == "N3" else an) + v)
        )

    return predict


def evaluate():
    fn = loadall()
    rows = []
    examples = []
    for item in data("test"):
        G, b, r = [item[k] for k in ("G", "b", "r")]
        teacher = item["teacher"]
        ys, zs = teacher["ys"], teacher["zs"]
        an = analytic(G, b)
        h = item["h"]
        warm = 0.85 * h[:, 5] * h[:, 0] + (1 - h[:, 5]) * an
        for key in "N0 N1 N2 N3 N4 Dual Primal KKT Gap Aug".split():
            y = an if key == "N0" else fn(key, item["X"], G, an, warm)
            for steps in [0, 10]:
                u, _ = pg(G, b, r, y, steps)
                z = recover(G, u, r)
                rows.append(
                    dict(
                        scene=item["scene_id"],
                        k=item["k"],
                        model=key,
                        steps=steps,
                        lambda_mae=abs(ys - u).mean(),
                        z_mae=abs(z - zs).mean(),
                        **residual(G, b, r, u, z)
                    )
                )
            if key == "N2":
                examples.extend(
                    [dict(true=tr, pred=p, corrected=v) for tr, p, v in zip(ys, y, u)]
                )
    save6("accuracy", rows)
    save6("scatter", examples)


if __name__ == "__main__":
    if sys.argv[1] == "eval":
        evaluate()
    elif sys.argv[1] == "smoke":
        train("N2", 2, True)
    else:
        for k in sys.argv[2:]:
            train(k, int(sys.argv[1]))
