"""二维局部轮廓编码与直接双距离解码。训练和推理均不读瞬时 SDF 特征。"""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from multidata import polys, names, poses, features


def patches(p):
    # 等弧长采样后 FPS 分区。各区用相对位置、边法线和代表点位置编码。
    edges = np.roll(p, -1, axis=0) - p
    length = np.linalg.norm(edges, axis=1)
    arc = np.r_[0, length.cumsum()]
    t = np.arange(256) * arc[-1] / 256
    i = np.searchsorted(arc, t, side="right") - 1
    unit = edges[i] / length[i, None]
    x = p[i] + unit * (t - arc[i])[:, None]
    centers = [x[0]]
    for _ in range(7):
        d = ((x[:, None] - centers) ** 2).sum(2)
        centers.append(x[d.min(1).argmax()])
    centers = np.array(centers)
    ids = ((x[:, None] - centers) ** 2).sum(2).argmin(1)
    return np.c_[centers[ids], x - centers[ids], unit[:, 1], -unit[:, 0]], ids


class Direct(nn.Module):
    def __init__(self):
        super().__init__()
        a, ids = zip(*(patches(p) for p in polys))
        self.register_buffer("points", torch.tensor(np.stack(a), dtype=torch.float32))
        # 固定轮廓，提前构造各区点索引，用重复点补齐以做 max pooling。
        groups = [
            np.flatnonzero(row == k) + j * 256
            for j, row in enumerate(ids)
            for k in range(8)
        ]
        self.register_buffer(
            "index",
            torch.tensor(
                np.stack([np.resize(g, max(map(len, groups))) for g in groups])
            ),
        )
        self.encoder = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 16))
        self.project = nn.Linear(8 * 16, 96)
        self.input = nn.Linear(10, 96, bias=False)
        self.decoder = nn.Sequential(
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, 2),
        )

    def codes(self):
        h = self.encoder(self.points).flatten(0, 1)
        return self.project(h[self.index].amax(1).reshape(4, -1))

    def forward(self, z, ids):
        return self.decoder(self.input(z * 4) + self.codes()[ids]) * 0.1

    def export(self, path):
        with path.open("w") as f:
            print("NS_DIRECT_10_96_v1", file=f)
            for p, code in zip(polys, self.codes().detach().cpu().numpy()):
                print(len(p), file=f)
                np.savetxt(f, p)
                np.savetxt(f, code[None], fmt="%.9g")
            for w in [self.input.weight, *self.decoder.parameters()]:
                np.savetxt(f, w.detach().cpu().numpy().reshape(1, -1), fmt="%.9g")
            print("END", file=f)


def main(a):
    d = a.out
    d.mkdir(parents=True, exist_ok=False)
    (d / "args.json").write_text(json.dumps(vars(a), default=str, indent=2))
    torch.manual_seed(731)
    torch.set_num_threads(4)
    data = np.load(a.data / "dual.npz")

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=a.device)

    x = data["x"]
    z = tensor(features(x))
    ids = torch.as_tensor(data["shape"], device=a.device, dtype=torch.long)
    y = tensor(data["y"])
    target = torch.stack((y[:, 0], tensor(data["union"])), 1)
    valid = tensor(data["valid"])
    q = poses(x, np.linspace(0, 1, 5))[:, :, 2]
    c, s = np.cos(q), np.sin(q)
    rot = tensor(np.stack([c, -s, s, c], 2).reshape(-1, 5, 2, 2))
    tr, va, te = [
        torch.as_tensor(np.flatnonzero(data["split"] == k), device=a.device)
        for k in range(3)
    ]
    model = Direct()
    if a.regional:
        from regions import Regional

        model = Regional(model, polys).to(a.device)
        ids = model.route(z, ids)
        # 旧标签 y[:,1] 是全段参数，换算为当前窗口内的比例。
        time = (y[:, 1] - tensor(x[:, 6])) / tensor(x[:, 7] - x[:, 6])
        assert time.min() >= -1e-5 and time.max() <= 1.00001
    else:
        model = model.to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=0.00003)

    def grad(p, u, i, train):
        g = torch.autograd.grad(p[:, 0].sum(), u, create_graph=train)[0]
        return torch.einsum("bnij,bnj->bi", rot[i], g.reshape(-1, 5, 2))

    best = float("inf")
    for ep in range(a.epochs):
        total = 0
        for i in tr[torch.randperm(len(tr), device=a.device)].split(8192):
            u = z[i].requires_grad_()
            p = model(u, ids[i])
            loss = F.smooth_l1_loss(p[:, 0], target[i, 0], beta=0.003)
            loss += 0.5 * F.smooth_l1_loss(p[:, 1], target[i, 1], beta=0.005)
            loss += 0.002 * F.binary_cross_entropy_with_logits(
                -p[:, 0] / 0.005, (target[i, 0] < 0).float()
            )
            loss += (
                0.003
                * ((grad(p, u, i, True) - y[i, 2:4]).square().sum(1) * valid[i]).mean()
            )
            if a.regional:
                loss += 0.004 * F.smooth_l1_loss(p[:, 2], time[i], beta=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach() * len(i)
        sched.step()
        with torch.no_grad():
            err = (model(z[va], ids[va])[:, :2] - target[va]).abs().mean(0)
            score = float(err[0] + 0.5 * err[1])
        if score < best:
            torch.save(model.state_dict(), d / "best.pt")
            best = score
        print(ep, float(total / len(tr)), *err.tolist(), flush=True)
    model.load_state_dict(
        torch.load(d / "best.pt", map_location=a.device, weights_only=True)
    )
    if a.regional:
        model.export(d / "shared.txt", polys)
    else:
        model.export(d / "shared.txt")
    u = z[te].requires_grad_()
    out = model(u, ids[te])
    go = grad(out, u, te, False)
    p = out.detach().cpu().numpy()
    truth = target[te].cpu().numpy()
    sid = ids[te].cpu().numpy()
    extra = {}
    if a.regional:
        extra = dict(t_pred=p[:, 2], t_ref=time[te].cpu().numpy(), region=sid % 8)
        sid = sid // 8
        p = p[:, :2]
    np.savez(
        d / "predictions.npz",
        pred=p,
        truth=truth,
        go=go.cpu().numpy(),
        ids=sid,
        **extra
    )
    metrics = {}
    for j, name in enumerate(names + ["all"]):
        mask = sid == j if j < 4 else sid >= 0
        e = p[mask] - truth[mask]
        neg = truth[mask, 0] < 0
        v = p[mask, 0]
        metrics[name] = dict(
            n=len(e),
            mae=float(abs(e[:, 0]).mean()),
            union_mae=float(abs(e[:, 1]).mean()),
            rmse=float(np.sqrt((e[:, 0] ** 2).mean())),
            max_over=float(e[:, 0].max()),
            miss=float((v[neg] >= 0).mean()),
            miss_guard=float((v[neg] >= 0.004).mean()),
            false_alarm_guard=float((v[~neg] < 0.004).mean()),
        )
    if a.regional:
        dt = abs(extra["t_pred"] - extra["t_ref"])
        metrics["time_fraction"] = dict(
            mae=float(dt.mean()),
            p90=float(np.quantile(dt, 0.9)),
            within_10pct=float((dt <= 0.1).mean()),
        )
    metrics["gradient_cosine"] = float(
        F.cosine_similarity(go, y[te, 2:4])[valid[te] > 0].mean()
    )
    (d / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(metrics)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--data", type=Path, default=Path("results/v2/shared"))
    ap.add_argument("--epochs", type=int, default=240)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--regional", action="store_true")
    main(ap.parse_args())
