"""用真实 MINCO 窗口微调两个局部候选。按最小预测选择距离、时间和同一支梯度。"""

from direct import Direct
from regions import Regional
from multidata import polys, features, poses
from pathlib import Path
import argparse, json, numpy as np, torch
from torch.nn import functional as F


def load(a):
    s = np.load(a.synthetic / "dual.npz")
    r = np.load(a.real / "minco.npz")
    x = s["x"]
    sy = s["y"][:, :4].copy()
    sy[:, 1] = (sy[:, 1] - x[:, 6]) / (x[:, 7] - x[:, 6])

    def cat(left, key):
        return np.concatenate((left, r[key]))

    angle = cat(poses(x, np.linspace(0, 1, 5))[:, :, 2], "angle")
    c, sn = np.cos(angle), np.sin(angle)
    rot = np.stack((c, -sn, sn, c), 2).reshape(-1, 5, 2, 2)
    values = [
        cat(features(x), "z"),
        cat(sy, "y"),
        cat(s["union"], "union"),
        rot,
        cat(s["valid"], "valid"),
    ]
    z, y, union, rot, valid = [
        torch.as_tensor(v, dtype=torch.float32, device=a.device) for v in values
    ]
    shape = torch.as_tensor(cat(s["shape"], "shape"), device=a.device)
    pools = [
        torch.as_tensor(np.flatnonzero(v["split"] == i) + offset, device=a.device)
        for v, offset in [(s, 0), (r, len(x))]
        for i in range(3)
    ]
    return z, y, union, rot, valid, shape, pools


def nearest(model, z, shape):
    rows = []
    for u, ids in zip(z.split(16384), shape.split(16384)):
        delta = u.reshape(-1, 1, 5, 2) - model.centers[ids, :, None, :]
        d = delta.square().sum(-1).amin(-1)
        rows.append(ids[:, None] * 8 + torch.argsort(d, dim=1, stable=True)[:, :2])
    return torch.cat(rows)


def candidates(model, u, ids):
    return model(u.repeat_interleave(2, 0), ids.flatten()).view(-1, 2, 3)


def select(p):
    return torch.where(p[:, 0, 0:1] <= p[:, 1, 0:1], p[:, 0], p[:, 1])


def metrics(p, y):
    e = p[:, 0] - y[:, 0]
    neg = y[:, 0] < 0
    return dict(
        n=len(p),
        collisions=int(neg.sum()),
        miss_count=int((p[neg, 0] >= 0).sum()),
        false_alarms=int((p[~neg, 0] < 0).sum()),
        mae=float(e.abs().mean()),
        max_over=float(e.max()),
        time_mae=float((p[:, 2] - y[:, 1]).abs().mean()),
    )


def main(a):
    torch.manual_seed(731)
    torch.set_num_threads(4)
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    (out / "args.json").write_text(json.dumps(vars(a), default=str, indent=2))
    z, y, union, rot, valid, shape, pools = load(a)
    tr, va, te, rt, rv, re = pools
    assert not torch.isin(
        torch.tensor([582835], device=a.device), torch.cat([tr, rt])
    ).any()
    model = Regional(Direct(), polys).to(a.device)

    def restore(path):
        model.load_state_dict(
            torch.load(path, map_location=a.device, weights_only=True)
        )

    restore(a.base / "best.pt")
    ids = nearest(model, z, shape)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00075)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=0.00001)

    def gradient(pred, u, i, train):
        g = torch.autograd.grad(pred[:, 0].sum(), u, create_graph=train)[0]
        return torch.einsum("bnij,bnj->bi", rot[i], g.reshape(-1, 5, 2))

    best = float("inf")
    for ep in range(a.epochs):
        # 每轮合成训练子集轮换，保留每个真实窗口及其增强点。
        train = torch.cat(
            [tr[torch.randperm(len(tr), device=a.device)[: 2 * len(rt)]], rt]
        )
        for i in train[torch.randperm(len(train), device=a.device)].split(8192):
            u = z[i].requires_grad_()
            pair = candidates(model, u, ids[i])
            p = select(pair)

            def loss(v):
                return (
                    F.smooth_l1_loss(v[:, 0], y[i, 0], beta=0.003)
                    + 0.5 * F.smooth_l1_loss(v[:, 1], union[i], beta=0.005)
                    + 0.004 * F.smooth_l1_loss(v[:, 2], y[i, 1], beta=0.05)
                    + 0.002
                    * F.binary_cross_entropy_with_logits(
                        -v[:, 0] / 0.005, (y[i, 0] < 0).float()
                    )
                )

            l = 0.5 * loss(p) + 0.3 * loss(pair[:, 0]) + 0.2 * loss(pair[:, 1])
            l += (
                0.002
                * (
                    (gradient(p, u, i, True) - y[i, 2:4]).square().sum(1) * valid[i]
                ).mean()
            )
            opt.zero_grad(set_to_none=True)
            l.backward()
            opt.step()
        sched.step()
        with torch.no_grad():

            def score(i):
                p = select(candidates(model, z[i], ids[i]))
                return (p[:, 0] - y[i, 0]).abs().mean() + 0.5 * (
                    p[:, 1] - union[i]
                ).abs().mean()

            sv, mv = float(score(va)), float(score(rv))
        if sv + mv < best:
            best = sv + mv
            torch.save(model.state_dict(), out / "best.pt")
        print(ep, sv, mv, flush=True)
    restore(out / "best.pt")
    model.export(out / "shared.txt", polys, topk=True)
    report = {}
    old = Regional(Direct(), polys).to(a.device)
    old.load_state_dict(
        torch.load(a.base / "best.pt", map_location=a.device, weights_only=True)
    )
    for name, i in [("synthetic", te), ("minco", re)]:
        u = z[i].requires_grad_()
        pair = candidates(model, u, ids[i])
        p = select(pair)
        go = gradient(p, u, i, False)
        with torch.no_grad():
            oldp = old(z[i], ids[i, 0])
            disagree = (pair[:, 0, 0] - pair[:, 1, 0]).abs() > 0.03
            unsafe = (p[:, 0] >= 0) & (y[i, 0] < 0)
            report[name] = dict(
                original=metrics(oldp, y[i]),
                single=metrics(pair[:, 0], y[i]),
                top2=metrics(p, y[i]),
                second_wins=int((pair[:, 1, 0] < pair[:, 0, 0]).sum()),
                disagreements=int(disagree.sum()),
                misses_without_disagreement=int((unsafe & ~disagree).sum()),
                gradient_cosine=float(
                    F.cosine_similarity(go, y[i, 2:4])[valid[i] > 0].mean()
                ),
            )
            if name == "synthetic":
                row = (i == 582835).nonzero().item()
                report["regression"] = dict(
                    regions=(ids[i[row]] % 8).tolist(),
                    candidates=pair[row].tolist(),
                    truth=y[i[row], :2].tolist(),
                    old=oldp[row].tolist(),
                )
            np.savez(
                out / (name + ".npz"),
                pred=p.cpu().numpy(),
                go=go.cpu().numpy(),
                ids=shape[i].cpu().numpy(),
                truth=y[i].cpu().numpy(),
                regions=(ids[i] % 8).cpu().numpy(),
                pair=pair.cpu().numpy(),
            )
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--real", type=Path, default=Path("results/minco-data"))
    ap.add_argument("--base", type=Path, default=Path("results/regional"))
    ap.add_argument("--synthetic", type=Path, default=Path("results/v2/shared"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=100)
    main(ap.parse_args())
