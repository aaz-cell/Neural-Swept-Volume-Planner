"""T 形固定几何。训练、续训、测试和导出共享完全相同的特征。"""

import argparse, json, time
from geometry import *
import torch
from torch import nn
import torch.nn.functional as F


def model():
    return nn.Sequential(
        nn.Linear(10, 128),
        nn.SiLU(),
        nn.Linear(128, 128),
        nn.SiLU(),
        nn.Linear(128, 128),
        nn.SiLU(),
        nn.Linear(128, 1),
    )


def predict(net, z, rot, train=False):
    z = z.detach().requires_grad_(True)
    d = net(z / 0.3).flatten()
    # dz_i/do=R_i^T，累加五个采样位姿的点梯度
    v = torch.autograd.grad(d.sum(), z, create_graph=train)[0].reshape(-1, 5, 2)
    g = torch.einsum("bnij,bnj->bi", rot, v)
    return d, g


def main(a):
    path = a.path
    cfg = yaml.safe_load((path / "config.yaml").read_text())
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(a.threads)
    data = np.load(path / "data.npz")
    x = data["x"]
    angles = poses(x, np.linspace(0, 1, 5))[:, :, 2]
    co, si = np.cos(angles), np.sin(angles)

    def tensor(v):
        return torch.tensor(v, dtype=torch.float32, device=a.device)

    z = tensor(features(x))
    rot = tensor(np.stack([co, -si, si, co], 2).reshape(-1, 5, 2, 2))
    y = tensor(data["y"])
    mask = tensor(data["valid"])
    tr, va, te = [
        torch.tensor(np.where(data["split"] == i)[0], device=a.device) for i in range(3)
    ]
    net = model().to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"])
    best = float("inf")
    start = 0
    history = []
    if a.resume:
        ck = torch.load(path / "last.pt", map_location=a.device, weights_only=True)
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        history = ck["history"]
        start = len(history)
        best = min(i[1] for i in history)
    for epoch in range(start, 0 if a.eval else (a.epochs or cfg["epochs"])):
        loss_sum = 0.0
        for i in tr[torch.randperm(len(tr), device=a.device)].split(cfg["batch"]):
            d, g = predict(net, z[i], rot[i], True)
            ld = F.smooth_l1_loss(d, y[i, 0], beta=0.025)
            ls = F.binary_cross_entropy_with_logits(-d / 0.015, (y[i, 0] < 0).float())
            lg = (((g - y[i, 2:4]) ** 2).sum(1) * mask[i]).sum() / mask[
                i
            ].sum().clamp_min(1)
            loss = cfg["distance"] * ld + cfg["sign"] * ls + cfg["gradient"] * lg
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(i)
        with torch.no_grad():
            mae = (net(z[va] / 0.3).flatten() - y[va, 0]).abs().mean().item()
        history.append([loss_sum / len(tr), mae])
        if mae < best:
            torch.save(net.state_dict(), path / "best.pt")
            best = mae
        torch.save(
            dict(net=net.state_dict(), opt=opt.state_dict(), history=history),
            path / "last.pt",
        )
        np.savetxt(path / "loss.csv", history, delimiter=",", header="loss,val_mae")
        if epoch % 10 == 0:
            print(epoch, history[-1], flush=True)
    net.load_state_dict(
        torch.load(path / "best.pt", map_location=a.device, weights_only=True)
    )
    net.eval()
    with (path / "model.txt").open("w") as f:
        f.write("NS_T5_128_v1\n")
        np.savetxt(f, T)
        for param in net.parameters():
            np.savetxt(f, param.detach().cpu().numpy().reshape(1, -1), fmt="%.9g")
        f.write("END\n")
    d, g = predict(net, z[te], rot[te])
    err = d - y[te, 0]
    truth = y[te, 0]

    def missed(t):
        return ((d[truth < t] >= t).float().mean()).item()

    def speed(n):
        batch = z[te[:n]] / 0.3
        with torch.no_grad():
            for _ in range(10):
                net(batch)
            if a.device.startswith("cuda"):
                torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(100):
                net(batch)
            if a.device.startswith("cuda"):
                torch.cuda.synchronize()
        return (time.perf_counter() - t) * 1e4

    metrics = dict(
        test=len(te),
        best_epoch=int(
            np.argmin(np.loadtxt(path / "loss.csv", delimiter=",", ndmin=2)[:, 1])
        )
        + 1,
        mae=err.abs().mean().item(),
        rmse=err.square().mean().sqrt().item(),
        maximum=err.abs().max().item(),
        near_zero_mae=err[truth.abs() < 0.02].abs().mean().item(),
        collision_miss=missed(0),
        safety_miss=missed(0.09),
        positive_bias=err.relu().mean().item(),
        max_overestimate=err.max().item(),
        cosine=F.cosine_similarity(g, y[te, 2:4])[mask[te] > 0].mean().item(),
        single_us=speed(1),
        batch512_us=speed(512),
    )
    print(metrics)
    (path / "metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savetxt(
        path / "test.csv",
        torch.stack([truth, d, err], 1).detach().cpu().numpy(),
        delimiter=",",
        header="true,pred,error",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--epochs", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--eval", action="store_true")
    main(p.parse_args())
