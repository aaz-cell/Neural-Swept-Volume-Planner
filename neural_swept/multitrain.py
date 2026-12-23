"""多形状共享残差模型。第一输出监督瞬时最小值，第二输出监督并集有符号距离。"""

from multidata import *
import torch, time, json
from torch import nn
from torch.nn import functional as F


def predict(model, z):
    # 采样最小值是实际瞬时最小值的上界，网络学习采样间误差与内部修正。
    return z[:, 2:15:3].min(1, keepdim=True).values + 0.025 * model(z * 2)


def main(a):
    d = a.out
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(3)
    data = np.load(d / "dual.npz")

    def tensor(arr):
        return torch.as_tensor(arr, dtype=torch.float32, device=a.device)

    z = tensor(data["z"])
    y = tensor(data["y"])
    g = tensor(data["g"])
    valid = tensor(data["valid"])
    target = torch.stack([y[:, 0], tensor(data["union"])], 1)
    q = poses(data["x"], np.linspace(0, 1, 5))[:, :, 2]
    co, si = np.cos(q), np.sin(q)
    rot = tensor(np.stack([co, -si, si, co], 2).reshape(-1, 5, 2, 2))
    tr, va, te = [
        torch.as_tensor(np.where(data["split"] == i)[0], device=a.device)
        for i in range(3)
    ]
    model = nn.Sequential(
        nn.Linear(19, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 2)
    ).to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    history = []
    best = float("inf")
    if a.resume:
        ck = torch.load(d / "last.pt", map_location=a.device, weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scheduler.load_state_dict(ck["sched"])
        history = ck["history"]
        best = min(v[1] for v in history)

    def grad(pred, inp, i, train):
        v = torch.autograd.grad(pred[:, 0].sum(), inp, create_graph=train)[0][
            :, :15
        ].reshape(-1, 5, 3)
        return torch.einsum("bnij,bnj->bi", rot[i], v[:, :, :2] + v[:, :, 2:] * g[i])

    for ep in range(len(history), 0 if a.eval else cfg["epochs"]):
        total = tensor(0.0)
        for i in tr[torch.randperm(len(tr), device=a.device)].split(cfg["batch"]):
            inp = z[i].requires_grad_(True)
            p = predict(model, inp)
            loss = F.smooth_l1_loss(p[:, 0], target[i, 0], beta=0.003) + cfg[
                "union"
            ] * F.smooth_l1_loss(p[:, 1], target[i, 1], beta=0.005)
            loss += cfg["sign"] * F.binary_cross_entropy_with_logits(
                -p[:, 0] / 0.005, (target[i, 0] < 0).float()
            )
            loss += (
                cfg["gradient"]
                * (
                    (grad(p, inp, i, True) - y[i, 2:4]).square().sum(1) * valid[i]
                ).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.detach() * len(i)
        scheduler.step()
        with torch.no_grad():
            err = (predict(model, z[va]) - target[va]).abs().mean(0)
            score = (err[0] + cfg["union"] * err[1]).item()
        history.append([total.item() / len(tr), score, *err.tolist()])
        if score < best:
            torch.save(model.state_dict(), d / "best.pt")
            best = score
        if ep % 10 == 0 or ep + 1 == cfg["epochs"]:
            print(ep + 1, history[-1], flush=True)
            torch.save(
                dict(
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    sched=scheduler.state_dict(),
                    history=history,
                ),
                d / "last.pt",
            )
            np.savetxt(
                d / "loss.csv",
                history,
                delimiter=",",
                header="loss,score,val_min,val_union",
            )
    model.load_state_dict(
        torch.load(d / "best.pt", map_location=a.device, weights_only=True)
    )
    model.eval()
    with (d / "shared.txt").open("w") as f:
        f.write("NS_DUAL_19_48_v2\n")
        for p in polys:
            f.write(str(len(p)) + "\n")
            np.savetxt(f, p)
        for param in model.parameters():
            np.savetxt(f, param.detach().cpu().numpy().reshape(1, -1), fmt="%.9g")
        f.write("END\n")
    inp = z[te].requires_grad_(True)
    out = predict(model, inp)
    go = grad(out, inp, te, False)
    p = out.detach().cpu().numpy()
    truth = target[te].cpu().numpy()
    ids = data["shape"][data["split"] == 2]
    metrics = {}
    for j, name in enumerate(names + ["all"]):
        m = ids == j if j < 4 else ids >= 0
        e = p[m] - truth[m]
        neg = truth[m, 0] < 0
        metrics[name] = dict(
            n=int(m.sum()),
            mae=float(abs(e[:, 0]).mean()),
            rmse=float(np.sqrt((e[:, 0] ** 2).mean())),
            max_over=float(e[:, 0].max()),
            union_mae=float(abs(e[:, 1]).mean()),
            inside_union_mae=float(abs(e[neg, 1]).mean()),
            miss=float((p[m, 0][neg] >= 0).mean()),
            miss_guard=float((p[m, 0][neg] >= 0.004).mean()),
            false_alarm_guard=float((p[m, 0][~neg] < 0.004).mean()),
        )
    metrics["gradient_cosine"] = (
        F.cosine_similarity(go, y[te, 2:4])[valid[te] > 0].mean().item()
    )
    with torch.no_grad():
        batch = z[te[:4096]]
        for _ in range(20):
            predict(model, batch)
        if a.device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(200):
            predict(model, batch)
        if a.device.startswith("cuda"):
            torch.cuda.synchronize()
        metrics["batch4096_us"] = (time.perf_counter() - start) * 5000
    np.savez(d / "predictions.npz", pred=p, truth=truth, go=go.cpu().numpy(), ids=ids)
    (d / f"metrics-{a.device}.json").write_text(json.dumps(metrics, indent=2))
    print(metrics)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--resume", action="store_true")
    main(ap.parse_args())
