"""Local models and ablations. CPU by default. Checkpoint includes optimizer and RNG."""

from data3 import *
import torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(int(os.getenv("MF3_THREADS", "2")))


def load(folder, i):
    return dict(np.load(folder / f"split{i}.npz"))


def static_table():
    table = []
    for name in NAMES:
        p, b, parts, w = partition(name)
        for k, loops in enumerate(parts):
            poly = sh.union_all([sh.Polygon(a) for a in loops])
            curve = max(loops, key=len)
            pts = sh.get_coordinates(
                sh.line_interpolate_point(
                    sh.Polygon(curve).exterior, np.arange(8) / 8, normalized=True
                )
            )
            flag = sh.distance(sh.Polygon(p).boundary, sh.points(pts)) < 1e-7
            table.append(np.r_[b[k], w[k], (pts - b[k, :2]).ravel(), flag])
    return np.array(table)


def encode(a, mode):
    x = a["x"]
    idx = a["info"][:, 1] * 8 + x[:, 23].astype(int)
    code = static_table()[idx]
    n = len(x)
    coeff = x[:, :18].reshape(-1, 6, 3)
    jac = a["jac"]
    o = x[:, 21:23]
    # Each feature carries derivatives w.r.t. world point, uniform yaw and two 3-DOF supports.
    if mode in ("C", "D"):
        l = x[:, 19]
        span = x[:, 20] - l
        transforms = []
        for j in range(6):
            order = j % 3 if mode == "D" else j
            start = l + span * (mode == "D" and j >= 3)
            v = np.stack(
                [
                    comb(k, order) * start ** max(0, k - order) * span**order
                    for k in range(6)
                ],
                1,
            )
            transforms.append(v)
        A = np.stack(transforms, 1)
        if mode == "C":
            mat = np.array(
                [[comb(i, j) / comb(5, j) for j in range(6)] for i in range(6)]
            )
            A = mat @ A
        raw = A @ coeff
        phi = A @ jac
        origin = raw[:, 0, 2].copy()
        co, sn = np.cos(origin)[:, None], np.sin(origin)[:, None]
        delta = o[:, None] * A[:, :, 0, None] - raw[:, :, :2]
        u = co * delta[:, :, 0] + sn * delta[:, :, 1]
        v = co * delta[:, :, 1] - sn * delta[:, :, 0]
        yaw = raw[:, :, 2] - origin[:, None] * A[:, :, 0]
        z = np.stack([u, v, yaw], 2)
        g = np.zeros((n, 6, 3, 9))
        g[:, :, 0, 0] = co * A[:, :, 0]
        g[:, :, 0, 1] = sn * A[:, :, 0]
        g[:, :, 1, 0] = -sn * A[:, :, 0]
        g[:, :, 1, 1] = co * A[:, :, 0]
        g[:, :, 0, 2] = v
        g[:, :, 1, 2] = -u
        for j in range(2):
            k = 3 + 3 * j
            h = phi[:, :, j]
            base = h[:, :1]
            g[:, :, 0, k] = -co * h
            g[:, :, 0, k + 1] = -sn * h
            g[:, :, 1, k] = sn * h
            g[:, :, 1, k + 1] = -co * h
            g[:, :, 0, k + 2] = base * v
            g[:, :, 1, k + 2] = -base * u
            g[:, :, 2, k + 2] = h - base * A[:, :, 0]
        z = z.reshape(n, -1)
        g = g.reshape(n, -1, 9)
    else:
        m = 5 if mode == "A" else 9
        t = np.linspace(x[:, 19], x[:, 20], m).T
        A = t[:, :, None] ** np.arange(6)
        raw = A @ coeff
        phi = A @ jac
        co, sn = np.cos(raw[:, :, 2]), np.sin(raw[:, :, 2])
        delta = o[:, None] - raw[:, :, :2]
        dx, dy = delta.transpose(2, 0, 1)
        if mode == "E":
            z = a["f"][:, :9]
            G = a["f"][:, 9:].reshape(n, m, 2)
            gx, gy = G.transpose(2, 0, 1)
            g = np.stack([gx, gy, gx * dy - gy * dx], 2)
            pose = g * np.array([-1, -1, 1])
            g = np.concatenate(
                [g, (phi[:, :, :, None] * pose[:, :, None]).reshape(n, m, 6)], 2
            )
        else:
            u = co * dx + sn * dy
            v = co * dy - sn * dx
            z = np.stack([u, v], 2) - code[:, None, :2]
            g = np.stack([co, sn, v, -sn, co, -u], 2).reshape(n, m, 2, 3)
            pose = g * np.array([-1, -1, 1])
            g = np.concatenate(
                [
                    g,
                    (phi[:, :, None, :, None] * pose[:, :, :, None]).reshape(
                        n, m, 2, 6
                    ),
                ],
                3,
            ).reshape(n, -1, 9)
            z = z.reshape(n, -1)
    if mode != "E":
        z = np.c_[z, code]
        g = np.pad(g, ((0, 0), (0, len(code[0])), (0, 0)))
    y = a["y"]
    target = np.c_[
        y[:, 0:2], y[:, 4:6], y[:, 8], a["support"].reshape(n, -1), a["valid"]
    ]
    return [torch.tensor(v, dtype=torch.float32) for v in (z, g, target)]


class Net(nn.Module):
    def __init__(self, dim, mode):
        super().__init__()
        self.mode = mode
        w = 24 if mode == "E" else 48
        self.m = nn.Sequential(
            nn.Linear(dim, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 3)
        )

    def forward(self, z):
        if self.mode == "E":
            d, idx = z.min(1)
            out = self.m((z - d[:, None]) * 12)
            return (
                d + 0.01 * out[:, 0],
                (idx + out[:, 1]) / 8,
                0.005 * F.softplus(out[:, 2]),
            )
        out = self.m(3 * z)
        return out[:, 0] * 0.1, out[:, 1].sigmoid(), 0.02 * F.softplus(out[:, 2])


def infer(net, inputs, train=False):
    z, j, y = inputs
    z = z.detach().requires_grad_(True)
    d, t, e = net(z)
    g = torch.autograd.grad(d.sum(), z, create_graph=train, retain_graph=train)[0]
    return d, t, e, torch.bmm(g[:, None], j).squeeze(1)


def run(folder, key, epochs, resume=False):
    mode = key[0]
    device = os.getenv("TRAIN_DEVICE", "cpu")
    out = folder / key
    out.mkdir(exist_ok=True)
    torch.manual_seed(818)
    X = []
    for i in [0, 1]:
        a = load(folder, i)
        valid = (a["y"][:, 21] > 0) & (abs(a["y"][:, 0]) < 0.55)
        X.append([v[valid].to(device) for v in encode(a, mode)])
    z, g, y = X[0]
    net = Net(z.size(1), mode).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    start = 0
    best = 1e30
    if (out / "last.pt").exists():
        if not resume:
            raise FileExistsError(out)
        ck = torch.load(out / "last.pt", map_location=device, weights_only=True)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng"].cpu())
        start = ck["epoch"]
        best = ck["best"]
    for epoch in range(start, epochs):
        for group in opt.param_groups:
            group["lr"] = 0.0003 + 0.0027 * (1 - epoch / epochs)
        for ids in torch.randperm(len(z)).split(2048):
            ids = ids.to(device)
            b = y[ids]
            d, t, e, grad = infer(net, [z[ids], g[ids], b], True)
            delta = d - b[:, 0]
            risk = delta.relu()
            ok = b[:, -1]
            w = 1 + 2 * (b[:, 0].abs() < 0.12).float()
            loss = (
                w * F.smooth_l1_loss(d, b[:, 0], beta=0.002, reduction="none")
            ).mean()
            if key != "E_noT":
                loss += 0.012 * ((t - b[:, 1]).abs() * ok).mean()
            if key != "E_noG":
                loss += 0.008 * ((grad - b[:, 2:-1]).square().mean(1) * ok).mean()
            if key != "E_noO":
                loss += 4 * risk.square().mean()
            if key != "E_noC":
                loss += 0.001 * ((grad[:, :2].norm(dim=1) - 1).square() * ok).mean()
            loss += 0.2 * F.smooth_l1_loss(e, risk.detach(), beta=0.001)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
        with torch.no_grad():
            val = (net(X[1][0])[0] - X[1][2][:, 0]).abs().mean().item()
        if val < best:
            best = val
            torch.save(net.state_dict(), out / "best.pt")
        torch.save(
            dict(
                epoch=epoch + 1,
                model=net.state_dict(),
                optimizer=opt.state_dict(),
                rng=torch.get_rng_state(),
                best=best,
            ),
            out / "tmp.pt",
        )
        (out / "tmp.pt").replace(out / "last.pt")
        with (out / "curve.csv").open("a") as f:
            print(epoch + 1, val, sep=",", file=f)
    net.load_state_dict(
        torch.load(out / "best.pt", map_location=device, weights_only=True)
    )
    with (out / "weights.txt").open("w") as f:
        print("MF3", mode, z.size(1), net.m[0].out_features, file=f)
        for p in net.parameters():
            np.savetxt(f, p.detach().cpu().numpy().reshape(1, -1), fmt="%.9g")
    print(folder.name, key, len(z), best, flush=True)


if __name__ == "__main__":
    run(OUT / sys.argv[1], sys.argv[2], int(sys.argv[3]), "--resume" in sys.argv)
