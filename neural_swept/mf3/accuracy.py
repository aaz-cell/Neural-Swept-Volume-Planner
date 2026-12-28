from train import *


def prediction(a, key):
    z, j, y = encode(a, key[0] if key != "Grid" else "E")
    if key == "Grid":
        d, idx = z.min(1)
        return np.c_[d, idx / 8, 0 * d, j[torch.arange(len(z)), idx]]
    net = Net(z.size(1), key[0])
    net.load_state_dict(
        torch.load(
            OUT / "data" / key / "best.pt", weights_only=True, map_location="cpu"
        )
    )
    d, t, e, g = infer(net, (z, j, y))
    return np.c_[d.detach(), t.detach().clamp(0, 1), e.detach(), g]


def original(a):
    from topk import Regional, Direct, nearest, candidates, select, polys

    model = Regional(Direct(), polys)
    model.load_state_dict(
        torch.load(ROOT / "results/top2/best.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    z, J, _ = encode(a, "A")
    ii = np.flatnonzero(a["info"][:, 1] < 4)
    centers = z[ii, 10:12].repeat(1, 5)
    v = (z[ii, :10] + centers).requires_grad_(True)
    ids = nearest(model, v, torch.tensor(a["info"][ii, 1], dtype=torch.long))
    pair = candidates(model, v, ids)
    out = select(pair)
    g = torch.autograd.grad(out[:, 0].sum(), v)[0]
    ret = np.full((len(z), 12), np.nan)
    ret[ii] = np.c_[
        out[:, 0].detach(),
        out[:, 2].detach(),
        (pair[:, 0, 0] - pair[:, 1, 0]).abs().detach(),
        torch.bmm(g[:, None], J[ii, :10]).squeeze(1),
    ]
    return ret


def bins(p):
    return 2 * (abs(p[:, 0]) >= 0.12).astype(int) + (p[:, 2] > 0.002)


def metric(a, p, m, key, group):
    y = a["y"][m]
    z = p[m]
    dt = a["x"][m, 20] - a["x"][m, 19]
    err = z[:, 0] - y[:, 0]
    ok = a["valid"][m]

    def recall(h):
        mask = y[:, 0] <= h
        return float(np.mean(z[mask, 0] <= h)) if mask.any() else None

    def angles(i, j, target):
        g = z[:, i:j]
        norm = np.linalg.norm(g, axis=1) * np.linalg.norm(target, axis=1)
        use = ok & (norm > 1e-7)
        return np.degrees(
            np.arccos(np.clip((g[use] * target[use]).sum(1) / norm[use], -1, 1))
        )

    gt = a["support"][m].reshape(-1, 6)
    angle = angles(3, 5, y[:, 4:6])
    support = angles(6, 12, gt)
    return dict(
        model=key,
        group=group,
        n=len(err),
        valid=int(ok.sum()),
        mae=np.mean(abs(err)),
        rmse=np.sqrt(np.mean(err**2)),
        p95=np.percentile(abs(err), 95),
        p99=np.percentile(abs(err), 99),
        max_over=err.max(),
        risk_p99=np.percentile(err.clip(0), 99),
        danger_recall=recall(0.09),
        false_safe=1 - recall(0.09),
        collision_recall=recall(0),
        coverage=np.mean(err <= 0),
        time_mae=np.mean(abs(z[ok, 1] - y[ok, 1]) * dt[ok]),
        angle=np.mean(angle),
        angle95=np.percentile(angle, 95),
        flip=np.mean(angle > 90),
        pose_yaw_mae=np.mean(abs(z[ok, 5] - y[ok, 8])),
        support_angle=np.mean(support),
        support_mae=np.linalg.norm(z[ok, 6:] - gt[ok], axis=1).mean(),
    )


def main():
    folder = OUT / "data"
    a = load(folder, 3)
    cal = load(folder, 2)
    y = a["y"]
    seen = a["info"][:, 1] < 6
    valid = y[:, 21] > 0
    orig = a["info"][:, 1] < 4
    groups = dict(
        in_grid=valid,
        seen=valid & seen,
        unseen=valid & ~seen,
        common=valid & orig,
        equal_target=valid
        & orig
        & (abs(y[:, 0] - y[:, 14]) < 1e-6)
        & (y[:, 9] > 0)
        & (y[:, 17] == 0),
        optimizer=valid & (a["info"][:, 6] == 0),
        cut=valid & (y[:, 9] == 0),
    )
    p = prediction(cal, "E")
    res = p[:, 0] - cal["y"][:, 0] + cal["y"][:, 13]
    margins = []
    for j in range(4):
        ind = (bins(p) == j) & (cal["y"][:, 21] > 0)
        margins.append(
            max(
                0.0,
                (
                    np.quantile(res[ind], 0.99, method="higher")
                    if ind.sum() >= 100
                    else np.quantile(res[cal["y"][:, 21] > 0], 0.99)
                ),
            )
        )
    np.savetxt(folder / "E/margin.txt", margins)
    print("margin", margins, flush=True)
    rows = []
    pred = {}
    for key in [
        "Top2",
        "A",
        "B",
        "C",
        "D",
        "Grid",
        "E",
        "E_noT",
        "E_noG",
        "E_noO",
        "E_noC",
        "E_cal",
    ]:
        if key == "Top2":
            p = original(a)
        elif key == "E_cal":
            p = pred["E"].copy()
            p[:, 0] -= np.take(margins, bins(p))
        else:
            p = prediction(a, key)
        pred[key] = p
        for label, m in groups.items():
            if key == "Top2" and label not in ("common", "equal_target"):
                continue
            rows.append(metric(a, p, m, key, label))
    write(OUT / "accuracy.csv", rows)
    np.savez_compressed(OUT / "prediction.npz", **pred, **groups)
    # Independent GEOS at critical time (all shapes except explicitly ambiguous).
    x = a["x"]
    t = x[:, 19] + (x[:, 20] - x[:, 19]) * y[:, 1]
    q = np.einsum(
        "ij,ijk->ik", np.vander(t, 6, increasing=True), x[:, :18].reshape(-1, 6, 3)
    )
    dx, dy = (x[:, 21:23] - q[:, :2]).T
    c = np.cos(q[:, 2])
    s = np.sin(q[:, 2])
    points = sh.points(c * dx + s * dy, c * dy - s * dx)
    signed = np.empty(len(q))
    for h, name in enumerate(NAMES):
        for k, loops in enumerate(partition(name)[2]):
            idx = (a["info"][:, 1] == h) & (x[:, 23] == k)
            poly = sh.union_all([sh.Polygon(v) for v in loops])
            signed[idx] = sh.distance(poly.boundary, points[idx]) * np.where(
                sh.contains(poly, points[idx]), -1, 1
            )
    assert abs(signed - y[:, 0]).max() < 1e-7
    # Recompute true teacher cost after an isolated 1 mm step in support space.
    descent = []
    for key in ["Top2", "Grid", "E"]:
        idx = np.flatnonzero(
            groups["equal_target"]
            & a["valid"]
            & (y[:, 0] < 0.09)
            & np.logical_and.reduce(
                [
                    np.linalg.norm(pred[k][:, 6:], axis=1) > 1e-6
                    for k in ["Top2", "Grid", "E"]
                ]
            )
        )
        g = pred[key][idx, 6:]
        norm = np.linalg.norm(g, axis=1)
        good = norm > 1e-6
        idx = idx[good]
        g = g[good] / norm[good, None]
        v = x[idx].copy()
        v[:, :18] += 0.001 * (a["jac"][idx] @ g.reshape(-1, 2, 3)).reshape(-1, 18)
        updated = np.zeros(len(idx))
        for h, name in enumerate(NAMES[:4]):
            j = a["info"][idx, 1] == h
            updated[j] = teach(name, v[j], 384)[0][:, 0]
        change = np.maximum(0, 0.09 - updated) ** 2 - (0.09 - y[idx, 0]) ** 2
        descent.append(
            dict(
                model=key,
                n=len(idx),
                down=int(sum(change < -1e-10)),
                up=int(sum(change > 1e-10)),
            )
        )
    # P(t)=prod(t-i/4), i=0...4 vanishes at all five samples.
    t = np.linspace(0, 1, 10001)
    bump = np.prod(t[:, None] - np.arange(5) / 4, axis=1)
    bump *= 0.08 / abs(bump).max()
    dump(
        OUT / "teacher_checks.json",
        dict(
            geos_max=abs(signed - y[:, 0]).max(),
            max_resolution_delta=y[:, 23].max(),
            max_bound=y[:, 13].max(),
            grid_invalid=int(sum(~valid)),
            descent=descent,
            same5=max(abs(bump[::2500])),
            flat_clearance=0.04,
            bump_clearance=(0.04 - bump).min(),
            six_difference=abs(bump[::2000]).max(),
        ),
    )


if __name__ == "__main__":
    main()
