"""Independent GEOS and PyTorch probe on disjoint archived dual-route grid queries."""

from pathlib import Path
import json, sys
from math import comb
import numpy as np, shapely as sh
from regions2 import ROOT, partition, WEIGHTS
from engine import CFG, policy, MODES
from run import write, dump


def bounds(c, t):
    # Velocity hull on prefix [0,tb] also covers [ta,tb].
    v = np.array(
        [
            sum(
                (k + 1) * c[k + 1] * t[1] ** k * comb(i, k) / comb(4, k)
                for k in range(i + 1)
            )
            for i in range(5)
        ]
    )
    return np.linalg.norm(v[:, :2], axis=1).max(), abs(v[:, 2]).max()


def main(out):
    import torch
    from topk import Regional, Direct, polys

    torch.set_num_threads(3)
    data = ROOT / "results/minco-data"
    x = np.load(data / "minco.npz")
    ids = np.flatnonzero((x["split"] == 2) & x["grid"] & (x["shape"] == 2))
    meta = list(map(json.loads, (data / "windows.jsonl").read_text().splitlines()))
    valid = x["valid"][ids]
    y = x["y"][ids]
    o = x["obstacle"][ids]
    group = x["group"][ids]
    z = x["z"][ids].reshape(-1, 5, 2)
    yaw = x["angle"][ids]
    p, b, parts, w = partition("L")
    lb = np.empty((len(y), 8))
    dur = np.empty(len(y))
    geo = []
    bounds_err = []
    subset = []
    for k in np.unique(group):
        m = meta[k]
        assert m["map"] == "bench_dual_route"
        idx = np.flatnonzero(group == k)
        c = np.array(m["coeff"])
        t = m["seconds"]
        dur[idx] = t[1] - t[0]
        v, omega = bounds(c, t)
        # Always subdivide through depth three, giving a tighter independent audit than early exit.
        h = (t[1] - t[0]) / 8
        poses = np.vander(t[0] + (np.arange(8) + 0.5) * h, 6, increasing=True) @ c
        cs = np.cos(poses[:, 2])
        sn = np.sin(poses[:, 2])
        delta = o[idx, None, :] - poses[None, :, :2]
        q = np.stack(
            [
                delta[:, :, 0] * cs + delta[:, :, 1] * sn,
                delta[:, :, 1] * cs - delta[:, :, 0] * sn,
            ],
            2,
        )
        lb[idx] = (
            np.linalg.norm(q[:, :, None] - b[None, None, :, :2], axis=-1).min(1)
            - b[:, 2]
            - (v + omega * np.linalg.norm(b[:, :2], axis=1)) * h / 2
            - 1e-9
        )
        # One uniform index and closest to each threshold; report this biased subset separately.
        pick = np.unique(
            [idx[k % len(idx)]]
            + [idx[abs(y[idx, 0] - r).argmin()] for r in [0, 0.09 + 0.05 / np.sqrt(2)]]
        )
        poses = np.vander(np.linspace(*t, 257), 6, increasing=True) @ c
        cs = np.cos(poses[:, 2])
        sn = np.sin(poses[:, 2])
        delta = o[pick, None, :] - poses[None, :, :2]
        geo.append(
            np.stack(
                [
                    delta[:, :, 0] * cs + delta[:, :, 1] * sn,
                    delta[:, :, 1] * cs - delta[:, :, 0] * sn,
                ],
                2,
            )
        )
        bounds_err.extend(
            [(v + omega * np.linalg.norm(p, axis=1).max()) * (t[1] - t[0]) / 512]
            * len(pick)
        )
        subset.extend(pick)
    subset = np.array(subset)
    geo = np.vstack(geo)
    truth = []
    for chunk in np.array_split(geo, 40):
        points = sh.points(chunk)
        ds = []
        for loops in parts:
            poly = sh.union_all([sh.Polygon(g) for g in loops])
            ds.append(
                (
                    sh.distance(poly.boundary, points)
                    * np.where(sh.contains(poly, points), -1, 1)
                ).min(1)
            )
        truth.append(np.stack(ds, axis=1))
    truth = np.vstack(truth)
    assert np.max(lb[subset] - truth) < 1e-7
    safe = 0.09 + 0.05 / np.sqrt(2)
    order = np.argsort(
        np.linalg.norm(z[:, :, None] - b[None, None, :, :2], axis=-1).min(1),
        kind="stable",
    )
    model = Regional(Direct(), polys)
    model.load_state_dict(
        torch.load(WEIGHTS.with_name("best.pt"), weights_only=True, map_location="cpu")
    )
    model.eval()
    angles = torch.tensor(yaw, dtype=torch.float32)
    co, sn = angles.cos(), angles.sin()
    # Translation of the world obstacle expressed at all five body poses.
    direction = torch.stack([co, -sn], 2).reshape(-1, 10)
    coord = torch.tensor(z.reshape(-1, 10), dtype=torch.float32, requires_grad=True)
    pred = []
    grad = []
    fd = []
    for k in range(8):
        code = torch.full((len(z),), 16 + k)
        val = model(coord, code)
        g = torch.autograd.grad(val[:, 0].sum(), coord)[0]
        with torch.no_grad():
            eps = 0.0002
            f = (
                model(coord + eps * direction, code)[:, 0]
                - model(coord - eps * direction, code)[:, 0]
            ) / (2 * eps)
        pred.append(val.detach().numpy())
        grad.append(
            torch.stack(
                [
                    (g * direction).sum(1),
                    (g * torch.stack([sn, co], 2).reshape(-1, 10)).sum(1),
                ],
                1,
            ).numpy()
        )
        fd.append(f.numpy())
    pred = np.stack(pred, 1)
    grad = np.stack(grad, 1)
    fd = np.stack(fd, 1)
    reports = []
    for mode, k in MODES.items():
        sel = lb <= safe + 0.018 if not k else np.argsort(order) < k
        active = sel.any(1)
        ii = np.flatnonzero(active)
        win = np.where(sel, pred[:, :, 0], np.inf).argmin(1)[ii]
        d = pred[ii, win, 0]
        gap = np.where(sel, pred[:, :, 0], -np.inf).max(1)[ii] - d
        bins = 2 * np.searchsorted([0.03, 0.15], abs(d), side="right") + (gap > 0.005)
        cal = d - np.maximum(0.004, np.take(policy["margin"], bins))
        y0 = y[ii, 0]
        danger = truth <= safe
        uncertain = (truth - np.array(bounds_err)[:, None] <= safe) & ~danger
        g = grad[ii, win]
        norm = np.linalg.norm(g, axis=1)
        good = valid[ii]
        good = good & (norm > 1e-6)
        angle = np.rad2deg(
            np.arccos(np.clip((g[good] * y[ii[good], 2:]).sum(1) / norm[good], -1, 1))
        )
        reports.append(
            dict(
                mode=mode,
                n=len(y),
                queries=int(sel.sum()),
                skipped=int((~active).sum()),
                skipped_danger=int(((~active) & (y[:, 0] < safe)).sum()),
                subset=len(subset),
                danger_regions=int(danger.sum()),
                miss_regions=int((danger & ~sel[subset]).sum()),
                uncertain=int(uncertain.sum()),
                uncertain_excluded=int((uncertain & ~sel[subset]).sum()),
                mae=abs(d - y0).mean(),
                coverage=(cal <= y0).mean(),
                safe_miss=int(((y0 < safe) & (cal >= safe)).sum()),
                sign_miss=int(((y0 < 0) & (cal >= 0)).sum()),
                mean_angle=angle.mean(),
                p95_angle=np.percentile(angle, 95),
                opposite=(angle > 90).mean(),
                fd_x_mae=abs(fd[ii, win] - g[:, 0]).mean(),
                valid=int(good.sum()),
            )
        )
    write(out / "holdout.csv", reports)
    np.savez_compressed(
        out / "holdout.npz",
        ids=ids,
        lb=lb,
        order=order,
        raw=pred,
        gradient=grad,
        fd_x=fd,
        subset=subset,
        geos=truth,
        error=bounds_err,
    )
    print(reports[1], reports[-1])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
