"""局部编码、实体覆盖与时间监督。距离仍以完整车体为监督目标。"""

import numpy as np
import torch
from torch import nn
import shapely as sh


def cover(p, centers):
    # 用 Voronoi 单元裁切整个车体，包含内部。包围盒和圆均覆盖对应交集。
    body = sh.Polygon(p)
    pieces = sh.get_parts(sh.voronoi_polygons(sh.MultiPoint(centers)))
    cells, bounds = [], []
    for c in centers:
        (cell,) = [v for v in pieces if v.covers(sh.Point(c))]
        part = cell.intersection(body)
        cells.append(part)
        radius = np.linalg.norm(sh.get_coordinates(part) - c, axis=1).max()
        bounds.append(np.r_[c, radius + 1e-8, part.bounds])
    if body.difference(sh.union_all(cells)).area > 1e-12:
        raise ValueError("incomplete footprint")
    return np.stack(bounds)


class Regional(nn.Module):
    def __init__(self, base, polygons):
        super().__init__()
        self.encoder = base.encoder
        self.register_buffer("points", base.points)
        self.register_buffer("index", base.index)
        centers = base.points.flatten(0, 1)[base.index[:, 0], :2].reshape(4, 8, 2)
        self.register_buffer("centers", centers)
        self.bounds = [cover(p, c) for p, c in zip(polygons, centers.double().numpy())]
        self.project = nn.Linear(16, 48)
        self.input = nn.Linear(10, 48, bias=False)
        self.decoder = nn.Sequential(
            nn.SiLU(),
            nn.Linear(48, 48),
            nn.SiLU(),
            nn.Linear(48, 48),
            nn.SiLU(),
            nn.Linear(48, 3),
        )

    def route(self, z, ids):
        routes = []
        for a, b in zip(z.split(32768), ids.split(32768)):
            delta = a.view(-1, 1, 5, 2) - self.centers[b, :, None, :]
            d = delta.square().sum(-1).amin(-1)
            routes.append(b * 8 + d.argmin(1))
        return torch.cat(routes)

    def codes(self):
        points = self.encoder(self.points).flatten(0, 1)
        return self.project(points[self.index].amax(1))

    def forward(self, z, ids):
        local = z.reshape(-1, 5, 2) - self.centers.flatten(0, 1)[ids, None, :]
        raw = self.decoder(self.input(local.flatten(1) * 4) + self.codes()[ids])
        return torch.cat((raw[:, :2] * 0.1, raw[:, 2:].sigmoid()), 1)

    def export(self, path, polygons, topk=False):
        codes = self.codes().detach().cpu().numpy().reshape(4, 8, 48)
        with path.open("w") as f:
            print("NS_TOP2_10_48_v1" if topk else "NS_REGION_10_48_v1", file=f)
            for p, b, c in zip(polygons, self.bounds, codes):
                print(len(p), file=f)
                np.savetxt(f, p)
                np.savetxt(f, np.c_[b, c])
            for w in [self.input.weight, *self.decoder.parameters()]:
                np.savetxt(f, w.detach().cpu().numpy().reshape(1, -1), fmt="%.9g")
            print("END", file=f)
