"""Read only verified MF13 outputs and export metre-scale, map-local RViz frames."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import shapely as sh
from shapely.ops import triangulate

from audit13 import _path
from cases13 import check, scene
from inputs13 import manifest
from protocol import sha

# Archive index only. No hidden reference trajectories and no rerunning a planner.
EXAMPLES = [
    ("BARN 184  ·  绕开障碍群", "barn.184.184", "original/35/0/184_0", "C1"),
    ("非凸转弯  ·  U 形车体", "hard.turn.128782", "hard/35/0/485_0", "C1"),
    ("深度穿透  ·  B4 接手", "hard.deep.124781", "hard/35/0/284_0", "C1"),
    ("窄通道  ·  余量对比", "hard.opposing.122768", "hard/35/0/171_0", "B4 QX"),
    ("随机地图  ·  C1 超时，仅展示 B4", "random.random512-25-0.map.1791", "original/35/0/324_30", "B4"),
    ("迷宫  ·  急转弯对比", "maze.maze512-1-6.map.7608", "original/35/0/311_60", "B4 QX"),
]


def triangles(poly):
    tris = [t for t in triangulate(poly) if poly.covers(t)]
    check(abs(sum(t.area for t in tris) - poly.area) < 1e-9, "triangulation")
    return np.vstack([np.asarray(t.exterior.coords)[:3] for t in tris]).tolist()


def render_data(grid, body, curves, rows):
    duration = float(curves['Input'][1].sum())
    ts = np.linspace(0, duration, 1 + int(np.ceil(60 * duration)))
    paths = {}
    for key, (c, t) in curves.items():
        check(abs(t.sum() - duration) < 1e-7, "time mismatch")
        p = _path(c, t, ts)
        paths[key] = np.c_[grid.local(p[:, :2]), p[:, 2] - grid.origin[2]]
    xy = np.vstack(list(paths.values()))[:, :2]
    margin = np.linalg.norm(body, axis=1).max() + .56
    mid = (xy.max(0) + xy.min(0)) / 2
    span = np.ptp(xy, axis=0) + 2 * margin
    # Keep extra nearby context for zooming and the footprint clearance readout.
    r = grid.r
    cells = np.argwhere(grid.a)[:, ::-1] * r + .5 * r
    cells = cells[(np.abs(cells - mid) < (span / 2 + 2 + r)).all(axis=1)]
    objects = sh.points(cells) if grid.discs else sh.box(*(cells - r / 2).T, *(cells + r / 2).T)
    tree = sh.STRtree(objects)
    poly = sh.Polygon(body)
    halo = np.asarray(poly.buffer(.09).exterior.coords)
    data = dict(body=body.tolist(), fill=triangles(poly), halo=halo.tolist(),
                size=grid.size.tolist(), mid=mid.tolist(), span=span.tolist(),
                cells=cells.tolist(), discs=bool(grid.discs), cell=r, seconds=duration, paths={})
    for key, v in paths.items():
        co, si = np.cos(v[:, 2]), np.sin(v[:, 2])
        rot = np.stack([co, si, -si, co], axis=1).reshape(-1, 2, 2)
        verts = body @ rot + v[:, None, :2]
        footprints = sh.polygons(verts)
        gaps = np.minimum(verts.min((1, 2)), (grid.size - verts).min((1, 2)))
        if len(cells):
            nearest = tree.nearest(footprints)
            dst = sh.distance(footprints, objects[nearest]) - (r / 2 if grid.discs else 0.)
            gaps = np.minimum(gaps, dst)
        # Unsigned sampled gap is only a visual aid. Acceptance is checked by scene().
        entry = dict(pose=v.tolist(), gap=np.maximum(0, gaps).tolist())
        if key != "Input":
            check(min(gaps) >= .09 - 1.e-7, "output gap disagrees with certificate")
            row = rows[key]
            entry.update(ms=row['ms'], fallback=bool(row['fallback']),
                         p110=int(row['quality']['p110']), status110=row['quality']['status110'],
                         coef_sha=row['coef_sha'])
        data['paths'][key] = entry
    return data


def main(dest):
    index = json.loads(Path("docs/mf13_assets/case_index.json").read_text())
    root = Path(index["root"])
    lock = json.loads((root / "quality.lock.json").read_text())
    check(sha(root / "protocol.json") == index['protocol'] == lock['protocol'], root)
    check(sha(root / "quality.lock.json") == index['quality_lock'] and
          sha(root / "quality.csv") == lock['quality_sha'], "quality table")
    cfg = json.loads((root / "protocol.json").read_text())
    wanted = {u for _, u, _, _ in EXAMPLES}
    with (root / "quality.csv").open() as f:
        proofs = {(p['uid'], p['coef_sha']): p for p in csv.DictReader(f) if p['uid'] in wanted}
    output = []
    for title, uid, archive, methods in EXAMPLES:
        split = archive.split('/')[0]
        check(sha(manifest(split)) == cfg["inputs"][split], split)
        rows = {x['method']: x for x in json.loads((root / (archive + '.json')).read_bytes())
                if x['uid'] == uid}
        for key in methods.split():
            x = rows[key]
            p = proofs[uid, x['coef_sha']]
            check(x["online_ok"] and x["success"] and not x["wrong"] and x["repeat"] == 0
                  and x['ms'] <= x['budget'] == 35 and p["initial_sha"] == x["initial_sha"]
                  and p['recheck_ok'] == p['p90'] == '1' and x['archive'] == archive + '.npz', uid)
            x['quality'] = p
        grid, body, curves, _ = scene(root, split, methods.split(), rows)
        data = render_data(grid, body, curves, rows)
        data.update(title=title, uid=uid, shape=rows[methods.split()[0]]['shape'])
        output.append(data)
        print(uid, data['shape'], {k: round(1000*min(v["gap"]), 2) for k,v in data["paths"].items()})
    dest.write_text(json.dumps(output, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
