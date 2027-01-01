"""Four descriptive first-round cases from a sealed, audited MF13 batch.

Usage: taskset -c 7 "$P" neural_swept/mf13/cases13.py [results/mf13/runs/primary/<batch>]
No repair is run. Only submitted, audited polynomials are eligible for plotting.
"""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, Polygon, Rectangle
import numpy as np

from audit13 import _path, quality
from inputs13 import manifest, batches, load
from protocol import coeff, dump, partition, sha, write

OUT = Path("results/mf13/cases")
ARMS = ("B3", "B4", "C1", "QX")
CHOICES = [("A", "C1 rescues B3", "hard", ("B3", "C1")),
           ("B", "B4 passes, C1 times out", "original", ("B4", "C1")),
           ("C", "QX earns 110 mm", "hard", ("B4", "QX")),
           ("D", "Largest translational jerk penalty", "original", ("B4", "QX"))]
COLORS = {"Input": "#b14640", "B4": "#0f636d", "C1": "#ce5721", "QX": "#4157c9"}


def check(v, context):
    if not v:
        raise ValueError(context)


def select(root):
    lock = json.loads((root / "quality.lock.json").read_text())
    check((root / "complete").read_bytes() == b"ok\n", root)
    check(sha(root / "protocol.json") == lock["protocol"], root)
    check(sha(root / "quality.csv") == lock["quality_sha"], root)
    cfg = json.loads((root / "protocol.json").read_bytes())
    check(cfg["stage"] == "primary" and cfg["cap_ms"] == [35], root)
    with (root / "quality.csv").open() as stream:
        q = {(x["split"], x["uid"], x["coef_sha"]): x for x in csv.DictReader(stream)}
    rows = defaultdict(dict)
    for split in ("hard", "original"):
        check(sha(manifest(split)) == cfg["inputs"][split], split)
        for f in sorted((root / split / "35/0").glob("*.json")):
            for x in json.loads(f.read_bytes()):
                key = (split, x["uid"])
                if x["method"] not in ARMS:
                    continue
                check(x["method"] not in rows[key] and x["repeat"] == 0
                      and x["budget"] == 35 and x["split"] == split
                      and (root / x["archive"]).with_suffix(".json") == f, key)
                if x["success"]:
                    proof = q[split, x["uid"], x["coef_sha"]]
                    check(proof["recheck_ok"] == "1" and proof["initial_sha"] == x["initial_sha"]
                          and x["ms"] <= 35 and x["online_ok"] and not x["wrong"], key)
                    x["quality"] = proof
                else:
                    check(not x.get("coef_sha"), key)
                rows[key][x["method"]] = x
        expected = {m["uid"] for rec in batches(split) for m in rec["tasks"]}
        check(expected == {u for s, u in rows if s == split}, split)
    def eligible(letter, a, b, c, x):
        if letter == "A":
            return c["fallback"] and c["success"] and not a["success"]
        if letter == "B":
            return c["fallback"] and b["success"] and c["reason"] == "timeout"
        if not b["success"] or not x["success"]:
            return False
        if letter == "C":
            return b["quality"]["status110"] == "witness" and x["quality"]["p110"] == "1"
        return delta(b, x) > 0
    def delta(b, x):
        return float(x["quality"]["jerk_xy"]) - float(b["quality"]["jerk_xy"])
    for letter, label, split, arms in CHOICES:
        choices = [d for (s, u), d in sorted(rows.items()) if s == split and
                   eligible(letter, *[d[k] for k in ARMS])]
        if not choices:
            yield letter, label, split, arms, 0, None
            continue
        pair = max(choices, key=lambda d: delta(d["B4"],d["QX"])) if letter == "D" else choices[len(choices)//2]
        yield letter, label, split, arms, len(choices), pair


def scene(root, split, keys, pair):
    first = pair[keys[0]]
    rec = next(b for b in batches(split) if b["key"] == first["batch"])
    g, items = load(split, rec)
    m, sc = items[first["slot"]]
    name, q, t0, _ = sc
    curves = {"Input": (coeff(q,t0), t0)}
    path = root / first["archive"]
    with np.load(path, allow_pickle=False) as z:
        for method in keys:
            r = pair[method]
            check(r["initial_sha"] == m["curve_sha"] and r["body_sha"] == m["body_sha"]
                  and r["uid"] == m["uid"] and path == root / r["archive"], r["uid"])
            if not r["success"]:
                continue
            h = r["coef_sha"]
            c, t = z[h+"_c"], z[h+"_t"]
            check(hashlib.sha256(c.tobytes()+t.tobytes()).hexdigest() == h, h)
            repeat = quality(g, sc, c, t)
            check(repeat["recheck_ok"] and repeat["status110"] == r["quality"]["status110"]
                  and all(np.isclose(repeat[f], float(r["quality"][f])) for f in ["jerk_xy", "jerk_yaw"]), h)
            curves[method] = (c, t)
    return g, partition(name)[0], curves, rec["sha"]


def draw(ax, g, body, curves):
    coordinates = {}
    for k,(c,t) in curves.items():
        u = np.linspace(0, t.sum(), 641)
        xytheta = _path(c,t,u)
        coordinates[k] = (g.local(xytheta[:,:2]), xytheta[:,2] - g.origin[2])
    points = np.vstack([a for a,b in coordinates.values()])
    pad = np.linalg.norm(body,axis=1).max()+.52
    lo, hi = points.min(0)-pad, points.max(0)+pad
    center = (lo+hi)*.5
    half = max((hi-lo)/[2.8,2.0])
    lo, hi = center - [1.4*half,half], center+[1.4*half,half]
    obstacles = []
    ij = np.argwhere(g.a)
    xy = ij[:,::-1]*g.r
    for xy0 in xy[((xy < hi) & (xy+g.r > lo)).all(1)]:
        if g.discs:
            obstacles.append(Circle(xy0+g.r/2,g.r/2))
        else:
            obstacles.append(Rectangle(xy0,g.r,g.r))
    ax.add_collection(PatchCollection(obstacles, facecolor="#b7c2cc",edgecolor="none",
                                      antialiaseds=False,zorder=1))
    ax.add_patch(Rectangle((0,0),*g.size,fill=False,ec="#425164",lw=2))
    for i,(k,(xy,h)) in enumerate(coordinates.items()):
        col = COLORS[k]
        ax.plot(*xy.T, color=col, linewidth=1.65, ls="--" if k=="Input" else "-",
                zorder=4+i, label=k)
        j = np.linalg.norm(xy-coordinates["Input"][0],axis=1).argmax()
        if k == "Input":
            j = int(np.argmax(np.linalg.norm(xy-list(coordinates.values())[-1][0],axis=1)))
        co, si = np.cos(h[j]), np.sin(h[j])
        verts = xy[j] + body@np.array([[co,si],[-si,co]])
        ax.add_patch(Polygon(verts,facecolor=mpl.colors.to_rgba(col,.14),edgecolor=col,lw=1.1,zorder=3))
    ax.scatter(*coordinates["Input"][0][[0,-1]].T, s=17,color="#152941",zorder=9)
    ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),aspect="equal")
    ax.tick_params(labelsize=8,colors="#42607a",length=2)
    ax.set_facecolor("#f6f9fb")
    for sp in ax.spines.values():sp.set_color("#cad5df")
    ax.legend(loc="best",framealpha=.95,fontsize=8,ncol=len(curves),handlelength=2.4,
              edgecolor="#dfe6ed",columnspacing=1.,handletextpad=.5)


def table_row(letter,r,n,map_sha):
    fields = ("uid","split","dataset","map","shape","batch","slot","method","success","reason","ms",
              "b3_ms","b3_reason","b4_left_ms","b4_ms","reconstructed","over","audit_ms","initial_sha",
              "body_sha","coef_sha","archive")
    proof = r.get("quality",{})
    return dict(case=letter, eligible=n,map_sha=map_sha,**{k:r.get(k) for k in fields},
                **{k:proof.get(k) for k in ("status90","status110","jerk_xy","jerk_yaw","segments","stops","min_dt","recheck_ok")})


def main(root):
    OUT.mkdir(parents=True,exist_ok=True)
    mpl.rcParams.update({"pdf.fonttype":42, "svg.fonttype":"none", "svg.hashsalt":"MF13",
                         "font.family":"DejaVu Sans", "text.color":"#193450"})
    fig, axes = plt.subplots(2,2,figsize=(12,9))
    fig.subplots_adjust(left=.05, right=.98, bottom=.09, top=.9,hspace=.43,wspace=.13)
    summary, index = [], []
    lines = ["# MF13 首轮归档案例", "",
             "四个案例用于说明机制，不用于调参或估计总体成功率。均取主批次第 1 轮、35 ms 的实测结果。历史与困难集分别选例，未使用开发、复测和新地图的结果。前三类在符合条件的 UID 字典序中取零基位置 ⌊n/2⌋，第四类按平移 jerk 平方积分的绝对增量取历史组最坏案例。", "",
             "![四类实测轨迹](mf13_assets/paired_cases.png)", "",
             "图中坐标为地图局部米制坐标，灰色为真实闭实体，红色虚线为原轨迹。多边形为各曲线相对输入中心线偏移最大时的轮廓快照，输入取最后一条绘制曲线的对应时刻，各输出的时刻可能不同。轨迹采样只用于绘图。失败分支没有已放行轨迹，不绘制其候选。", "",
             "|案例|组别|满足条件数|UID|实测解释|","|---|---|---:|---|---|"]
    for ax,(letter,label,split,keys,n,pair) in zip(axes.flat,select(root)):
        if pair is None:
            ax.set_axis_off()
            lines.append(f"|{letter}|{split}|0|无|未观测|")
            continue
        g, body, curves, map_sha = scene(root,split,keys,pair)
        draw(ax,g,body,curves)
        a,b = (pair[k] for k in keys)
        uid = a["uid"]
        if letter == "A":
            note = f"B3 {a['reason']}   /   C1 {b['ms']:.2f} ms"
            text = f"B3 单独失败。C1 内 B3 用 {b['b3_ms']:.2f} ms，B4 接手时余 {b['b4_left_ms']:.2f} ms，总用时 {b['ms']:.2f} ms 后通过。"
        elif letter == "B":
            note = f"B4 {a['ms']:.2f} ms   /   C1 {b['ms']:.2f} ms, rejected"
            text = f"B4 单独用 {a['ms']:.2f} ms 通过。C1 内 B3 用 {b['b3_ms']:.2f} ms，B4 获 {b['b4_left_ms']:.2f} ms，最终 {b['ms']:.2f} ms 超时。单例不能排除时钟波动。"
        elif letter == "C":
            note = "110 mm proof     B4: violation    /    QX: pass"
            text = "两条曲线均通过 90 mm。额外 110 mm 检查中 B4 出现违反见证，QX 获得完整证书。"
        else:
            u,v = [float(x["quality"]["jerk_xy"]) for x in (a,b)]
            note = f"Translational jerk integral    {u:.2f} to {v:.2f} m²/s⁵"
            text = (f"平移 jerk 平方积分从 {u:.3f} 升至 {v:.3f} m²/s⁵。B4、QX 的重搜标志分别为 "
                    f"{a.get('repair_front',0)} 与 {b.get('repair_front',0)}，最短段时长分别为 "
                    f"{float(a['quality']['min_dt']):.3f} 与 {float(b['quality']['min_dt']):.3f} s。")
        ax.set_title(f"{letter}   {label}",loc="left",fontsize=12,fontweight="bold",pad=8)
        ax.text(0,-.13,uid,transform=ax.transAxes,fontsize=9,color="#4f687c")
        ax.text(0,-.20,note,transform=ax.transAxes,fontsize=9.3)
        lines.append(f"|{letter}|{split}|{n}|`{uid}`|{text}|")
        for r in (a,b):
            summary.append(table_row(letter,r,n,map_sha))
        path = root / a["archive"]
        index.append(dict(case=letter,uid=uid,split=split,arms=keys,eligible=n,
                          map_sha=map_sha, archive=a["archive"],npz_sha=sha(path),
                          log_sha=sha(path.with_suffix(".json")),stages=[a,b]))
    fig.suptitle("MF13   /   Paired first-round windows at 35 ms",fontsize=17,
                 fontweight="bold",x=.065,ha="left",y=.98)
    fig.text(.065,.942,"Map-local coordinates in metres. Only verified outputs are drawn alongside the input.",
             fontsize=10,color="#4f687c")
    for fmt in ("pdf","svg","png"):
        fig.savefig(OUT / f"paired_cases.{fmt}",dpi=280,bbox_inches="tight")
    plt.close(fig)
    write(OUT / "cases.csv", summary)
    dump(OUT / "index.json", dict(root=str(root), protocol=sha(root/"protocol.json"),
                                      quality_lock=sha(root/"quality.lock.json"),cases=index))
    lines.extend(["","## 复查","",f"本批次目录为 `{root}`。核对 [逐例表](mf13_assets/cases.csv) 与 [复核索引](mf13_assets/case_index.json)。按表中 archive 读取 NPZ，键名为 coef_sha 加 `_c` 和 `_t`。同名 JSON 含各臂原始记录。失败记录没有系数。脚本重算输入、曲线散列、实体证书、PVA、动力学和分项积分，不再运行优化器。", "",
                  "```bash","source neural_swept/mf13/env.sh",
                  f'taskset -c 7 "$P" neural_swept/mf13/cases13.py {root}',"```",""])
    Path("docs/mf13_cases.md").write_text("\n".join(lines))
    print(*lines[10:14],sep="\n")


if __name__ == "__main__":
    if len(sys.argv)>1:
        root=Path(sys.argv[1])
    else:
        root, = Path("results/mf13/runs/primary").glob("*/")
    main(root)
