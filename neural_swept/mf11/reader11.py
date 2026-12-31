"""Build a portable local evidence reader without a server or third-party JS.

Input tables and tracks remain authoritative.  Never merge different clocks.
This tool does not import the solver, create model files or run an experiment.
"""

import argparse
import base64
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from collections import defaultdict

DEFAULT = Path(os.getenv("MF11_OUT", "results/mf11"))
# tag, Chinese label, initial pair, eligible n, clock note
GATE = "局部 35 ms · 同一时钟含独立几何谓词 · 逐时刻存档重放另列"
FULL = "整路 500 ms · 从起终点开始，允许更换前端和时长 · 归档重放另列"
RISK = "固定几何求解器 · 第 2 步后可决定停止 · 拒绝、超时计入分母"
SETS = [
    ("oneclock_original", "历史  ·  首个失败窗口", "gate B2", 3050, GATE),
    (
        "maps2_window_fresh",
        "确认  ·  30 幅新图的窗口",
        "gate B2",
        1617,
        GATE + " · gate 共享覆盖树，levels 分层",
    ),
    (
        "cross_original",
        "消融  ·  实体与反馈",
        "solid_cut proxy",
        3050,
        "同一求解配置 · 保留点验证对照 · 独立区域复核另列",
    ),
    (
        "parity_original",
        "计时  ·  预留归档复核",
        "memo C6",
        3050,
        "局部 35 ms · 早期版本 · 额外复核另列",
    ),
    ("oneclock_sealed", "复测  ·  迷宫及随机障碍", "gate B2", 2098, GATE),
    ("oneclock_city", "复测  ·  街区新尺寸", "gate B2", 451, GATE),
    ("oneclock_ros2", "实测地图仿真  ·  第一组", "detour gate", 169, GATE),
    ("oneclock_rosplus", "实测地图仿真  ·  迁移组", "detour gate", 218, GATE),
    ("wave_original", "整路  ·  原任务", "bucket axial", 3295, FULL),
    ("maps2_route_fresh", "整路  ·  30 幅新图", "bucket axial", 2180, FULL),
    (
        "eval_independent",
        "合成  ·  独立种子",
        "fast_bandcoarse-2 B5",
        1600,
        "点场景 35 ms · 使用完整轮廓与原始点障碍 · 不能作为占据图结论",
    ),
    (
        "eval_shapes",
        "合成  ·  未见轮廓",
        "fast_bandcoarse-2 B5",
        400,
        "点场景 35 ms · 原始点障碍 · 新轮廓",
    ),
    ("risk_holdout", "神经停止  ·  程序图留出", "net1101 full", 2209, RISK),
    ("risk_transfer", "神经停止  ·  程序图迁移", "net1101 full", 1135, RISK),
    ("risk_original", "神经停止  ·  历史地图", "net1101 full", 3050, RISK),
    ("risk_challenge", "神经停止  ·  公开图扩展", "net1101 full", 1159, RISK),
]
CASES = [
    ("point_region", "点检通过，实体拒绝"),
    ("feedback", "新接触送回下一步"),
    ("row_only", "保留 Row 成功的反例"),
    ("solid_only", "实体接触恢复通行"),
    ("insert_win", "新增支撑点成功"),
    ("insert_loss", "新增支撑点的退化"),
    ("fixed", "窗口边界阻塞"),
    ("narrow", "优化缓冲过大"),
    ("portal", "内接圆隔断"),
    ("lift", "固定时长的内部重构"),
    ("stopped", "提前停止的损失"),
    ("exchange", "从点提议进入约束交换"),
]


def rows(p):
    with p.open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def num(row, key):
    v = row.get(key)
    if v:
        v = float(v)
        if math.isfinite(v):
            return v
    return None


def series(out, block, closure):
    tag, title, pair, size, note = block
    which = tag.removesuffix("_fresh") if tag.startswith("maps2_") else tag
    path = out / (which + ".csv")
    maps = None
    if which != tag:
        maps = {i["file"] for i in rows(out / "maps2/maps.csv") if not i["repeated"]}
        if len(maps) != 30:
            raise ValueError("MAPF split drift")
    raw = defaultdict(dict)
    meta = {}
    for r in rows(path):
        if r.get("front") == "endpoint" or (maps is not None and r["map"] not in maps):
            continue
        y, k, uid = int(r["success"]), r["method"], r["uid"]
        if y not in (0, 1) or (y and int(r.get("wrong") or "0")):
            raise ValueError((tag, uid, "unverified"))
        if k in raw[uid]:
            raise ValueError((tag, uid, k, "duplicate"))
        record = [uid, r["dataset"], r["map"], r["name"]]
        if meta.setdefault(uid, record) != record:
            raise ValueError((tag, uid, "different initial problem"))
        trial = [y, r["reason"]] + [
            num(r, f)
            for f in ("ms", "audit_ms", "lower", "queries", "steps", "length", "jerk")
        ]
        if trial[2] is None or trial[2] < 0:
            raise ValueError((tag, uid, k, "no duration"))
        raw[uid][k] = trial
    methods = sorted(next(iter(raw.values())))
    keys = pair.split()
    if len(raw) != size or set(keys) - set(methods):
        raise ValueError((tag, len(raw), methods))
    data = []
    for uid, m in raw.items():
        if sorted(m) != methods:
            raise ValueError((tag, uid, "missing arm"))
        fixed = (
            tag.endswith("_original") and tag != "wave_original"
        ) or tag.startswith("resource_")
        label = closure[uid] if fixed else ""
        data.append(meta[uid] + [label] + [m[k] for k in methods])
    s = out / "tables" / tag
    pairs = []
    if (s / "summary.csv").is_file():
        checks = {
            r["method"]: r for r in rows(s / "summary.csv") if r["dataset"] == "all"
        }
        for i, k in enumerate(methods):
            n = int(checks[k]["n"])
            ok = int(checks[k]["ok"])
            if n != size or ok != sum(a[5 + i][0] for a in data):
                raise ValueError((tag, k, "wrong denominator or membership"))
    if (s / "paired.csv").is_file():
        for r in rows(s / "paired.csv"):
            if r["dataset"] == "all" and {r["method"], r["ref"]} <= set(methods):
                if int(r["n"]) != size:
                    raise ValueError("wrong pairing")
                pairs.append(
                    [
                        r["method"],
                        r["ref"],
                        num(r, "gain_lo"),
                        num(r, "gain_hi"),
                        num(r, "clusters"),
                    ]
                )
    return dict(
        tag=tag,
        title=title,
        default=keys,
        methods=methods,
        note=note,
        data=data,
        pairs=pairs,
        source=path.name,
        sha=digest(path),
    )


def assets(out):
    res = []
    for kind, title in CASES:
        trace = list(rows(out / "cases" / kind / "trace.csv"))
        p = out / "figures" / "cases" / (kind + ".png")
        media = []
        for ext in ("png", "gif"):
            z = p.with_suffix("." + ext)
            if z.is_file():
                media.append(
                    "data:image/"
                    + ext
                    + ";base64,"
                    + base64.b64encode(z.read_bytes()).decode("ascii")
                )
        if not media:
            raise FileNotFoundError(p)
        res.append(dict(title=title, uid=trace[0]["uid"], kind=kind, media=media))
    return res


def build(out, target, preview=False):
    closure = {r["uid"]: r["outcome"] for r in rows(out / "closure.csv")}
    if len(closure) != 3050:
        raise ValueError("closure ledger changed")
    blocks = list(SETS)
    if preview:
        blocks = [
            ("oneclock_dev", "开发组  ·  界面自测", "gate B2", 327, GATE),
            SETS[2],
            SETS[8],
            SETS[10],
        ]
    else:
        if (out / "historic_6100.csv").is_file():
            blocks.append(
                (
                    "historic_6100",
                    "合成  ·  MF9 全量回测",
                    "fast_bandcoarse-2 B5",
                    6100,
                    "点场景 35 ms · 原始 MF9 任务编号 · 仅作回测，独立组另列",
                )
            )
        if (out / "uniform_original.csv").is_file():
            blocks.append(
                (
                    "uniform_original",
                    "复测  ·  全部基线共享覆盖树",
                    "gate B2",
                    3050,
                    GATE + " · 验证均采用共享时间分割，原始主表另列",
                )
            )
        if (out / "junction_window.csv").is_file():
            n = sum(r["front"] == "repair" for r in rows(out / "junction/tasks.csv"))
            blocks.append(
                (
                    "junction_window",
                    "新端点  ·  转弯补救",
                    "swing centred",
                    n,
                    GATE + " · 旧地图，新查询 · swing 允许转向时偏移",
                )
            )
            if (out / "junction_capacity.csv").is_file():
                blocks.append(
                    (
                        "junction_capacity",
                        "诊断  ·  转弯补救，无截止",
                        "swing centred",
                        n,
                        "同一新端点组 · 不受 35 ms 限制 · 原展开量上限 · 不回填在线结果",
                    )
                )
            if (out / "junction_boxes.csv").is_file():
                blocks.append(
                    (
                        "junction_boxes",
                        "诊断  ·  整段包围盒",
                        "swing_box swing",
                        n,
                        GATE
                        + " · even-2 · 相同偏移候选 · 使用包围盒的分支带 _box 后缀",
                    )
                )
            if (out / "junction_fresh.csv").is_file():
                fresh = sum(
                    r["front"] == "repair" for r in rows(out / "junction3/tasks.csv")
                )
                blocks.append(
                    (
                        "junction_fresh",
                        "复验  ·  转弯与包围盒",
                        "swing_box centred_box",
                        fresh,
                        GATE + " · even-3 · 同图独立起终点，四种轮廓交叉",
                    )
                )
        if (out / "uniform_boxes.csv").is_file():
            blocks.append(
                (
                    "uniform_boxes",
                    "复测  ·  共享树与包围盒",
                    "gate gate_shared",
                    3050,
                    GATE
                    + " · _shared 表示原共享树，其余增加整段包围盒。保留上两次完整测量",
                )
            )
        if (out / "uniform_chords.csv").is_file():
            blocks.append(
                (
                    "uniform_chords",
                    "复测  ·  减少凸包分配",
                    "gate B2",
                    3050,
                    GATE + " · 后缀 _points 是多点凸包对照，所有方法都验证整块区域",
                )
            )
        for ending, label, n in (
            ("original", "首窗", 3050),
            ("even4", "同图新查询", 1496),
            ("ros2", "实测来源地图", 169),
        ):
            tag = "jointcover_" + ending
            if (out / (tag + ".csv")).is_file():
                blocks.append(
                    (
                        tag,
                        label + "  ·  合并独立谓词覆盖",
                        "gate_joint gate",
                        n,
                        GATE
                        + " · _joint 合并两次时间遍历。原独立谓词与归档否决仍完整重放",
                    )
                )
        for ending, n in (("original", 3050), ("even4", 1496)):
            tag = "factor_" + ending
            if (out / (tag + ".csv")).is_file():
                blocks.append(
                    (
                        tag,
                        ("原始窗口" if ending == "original" else "新查询")
                        + "  ·  交叉消融",
                        "directional_joint gate_joint",
                        n,
                        GATE + " · 方向筛选与合并验证遍历分别受控",
                    )
                )
        for tag, label, keys, n in [
            ("bonn_window", "激光地图  ·  首窗", "detour_joint gate_joint", 415),
            ("bonn_route", "激光地图  ·  基准重搜", "hybrid raster", 469),
        ]:
            if (out / (tag + ".csv")).is_file():
                blocks.append(
                    (
                        tag,
                        label,
                        keys,
                        n,
                        "独立激光地图 · 自定义静态任务 · "
                        + ("35 ms 首窗" if n == 415 else "500 ms 整路"),
                    )
                )
        for split, label, n in (("ros2", "ROS 2", 339), ("bonn", "激光地图", 469)):
            for stem, desc, keys in [
                ("pages", "按需分配", "pages hybrid"),
                ("bands", "行区间", "bands pages"),
                ("cornerlinks", "对角连接", "diagonal pages"),
                ("pull", "轨迹缩短", "pull_diagonal pull_pages"),
                ("phase", "子行合并", "merged staged"),
                ("guard", "独立检查与回退", "compact_diagonal compact_pages"),
            ]:
                tag = stem + "_" + split + "_route"
                if (out / (tag + ".csv")).is_file():
                    blocks.append(
                        (
                            tag,
                            label + "  ·  " + desc,
                            keys,
                            n,
                            "同图追加诊断 · 500 ms 整路 · 路线长度与执行时间另计",
                        )
                    )
        for tag, title, pair, n, limit in [
            (
                "angular_bonn_route",
                "激光地图  ·  角度诊断",
                "x3a16 x3a32",
                469,
                "60 s 看门狗 · 不计入在线结果",
            ),
            (
                "laserhold_window",
                "激光地图  ·  新端点首窗",
                "detour_joint gate_joint",
                556,
                "35 ms 首窗",
            ),
            (
                "laserhold_route",
                "激光地图  ·  新端点路线",
                "compact_diagonal compact_pages",
                589,
                "500 ms 整路 · 另报更细分辨率",
            ),
            (
                "bonn_extra_window",
                "激光地图  ·  首窗诊断",
                "detour_joint gate_joint",
                415,
                "60 s 看门狗 · 不计入在线结果",
            ),
            (
                "laserextra_window",
                "激光地图  ·  新端点诊断",
                "detour_joint gate_joint",
                556,
                "60 s 看门狗 · 不计入在线结果",
            ),
        ]:
            if (out / (tag + ".csv")).is_file():
                blocks.append((tag, title, pair, n, limit))
        for ending, label, n in (
            ("original", "原始窗口", 3050),
            ("even4", "新查询与分辨率", 1496),
        ):
            if (out / ("subcover_" + ending + ".csv")).is_file():
                blocks.append(
                    (
                        "subcover_" + ending,
                        label + "  ·  判定余量",
                        "plane_lift gate",
                        n,
                        GATE
                        + " · plane / box 在优化阶段提前证明整段，lift 表示可以窗内重构",
                    )
                )
            for prefix, title, pair in (
                ("reference", "固定支撑的求解器", "base wide"),
                ("controlled", "同一重构，替换求解器", "refine_base refine_wide"),
                ("capacity", "求解能力与截止", "refine_base refine_wide"),
            ):
                tag = prefix + "_" + ending
                if (out / (tag + ".csv")).is_file():
                    clock = (
                        GATE
                        if prefix != "capacity"
                        else "诊断 · 无 35 ms 限制，原迭代量 · 额外复核另列"
                    )
                    blocks.append(
                        (
                            tag,
                            label + "  ·  " + title,
                            pair,
                            n,
                            clock + " · gate 以及 refine 允许重构，原始固定支撑组另列",
                        )
                    )
        for stem, title, methods, n, note in [
            ("ipa_window", "室内布局  ·  首窗", "detour_joint base_joint", 1775, GATE),
            (
                "ipa_route",
                "室内布局  ·  整路",
                "compact_demand16 compact_diagonal",
                2059,
                FULL,
            ),
            (
                "bins_window",
                "检查次序  ·  新图层及新查询",
                "crop_joint detour_joint",
                1042,
                GATE
                + " · 原布局新端点，含基础图及垃圾桶图。两层的主要对照另见 screen_pairs.csv",
            ),
            (
                "order2_ros2",
                "检查次序  ·  ROS 2 地图",
                "crop_joint detour_joint",
                169,
                GATE + " · 使用原图和相同优化约束",
            ),
            (
                "order2_bonn",
                "检查次序  ·  Bonn 首批",
                "crop_joint detour_joint",
                415,
                GATE + " · 使用原图和相同优化约束",
            ),
            (
                "order2_laserhold",
                "检查次序  ·  Bonn 新查询",
                "crop_joint detour_joint",
                556,
                GATE + " · 使用原图和相同优化约束",
            ),
            (
                "order2_ipa",
                "检查次序  ·  IPA",
                "crop_joint detour_joint",
                1775,
                GATE + " · 每个视图共享物理结构，按布局聚类",
            ),
            (
                "reserve_original",
                "附加净空  ·  原首窗",
                "high_joint gate_joint",
                3050,
                GATE + " · 仍按 90 mm 计成功，额外余量审计另见 margin_counts.csv",
            ),
            (
                "reserve_even5",
                "附加净空  ·  第五组新查询",
                "high_joint gate_joint",
                1572,
                GATE + " · 同图不同端点。额外余量仅事后核验",
            ),
            (
                "referral_original",
                "点验后补救  ·  原首窗",
                "resume reset",
                3050,
                GATE + " · C6 与补救共享八步。gate 另允许窗内重构",
            ),
            (
                "referral_even4",
                "点验后补救  ·  同图新查询",
                "resume reset",
                1496,
                GATE + " · 不同端点与轮廓，不用旧表决策",
            ),
        ]:
            if (out / (stem + ".csv")).is_file():
                blocks.append((stem, title, methods, n, note))
        for part, title, n in [
            ("ros2", "ROS 2", 339),
            ("bonn", "激光地图", 469),
            ("laserhold", "新端点", 589),
            ("ipa", "室内布局", 2059),
        ]:
            for key, suffix, arms in [
                ("activegraph", "按需建图", "compact_demand32 compact_eager32"),
                ("shellgraph", "余转角检验", "compact_shell32 compact_demand32"),
            ]:
                tag = key + "_" + part + "_route"
                if (out / (tag + ".csv")).is_file():
                    blocks.append((tag, title + "  ·  " + suffix, arms, n, FULL))
        for key, title in [
            ("k4", "4 步"),
            ("k8", "8 步"),
            ("k16", "16 步"),
            ("q300", "300 次"),
            ("q1000", "1,000 次"),
            ("timed", "35 ms"),
        ]:
            tag = "resource_" + key
            if (out / (tag + ".csv")).is_file():
                policy = "fast_policy1-1101 base" if key == "timed" else "base B2"
                desc = (
                    GATE
                    if key == "timed"
                    else (
                        "无 35 ms 截止 · 旧版为点查询，新版为实体对 · 原生批次超限拒绝"
                        if key[0] == "q"
                        else "无 35 ms 截止 · 固定支撑 · gate 单列允许内部换段"
                    )
                )
                blocks.append((tag, "资源对照  ·  " + title, policy, 3050, desc))
        if (out / "jointcover_original.csv").is_file():
            blocks = [
                (
                    "jointcover_original",
                    "推荐  ·  同一时钟的首窗对照",
                    "gate_joint B2_joint",
                    3050,
                    GATE
                    + " · 试验中带 joint 后缀的方法合并独立几何判据的时间遍历，gate 允许窗内重构",
                )
            ] + [x for x in blocks if x[0] != "jointcover_original"]
    doc = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    package = dict(tests=[series(out, x, closure) for x in blocks], cases=assets(out))
    diag = out / "tables/after/launch.csv"
    if not preview and diag.is_file():
        # Only the MF10 fixed local problems are joined, never the same UID in another protocol.
        links = {}
        for r in rows(diag):
            if r["uid"] in links or r["uid"] not in closure:
                raise ValueError("historical join not one-to-one")
            links[r["uid"]] = [r["initial"], r["after"] or "no_point_pass"]
        if set(links) != set(closure):
            raise ValueError("incomplete input status ledger")
        package["history"] = dict(rows=links, sha=digest(diag))
    body = json.dumps(
        package, allow_nan=False, separators=(",", ":"), ensure_ascii=False
    ).replace("<", "\\u003c")
    if doc.count("__LOCAL_EVIDENCE__") != 1:
        raise ValueError("bad template")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(doc.replace("__LOCAL_EVIDENCE__", body), encoding="utf8")
    tmp.replace(target)
    print(
        target,
        len(blocks),
        sum(len(x["data"]) * len(x["methods"]) for x in package["tests"]),
        digest(target),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--file", type=Path)
    parser.add_argument("--preview", action="store_true")
    a = parser.parse_args()
    name = "preview.html" if a.preview else "mf11.html"
    build(a.out, a.file or a.out / name, a.preview)
