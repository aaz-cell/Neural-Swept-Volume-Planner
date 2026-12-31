"""Typeset the Chinese research report for the *recorded* campaign.

The statements describe the frozen campaign. Do not retitle an independent
replication as the original trial. Always rebuild supplementary tables first.
Requires reportlab and pypdf. The vector illustrations are the project figures.
"""

from __future__ import annotations
import argparse
import csv
import io
import json
import math
from pathlib import Path
import re

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from pypdf import PdfReader, PdfWriter, Transformation

W, H = A4
M = 43
X = W - M
D = X - M
PAGES = 36
INK = "#122E3B"
DARK = "#234557"
SEA = "#006C66"
BLUE = "#345F99"
MUTED = "#4A626D"
TINT = "#E8F3F1"
LINE = "#CFDADD"
WARN = "#9E3B20"
LIGHT = "#F2F5F6"
FONT = Path("/usr/share/fonts/truetype")
NAMES = {
    "B2": "Row8",
    "B3": "A3",
    "B5": "Long",
    "C0": "C0",
    "C5": "C5",
    "C6": "C6",
    "base": "固定分段",
    "gate": "窗内重构",
    "levels": "分层复核",
    "detour": "细格绕行",
}
NAMES.update(heap="堆队列", bucket="桶队列")
FAMILY = {
    "barn": "BARN",
    "room": "Room",
    "maze": "Maze",
    "random": "Random",
    "street": "Street",
    "nav": "Nav2",
}


def fonts():
    for name, f in {
        "ZH": "droid/DroidSansFallbackFull.ttf",
        "Song": "arphic-gbsn00lp/gbsn00lp.ttf",
        "Sans": "liberation/LiberationSans-Regular.ttf",
        "Bold": "liberation/LiberationSans-Bold.ttf",
        "Code": "dejavu/DejaVuSansMono.ttf",
        "Math": "dejavu/DejaVuSans.ttf",
    }.items():
        pdfmetrics.registerFont(TTFont(name, str(FONT / f)))
    for name in ("ZH", "Song", "Sans", "Bold", "Code", "Math"):
        GLYPHS[name] = pdfmetrics.getFont(name).face.charToGlyph


GLYPHS = {}


def runs(text, style):
    active = ""
    fragment = ""
    for ch in str(text):
        trial = [
            style if style in ("Bold", "Sans", "Code") else "Sans",
            "Song" if style == "Song" else "ZH",
            "Math",
            "ZH",
            "Song",
        ]
        selected = next((f for f in trial if GLYPHS[f].get(ord(ch))), None)
        if not selected:
            raise ValueError(("missing glyph", ch, hex(ord(ch))))
        if active != selected:
            if fragment:
                yield active, fragment
            active = selected
            fragment = ""
        fragment += ch
    if fragment:
        yield active, fragment


def width(s, sz, style="Sans"):
    return sum(pdfmetrics.stringWidth(t, f, sz) for f, t in runs(str(s), style))


def text(x, y, s, sz=10.8, color=INK, style="Sans", anchor="left", bound=None):
    total = width(s, sz, style)
    if bound is not None and total > bound + 0.5:
        raise ValueError(("line too long", PAGE, s, round(total, 1), bound))
    if anchor == "right":
        x -= total
    if anchor == "mid":
        x -= total / 2
    if x < 10 or x + total > W - 10 or y > H - 10:
        raise ValueError(("out of area", PAGE, s, x, y, total))
    c.setFillColor(colors.HexColor(color))
    for f, t in runs(str(s), style):
        c.setFont(f, sz)
        c.drawString(x, H - y, t)
        x += pdfmetrics.stringWidth(t, f, sz)


def box(x, y, w, h, fill):
    c.setFillColor(colors.HexColor(fill))
    c.rect(x, H - y - h, w, h, fill=1, stroke=0)


def line(y, x=M, w=D, col=LINE, h=0.6):
    box(x, y, w, h, col)


def para(y, t, x=M, w=D, sz=10.7, lead=17, col=DARK, limit=742):
    # Keep Latin words and most numbers intact when breaking CJK text.
    bits = re.findall(r"[A-Za-z0-9_.%/+−-]+|.", t)
    out = ""
    for bit in bits:
        if width(out + bit, sz) > w and bit[0] not in "，。、！？）》」】]":
            text(x, y, out.strip(), sz, col)
            y += lead
            out = ""
        out += bit
    if out.strip():
        text(x, y, out.strip(), sz, col)
    if y > limit:
        raise ValueError(("paragraph overflow", PAGE, t[-18:], y, limit))
    return y + lead


def head(chapter, title, deck, source):
    global PAGE
    PAGE += 1
    toc.append(title)
    box(M, 27, 13, 13, SEA)
    box(M + 5, 32, 13, 13, BLUE)
    text(M + 28, 39, "MF11    /    CONTINUOUS TRAJECTORY REPAIR", 9, INK, "Bold")
    text(X, 39, chapter, 9, SEA, "Bold", "right")
    line(54, col=INK, h=1)
    text(M, 92, title, 24, INK, "Song", bound=D)
    para(118, deck, sz=10.7, lead=16, limit=140)
    line(778)
    text(M, 795, source, 8.3, MUTED, "Code", bound=D - 52)
    text(X, 795, f"{PAGE:02}   /   {PAGES:02}", 9, SEA, "Bold", "right")
    text(
        M,
        812,
        "Neural-Swept-Volume-Planner    /    静态二维地图与自由 SE(2) 离线研究",
        8.5,
        MUTED,
    )
    text(X, 812, "BASE  63ebcda3", 8.4, MUTED, "Code", "right")


def end():
    c.showPage()


def h2(y, subtitle):
    box(M, y - 11, 3, 13, SEA)
    text(M + 10, y, subtitle, 13, INK, "Bold", bound=D - 10)


def note(y, s, emph=False, h=62):
    color = WARN if emph else SEA
    box(M, y, D, h, "#FAF0EC" if emph else TINT)
    box(M, y, 2.5, h, color)
    para(y + 18, s, M + 12, D - 24, 10.1, 15.2, color, limit=y + h - 8)


def metrics(y, items):
    w = D / len(items)
    line(y)
    for i, (t, k, d) in enumerate(items):
        x = M + i * w
        text(x, y + 19, t, 9.8, MUTED, bound=w - 5)
        text(x, y + 49, k, 23.5, SEA if i == 0 else INK, "Bold", bound=w - 5)
        text(x, y + 67, d, 9.3, DARK, bound=w - 5)
    line(y + 80)


def table(y, cols, records, widths, emphasize=(), rh=22, fs=10):
    s = [D * i / sum(widths) for i in widths]

    def row(v, z, header, mark):
        color = SEA if mark else (MUTED if header else INK)
        if mark:
            box(M, z, D, rh, TINT)
        if header:
            box(M, z, D, rh, LIGHT)
        x = M
        if len(v) != len(s):
            raise ValueError(v)
        for j, (a, w) in enumerate(zip(v, s)):
            text(
                x + (6 if not j else w - 6),
                z + rh * 0.5 + fs * 0.34,
                a,
                fs if not header else fs - 0.6,
                color,
                "Bold" if mark or header else "Sans",
                "left" if not j else "right",
                w - 10,
            )
            x += w
        line(z + rh - 0.4, h=0.4)

    row(cols, y, True, False)
    y += rh
    for i, r in enumerate(records):
        row(r, y, False, i in emphasize)
        y += rh
    line(y, col=DARK)
    return y


def picture(index, top, height, filename=None):
    f = (
        Path(filename)
        if filename
        else next((BASE / "figures").glob(f"{index:02}_*.pdf"))
    )
    asset = PdfReader(f).pages[0]
    w, h = float(asset.mediabox.width), float(asset.mediabox.height)
    scale = min(D / w, height / h)
    x = M + (D - w * scale) / 2
    y = H - top - (height + h * scale) / 2
    if top + height > 776:
        raise ValueError("figure overflow")
    layers.setdefault(PAGE - 1, []).append(
        (asset, Transformation().scale(scale).translate(x, y))
    )


def sheet(tag, file="summary"):
    return rows(BASE / "tables" / tag / (file + ".csv"))


def rows(f):
    with f.open(newline="", encoding="utf8") as h:
        return list(csv.DictReader(h))


def summary(tag, field="all"):
    return {x["method"]: x for x in sheet(tag) if x["dataset"] == field}


def pair(tag, k, b):
    return next(
        r
        for r in sheet(tag, "paired")
        if r["dataset"] == "all" and r["method"] == k and r["ref"] == b
    )


def pct(x, n=1):
    return f"{100*float(x)/n:.2f}%"


def count(r):
    return f"{int(r['ok']):,} / {int(r['n']):,}"


def fmt(r, k, d=2):
    return f"{float(r[k]):.{d}f}"


def spread(a):
    return (
        "[" + ", ".join(f"{100*float(a[k]):.2f}" for k in ("gain_lo", "gain_hi")) + "]"
    )


def overview():
    u = {
        k.removesuffix("_joint"): v
        for k, v in summary("jointcover_original").items()
        if k.endswith("_joint")
    }
    n = summary("maps2_window_fresh")
    j = summary("wave_original")
    head(
        "01     /     结论",
        "让优化器看到验证器发现的碰撞",
        "以完整障碍区域修复轨迹。原始首窗、新图首窗和更换前端的整路结果分别统计。",
        "mf11_report.md    /    mf11_experiments.md    /    mf11_public_benchmarks.md",
    )
    metrics(
        159,
        [
            ("历史窗口 · 35 ms", pct(u["gate"]["rate"]), count(u["gate"])),
            ("新图窗口 · 35 ms", pct(n["gate"]["rate"]), count(n["gate"])),
            ("换前端整路 · 500 ms", pct(j["bucket"]["rate"]), count(j["bucket"])),
        ],
    )
    picture(1, 262, 212)
    h2(512, "收益来自哪里")
    y = para(
        539,
        f"按第 19 页的合并验证，Row8 通过 {u['B2']['ok']} 条，C6 通过 {u['C6']['ok']} 条。直接用完整占据区域修复，保持原有内部分段可通过 {u['base']['ok']} 条。允许在原窗口内重构后，通过 {u['gate']['ok']} 条。整个流程仍以连续时间下界、90 mm 净空和独立复核为准。",
    )
    para(
        y + 7,
        "多次配对试验证实，几何约束与验收对象一致是首要改进。学习提前停止只在程序生成的实体图中有条件地减少计算。迁移到公开图后，成功率损失超过预设的非劣界，最终组合采用纯几何决策。",
    )
    note(
        683,
        "适合开始撰写几何方法和实验证据。当前结果不支持将学习作为必要模块，也没有证明差速可执行性、硬实时性或实车安全性。所有仿真均在离线环境中完成。",
        h=61,
    )
    end()


def method():
    head(
        "02     /     研究问题",
        "从点距离转向真实占据区域",
        "沿用 MF10 的原始轨迹、机器人轮廓、端点及任务编号。方向由接触几何给出，允许失败或未决，只有最终验证可以放行。",
        "cross_original.csv    /    cross_unseen.csv    /    cases/point_region",
    )
    h2(163, "分母的由来")
    para(
        188,
        "原始公开任务 3,850 条。555 条全局起终点非法。其余 3,295 条中，245 条原轨迹直接通过，3,050 条取首个失败窗口。窗口边界恰好违反的 284 条仍作为失败计入。局部成功不能代替整条路线成功。",
    )
    h2(257, "两因素干预")
    data = summary("cross_original")
    second = summary("cross_unseen")
    arms = [
        ("proxy", "点提议"),
        ("proxy_cut", "点提议加反馈"),
        ("solid", "完整实体提议"),
        ("solid_cut", "实体提议加反馈"),
    ]
    table(
        273,
        ["同一求解器", "原组 / 3,050", "扩展 / 833", "均时 ms", "P95 ms"],
        [
            [v, data[k]["ok"], second[k]["ok"], fmt(data[k], "ms"), fmt(data[k], "p95")]
            for k, v in arms
        ],
        [170, 99, 85, 77, 72],
        (3,),
        rh=24,
    )
    para(
        421,
        "保持点验证的对照中，实体提议加反馈从 2,407 次通过点检的任务中找出 62 个首次区域违反，比例 2.58%。MF10 历史实验记录中，C6 的对应失配为 1,659 / 2,502。纯实体主方法不再计算这个条件比率。",
    )
    h2(498, "用验证见证补充约束")
    para(
        524,
        "每条违反记录给出时间、障碍实体、最近点、法向和有效的旋转导数。分离状态用边与顶点的最近点。矩形穿透时在候选分离轴上选择脱离方向，圆柱使用圆心至整车轮廓的带符号距离。非凸或等距切换处可能有多个有效方向。",
    )
    para(
        595,
        "将新见证映射到同一条已接受轨迹的支撑点，保留有用的历史约束，合并时空重复项。求解器每步都重新检查真实几何。一次尝试中的所有更新、重构和失败共用截止时间。",
    )
    note(
        681,
        "直接改变几何表达净增 1,648 条通过。已有实体约束后，反馈仍净增 88 条，配对成功率差为 2.89 个百分点，95% 区间为 [1.95, 3.87]。两种干预解释的失败有重叠，增益不能直接相加。",
        h=65,
    )
    end()


def certificate():
    head(
        "03     /     几何证据",
        "一次碰撞见证与一整段安全证明",
        "发现一处真实违反就可以拒绝当前解。要证明安全，必须覆盖整个时域、整车外轮廓、全部占据实体和地图边界。",
        "solid11.cpp    /    exchange11.py    /    dyadic11.cpp    /    veto11.py",
    )
    picture(7, 148, 260)
    h2(440, "轨迹增量怎样进入安全约束")
    para(
        464,
        "固定时长下，五次 MINCO 系数对内部支撑点呈仿射关系。采用零位置、零速度、零加速度边界的响应矩阵。将航向增量乘包络半径，与平移统一到米。用接触法向和力臂对整车姿态求导，再乘支撑点响应得到 G。",
    )
    box(M, 521, D, 42, LIGHT)
    text(
        M + 12,
        546,
        "min  ½‖z−u‖² + 250‖ξ‖²       Gz + ξ ≥ b,   ξ ≥ 0,   −r ≤ z ≤ r",
        12,
        INK,
        "Code",
        bound=D - 24,
    )
    para(
        585,
        "主方法取零先验 u。缺口 b 按 106 mm 目标计算，窄通道处可改用 94 mm 的优化缓冲。投影对偶坐标更新最多 24 遍。有限步最优性和可行性都不能由子问题保证。最终安全阈值始终为 90 mm。",
    )
    h2(658, "独立检查")
    para(
        683,
        "将每段和导数化为 Bernstein 控制量。时间二分给出平移盒和旋转引起的整车位移上界。整数检查向外包络二进制输入与三角函数误差，另用完整几何谓词复核。连续速度、加速度、拼接、固定端点、截止时间均有独立拒绝条件。数值保护不覆盖定位、地图或跟踪误差。",
        limit=755,
    )
    end()


def timed():
    title = "oneclock_original"
    head(
        "04     /     首次冻结",
        "每种方法每个首窗限时 35 ms",
        "原始 3,050 个窗口。单进程绑核，每个方法以相同状态和同一验收要求开始。失败及超时进入均值和分位数。",
        "oneclock_original.csv    /    tables/oneclock_original/{summary,paired}.csv",
    )
    u = summary(title)
    methods = ["B2", "B3", "B5", "C0", "C5", "C6", "base", "gate"]
    table(
        154,
        ["方法", "通过", "成功率", "均时", "P95", "P99", "超时", "另审"],
        [
            [
                NAMES[k],
                u[k]["ok"],
                pct(u[k]["rate"]),
                fmt(u[k], "ms"),
                fmt(u[k], "p95"),
                fmt(u[k], "p99"),
                u[k]["timeout"],
                fmt(u[k], "audit"),
            ]
            for k in methods
        ],
        [85, 55, 70, 55, 56, 56, 48, 54],
        (6, 7),
        rh=24,
        fs=10,
    )
    para(
        391,
        "时间单位为 ms。均时涵盖求解、实体连续验收、独立整数证书和 GEOS 阈值检查。另审为计时外按原始未加速日程重放的均摊成本，仍可撤销成功。协作式计时允许内核晚返回，超时的候选一律拒绝。",
        sz=10,
        col=MUTED,
    )
    h2(466, "窗内重构对每个基线各自的配对差")
    rr = []
    for k in ("B2", "B5", "C6", "base"):
        r = pair(title, "gate", k)
        rr.append(
            [NAMES[k], r["win"], r["loss"], f"{float(r['gain'])*100:+.2f}", spread(r)]
        )
    table(
        482,
        ["对照", "挽救", "退化", "净增百分点", "95% 区间"],
        rr,
        [100, 60, 60, 100, 144],
        rh=23,
    )
    r = u["gate"]
    note(
        627,
        f"如果必须等留档复核结束才能交付，窗内重构平均 {fmt(r,'with_audit')} ms，P95 为 {fmt(r,'audit_p95')} ms。这个口径包含逐时刻重放，不能用表中的后端时钟替代。",
        True,
        h=58,
    )
    para(
        714,
        "区间按地图整簇配对重采样。历史图是回归与诊断集，已多次使用。冻结后首次评估的独立位图另列。",
        sz=10.1,
        col=MUTED,
    )
    end()


def scoped():
    head(
        "05     /     首次冻结",
        "把失败分成计算损失和几何限制",
        "原始任务。离线构造可以增加内部结点，同时固定总时长和首尾 PVA。每一条离线正例都对应可复查的系数文件。",
        "closure.csv    /    tables/oneclock_original/by_reason.csv    /    navcut.csv",
    )
    rows_ = []
    ledger = rows(BASE / "closure.csv")
    for family in FAMILY:
        s = summary("oneclock_original", family)
        sub = [a for a in ledger if a["dataset"] == family]
        ceiling = sum(r["outcome"] == "feasible" for r in sub)
        r = s["gate"]
        rows_.append(
            [
                FAMILY[family],
                len(sub),
                s["B2"]["ok"],
                s["C6"]["ok"],
                r["ok"],
                pct(r["rate"]),
                ceiling,
            ]
        )
    table(
        154,
        ["数据集", "分母", "Row8", "C6", "重构", "重构率", "离线构造"],
        rows_,
        [84, 49, 57, 48, 53, 75, 80],
        rh=24,
    )
    u = summary("oneclock_original")["gate"]
    h2(359, "为什么其余窗口不能直接用更多迭代解决")
    para(
        383,
        f"固定原始端点与时长时，离线已构造 2,645 条。线上尚有 {2645-int(u['ok'])} 条可解任务未在时限内通过。其余 405 条有四种互斥的否定证据。将这些失败从分母中剔除会抬高统计成功率。",
    )
    segments = [
        (
            "284",
            "窗口端点本身违反",
            "改变内部系数无法移动端点。移到另一段拼接属于整路实验。",
        ),
        (
            "67",
            "完整轮廓通道断开",
            "自由空间外包图仍不连通。保留所有无法证明阻塞的位姿。",
        ),
        ("50", "Nav2 内接圆被阻断", "固定轮廓与地图下，必经净空低于 80.765 mm。"),
        (
            "4",
            "必要路径超过可达长度",
            "给足速度容差和额外路长后，过门长度下界仍大于可用路长。",
        ),
    ]
    for i, (n, k, d) in enumerate(segments):
        y = 456 + 54 * i
        line(y - 10)
        text(M, y + 16, n, 19, WARN, "Bold")
        text(M + 59, y + 6, k, 11, INK)
        text(M + 59, y + 24, d, 10, MUTED, bound=D - 59)
    note(
        683,
        "Nav2 为 0 / 50，未达到 40% 的目标。证明仅针对原始占据定义、地图未知区策略、给定轮廓和 90 mm 要求。更小机器人或不同地图应重新计算。",
        True,
        h=58,
    )
    end()


def reach():
    head(
        "06     /     失败反例",
        "一条容易被误判为无解的轨迹",
        "Random 25-0，第 1712 条任务。固定时长 45.6 s。局部插点、停走拼接和有限次数重定时均未修好。",
        "random.random512-25-0.map.1712    /    closure.csv    /    closed/",
    )
    picture(11, 153, 267)
    h2(454, "迟到的可行见证")
    para(
        481,
        "另用带时间伸缩的样条和内近似锥约束优化，还原到原时长后得到 480 段。数值求解器返回近似求解状态。只有恢复原始几何、端点和时限要求，再逐段核对运动学与连续净空，才能把它计入离线可行集。",
    )
    metrics(
        546,
        [
            ("连续净空下界", "90.000091", "单位 mm"),
            ("取样距离上界", "90.214656", "非精确极小值"),
            ("离线耗时", "约 16.7 s", "不计入在线成功"),
        ],
    )
    para(
        655,
        "另外四个窗口有反向证据。以最大平移速度乘总时长上界限制可走路径。在放宽后的连通图上逐一核对有向边的必要路长，即使允许绕出扩展区域，仍缺至少 27.59、6.32、9.89 和 6.98 m。",
    )
    para(
        721,
        "约 91 纳米的下界裕量无法覆盖真实系统的定位误差。该见证只回答输入几何上的存在性。",
        sz=10.1,
        col=WARN,
    )
    end()


def entire():
    head(
        "07     /     整条路线",
        "改变窗口边界和更换前端的收益",
        "整路计算从静态地图已加载的起终点输入开始。保留 3,295 个有效任务，包括原本就无需修复的 245 条。总预算 500 ms，额外存档复核单列。",
        "tables/route_total    /    tables/boundroute_original    /    tables/wave_original",
    )
    picture(15, 153, 226)
    h2(416, "不能把重搜的结果归给首块修复")
    a = summary("route_total")
    b = summary("boundroute_original")
    w = summary("wave_original")
    data = [
        ("保留原始独立块", a["locked"]),
        ("合并或扩展支撑域", a["expand"]),
        ("原前端加分轴证书", b["multi"]),
        ("更换前端加分轴证书", b["axial"]),
        ("固定新图 · 堆队列", w["heap"]),
        ("固定新图 · 桶队列", w["bucket"]),
    ]
    table(
        435,
        ["协议", "严格通过", "均时 ms", "P95 ms", "额外复核 ms"],
        [[k, v["ok"], fmt(v, "ms"), fmt(v, "p95"), fmt(v, "audit")] for k, v in data],
        [186, 72, 76, 76, 99],
        (5,),
        rh=22,
    )
    para(
        616,
        "表中每两行构成一对。图中右列为两者都按时返回的数量，包含拒绝。更换前端可以调整中间航向和分段时间。离线证据将整路通过数限定为 3,123 条，另有 172 条在此几何上断开。",
    )
    note(
        690,
        "保留原前端时，先识别全部失败块，独立支撑分别修复，相关支撑合并。另起的全路线搜索允许换通道。不同出发条件下的时间和成功率分别报告。",
        h=56,
    )
    end()


def independent():
    t = "maps2_window_fresh"
    r = "maps2_route_fresh"
    head(
        "08     /     新位图确认",
        "新拓扑、同一对起终点和三种轮廓",
        "从 Moving AI 的 MAPF 静态地图中提取单个起终点对。对旋转与镜像后的占据掩码去重。此前使用过的三幅位图另列。",
        "maps2/lock.json    /    tables/maps2_window_fresh    /    tables/maps2_route_fresh",
    )
    metrics(
        154,
        [
            ("30 幅未用位图", "2,880", "含 700 个非法端点"),
            ("局部 · 只计需修复者", "1,617", "另有 563 个直接安全"),
            ("整路 · 全部有效任务", "2,180", "共用每条路线的总预算"),
        ],
    )
    u = summary(t)
    h2(268, "局部 35 ms 复核")
    table(
        284,
        ["方法", "严格通过", "成功率", "均时 ms", "P95 ms", "另审 ms"],
        [
            [
                NAMES[k],
                count(u[k]),
                pct(u[k]["rate"]),
                fmt(u[k], "ms"),
                fmt(u[k], "p95"),
                fmt(u[k], "audit"),
            ]
            for k in ("B2", "B5", "C6", "base", "levels", "gate")
        ],
        [96, 88, 63, 62, 63, 63],
        (5,),
        rh=22,
    )
    a = pair(t, "gate", "B2")
    b = pair(t, "gate", "levels")
    para(
        462,
        f"与 Row8 相比，挽救 {a['win']} 条，退化 {a['loss']} 条，成功率差 {100*float(a['gain']):.2f} 个百分点，按地图聚类的 95% 区间为 {spread(a)}。同一求解器下，共享时间覆盖树相比分层检查的配对差为 {100*float(b['gain']):+.2f} 个百分点。",
    )
    h2(549, "从起终点开始的 500 ms 全路线结果")
    w = summary(r)
    table(
        568,
        ["搜索", "严格通过", "成功率", "均时 ms", "P95 ms", "另审 ms"],
        [
            [
                ("原方向搜索" if k == "axial" else NAMES[k]),
                count(w[k]),
                pct(w[k]["rate"]),
                fmt(w[k], "ms"),
                fmt(w[k], "p95"),
                fmt(w[k], "audit"),
            ]
            for k in ("axial", "heap", "bucket")
        ],
        [96, 88, 63, 62, 63, 63],
        (2,),
        rh=22,
    )
    para(
        685,
        "每图固定 32 对，轮廓为矩形、U 形和此前未使用的 hook11。未借用测试图训练或选模。首次使用位图并不保证其生成器或城市来源也全部未见。这里不测多智能体避碰。",
        col=MUTED,
        sz=10.2,
    )
    end()


def recorded():
    head(
        "09     /     实测地图的离线试验",
        "更密的像素会改变搜索瓶颈",
        "采用两份作者公开的实测地图。栅格分辨率、原点、朝向和未知区策略跟随各自配置。轮廓和起终点组合由研究程序指定。",
        "scan_book.csv    /    tables/oneclock_ros2    /    tables/oneclock_rosplus",
    )
    picture(12, 149, 258)
    h2(437, "保持同一局部 35 ms 截止")
    rr = []
    for title, k in (("第一组", "oneclock_ros2"), ("迁移组", "oneclock_rosplus")):
        u = summary(k)
        rr.append(
            [
                title,
                u["gate"]["n"],
                u["B2"]["ok"],
                u["C6"]["ok"],
                u["gate"]["ok"],
                u["detour"]["ok"],
                fmt(u["detour"], "p95"),
            ]
        )
    table(
        455,
        ["地图任务", "分母", "Row8", "C6", "重构", "细格绕行", "绕行 P95 ms"],
        rr,
        [82, 53, 53, 52, 52, 76, 93],
        rh=24,
    )
    para(
        557,
        "第一组的 169 个窗口中，95 个有独立验证的构造，60 个端点违反，14 个有乐观图仍然断开的证据。这个离线分类不享有 35 ms 成绩。360 个起终点中另有 21 个端点非法，88 个有断连证据，其余 251 个已取得全路证明。",
    )
    note(
        645,
        "地图出自 Glass-aware SLAM project 和 warehouse_project。我们只在静态占据图上离线运算，不重放真实控制，不评价玻璃检测、建图精度、动态避障或底盘跟踪能力。两幅图不足以支持真实场地总体泛化的统计推断。",
        h=75,
    )
    end()


def synthesis():
    head(
        "10     /     合成场景",
        "先看解析方法可以走多远",
        "合成任务仍使用原定义的点障碍，按整车轮廓对点做连续距离检查。它与完整占据图是两个不同的问题。",
        "eval_independent.csv    /    eval_shapes.csv    /    tables/budgets",
    )
    u = summary("eval_independent")
    w = summary("eval_shapes")
    labels = [
        ("B2", "Row8"),
        ("B3", "A3"),
        ("B5", "Long"),
        ("C6", "C6"),
        ("fast_base", "实体核校正"),
        ("fast_bandrand-2", "随机带中心"),
        ("fast_bandhand-2", "手工带中心"),
        ("fast_policy1-1101", "学习种子 1101"),
        ("fast_policy1-1102", "学习种子 1102"),
        ("fast_policy1-1103", "学习种子 1103"),
        ("fast_bandcoarse-2", "解析五档搜索"),
    ]
    table(
        153,
        ["方法", "独立 / 1,600", "新轮廓 / 400", "均时 ms", "P95 ms", "更新次数"],
        [
            [
                v,
                u[k]["ok"],
                w[k]["ok"],
                fmt(u[k], "ms", 3),
                fmt(u[k], "p95", 3),
                fmt(u[k], "steps"),
            ]
            for k, v in labels
        ],
        [117, 98, 87, 71, 66, 70],
        (10,),
        rh=22,
    )
    h2(453, "独立种子的 1,600 个任务")
    para(
        477,
        "解析带搜索相对 Long 多通过 300 条，没有损失原成功。增益 18.75 个百分点，95% 配对区间为 [16.88, 20.69]。未见轮廓为 388 / 400。均时包含未成功样本，额外复核均摊约 5.20 ms。",
    )
    para(
        539,
        "验证集独立选轮次。学习带中心能改善单点选择，多个控制点上的方向仍可能无法拼接。对低维平移带直接评估五档候选，再联合选择一条路径，是这个分布上更强的比较对象。",
    )
    note(
        636,
        "共同成功的 1,279 个任务里，解析法与 Long 的平均长度为 17.792 和 17.139 m，jerk 积分为 2.323 和 4.368，峰值侧向速度均值约 0.411 和 0.195 m/s。解析法成功率更高，也带来更明显的侧向运动。",
        True,
        h=76,
    )
    end()


def learned():
    head(
        "11     /     神经引导",
        "学习停止的收益能否迁移",
        "与相同八步几何优化器配对，只在第二步后有条件地决定是否继续。以配对成功率差的 95% 下界高于 −1 个百分点作为非劣判据。",
        "tables/risk_*    /    tables/late_*    /    rejection_oracle.csv",
    )
    h2(158, "先评估后续接触信息")
    para(
        183,
        "841 个程序图修复任务。不设时间截止，最多八步。全行更新通过 238 个，假定知道哪些行持续活跃时通过 237 个，提前知道新增行通过 240 个。七种有限策略事后联合也只有 257 条。这个上限只针对已执行的候选。",
    )
    h2(265, "按实际代价学习提前停止")
    items = [
        ("程序留出", "holdout"),
        ("程序迁移", "transfer"),
        ("原公开", "original"),
        ("新公开", "challenge"),
    ]
    data = []
    for label, split in items:
        tag = "risk_" + split
        s = summary(tag)
        a = pair(tag, "net1101", "full")
        data.append(
            [
                label,
                s["full"]["n"],
                s["full"]["ok"],
                s["net1101"]["ok"],
                spread(a),
                pct(a["query_reduction"]),
                pct(a["time_reduction"]),
            ]
        )
    table(
        284,
        ["测试", "分母", "全程", "学习", "成功差区间", "少查", "省时"],
        data,
        [72, 50, 48, 48, 125, 64, 64],
        rh=24,
        fs=9.9,
    )
    para(
        430,
        "主种子 1101，另用 1102、1103 重训。表中查询和时间以正数表示减少，区间单位为百分点。网络只使用当时可见的几何、约束和进度量，在独立验证集定阈值。失败样本消耗一并计入。",
        col=MUTED,
        sz=10,
    )
    h2(508, "保留正结果的适用条件")
    para(
        534,
        "程序图上成功率非劣，首组查询降幅区间为 [33.78%, 43.25%]。但固定四步同样有竞争力。原公开组有 32 个净损失，新增公开组有 19 个净损失，两组都不能确认非劣。无法把程序分布的成本收益推广给真实地图。",
    )
    para(
        607,
        "另一次实验改为学习局部重搜选择。在 1,306 条公开修复上，从 1,104 降为 1,088。后端均时只少 3.11%。三个网络分别为 1,088、1,089、1,089 条，不能靠换种子解决。",
    )
    note(
        690,
        "在第 19 页的固定执行记录中，即使能免费跳过全部失败，最多节时 5.21%。若再放弃最耗时的 30 个成功，最多节时 9.62%。这只限制纯提前停止方法。",
        h=55,
    )
    end()


def safety():
    head(
        "12     /     计算与复核",
        "减少重复验证，不省略未决区间",
        "复核成本独立于求解器质量。下图使用同一批 3,050 个窗口，比较保持相同验证判据时，如何减少 Python 调度和多次空间查询。",
        "tables/veto_original    /    tables/together_original    /    tables/book.json",
    )
    picture(13, 151, 242)
    h2(421, "相同求解器和相同截止时间")
    para(
        446,
        "在成对运行的共享树实验里，分层检查通过 2,569 条，共享树通过 2,618 条，挽救 52 条、损失 3 条。均时从 10.56 降到 8.14 ms，P95 从 28.18 降到 20.77 ms。地图聚类的时间降幅区间为 [21.52%, 24.10%]。",
    )
    para(
        517,
        "共享树用同一中点的真实净空和该子区间的最坏运动，同时支持自适应与均匀中点覆盖所需的两个判据。无法证明时继续分裂或回到逐层检查。覆盖区间可以共用，不同分辨率的采样点不能随意混用。",
    )
    a = json.loads((BASE / "tables/book.json").read_text())
    metrics(
        586,
        [
            ("归档实验组", str(a["proofs"]), "不合并重复样本"),
            ("正证记录", f"{a['checks']:,}", "核对系数与时长"),
            (
                "不同几何与轨迹组合",
                f"{a['distinct_grid_body_trajectory']:,}",
                "按三项摘要去重",
            ),
        ],
    )
    note(
        688,
        f"独立复核未观察到错误放行。另有 {a['rejected_flags']} 条被拒绝的记录触发复核告警，均保留。重复出现的同一轨迹不能作为独立安全样本。有限复核没有给出未来错误率为零的保证。",
        h=61,
    )
    end()


def resource():
    head(
        "13     /     计算量控制",
        "去掉时钟限制后还差多少",
        "历史 3,050 个首窗。固定原有端点、内部支撑时刻和段时长，分别限制更新次数与求解器的几何调用。全部运行采用相同终验。",
        "resource11.json    /    tables/resource.csv    /    tables/resource_timed",
    )
    h2(164, "每次改变一种限额")
    labels = ["k4", "k8", "k16", "q300", "q1000"]
    tests = [summary("resource_" + k) for k in labels]
    options = {
        "B2": "Row8",
        "B5": "Long",
        "C6": "C6",
        "base": "固定实体",
        "fast_bandcoarse-2": "解析五档",
        "fast_policy1-1101": "学习带中心",
    }
    table(
        184,
        ["方法", "4 步", "8 步", "16 步", "300 次", "1,000 次"],
        [[title] + [g[k]["ok"] for g in tests] for k, title in options.items()],
        [119, 70, 70, 70, 78, 83],
        (3,),
        rh=23,
        fs=10.5,
    )
    para(
        370,
        "表中为严格成功数。两列查询对照最多更新八步。旧方法计点距离，实体方法计实体对。单次代价不等。整批调用跨限后拒绝，记录实际超支，不裁剪独立验证。",
    )
    g = tests[1]
    para(
        421,
        f"同为八步且不受 35 ms 限制，固定支撑的实体法比 Row8 净多通过 {int(g['base']['ok'])-int(g['B2']['ok']):,} 例。允许内部重构的单独诊断通过 {int(g['gate']['ok']):,} 例，不能纳入相同支撑、相同步数的比较。",
    )
    h2(497, "同一求解器与 35 ms 预算")
    ids = ["base", "fast_bandhand-2", "fast_bandrand-2", "fast_bandcoarse-2"] + [
        "fast_policy1-" + str(i) for i in (1101, 1102, 1103)
    ]
    g = summary("resource_timed")
    table(
        514,
        ["提议", "通过", "均时 ms", "P95 ms", "平均实体对"],
        [
            [
                title,
                g[k]["ok"],
                fmt(g[k], "ms"),
                fmt(g[k], "p95"),
                fmt(g[k], "queries", 0),
            ]
            for k, title in zip(
                ids,
                [
                    "零先验",
                    "手工带中心",
                    "随机带中心",
                    "解析五档",
                    "学习 1101",
                    "学习 1102",
                    "学习 1103",
                ],
            )
        ],
        [145, 77, 89, 88, 94],
        (0,),
        rh=21,
        fs=10.2,
    )
    para(
        709,
        "同一批输入上的三个训练种子分别列出。一个非零初始位移占一步。查询不含另外执行的证明和归档复核，在线时间包含所有候选，归档计时单列。",
    )
    end()


def turns():
    head(
        "14     /     失败后的验证",
        "转角处，几厘米的偏移改变了路径",
        "从已封存的失败记录提出假设，再更换起终点进行检验。这里不回填原始成绩。所有在线补救都使用同一份剩余时间和独立验证。",
        "maps2_late/adjudication.csv   /   junction/tasks.csv   /   tables/junction_window",
    )
    directory = BASE / "maps2_late"
    unknown = [
        x
        for x in rows(directory / "adjudication.csv")
        if x["fresh"] == "1" and x["kind"] == "window" and x["state"] == "unknown"
    ]
    assert len(unknown) == 39 and all(x["post_stage"] for x in unknown)
    counts = [
        sum(x["post_stage"].startswith(label) for x in unknown)
        for label in ("witness", "span", "time_witnesses", "bend")
    ]
    assert counts == [18, 2, 4, 15]
    h2(164, "离线排查 · 39 个未定性窗口全部找到合格轨迹")
    metrics(
        182,
        [
            (a, str(n), b)
            for n, (a, b) in zip(
                counts,
                [
                    ("延长计算", "原求解流程"),
                    ("扩大搜索域", "保持原时长"),
                    ("改时间分配", "同时放宽展开数"),
                    ("偏移转向", "全部为仓库 U 形"),
                ],
            )
        ],
    )
    para(
        287,
        "U 形车体通过 1 m 宽的十字路口时，在格心转动容易撞角。保持格心图其他条件相同，允许候选边在转向中平移，39 个窗口中由 19 个变为 34 个成功。上方数字只记每个步骤第一次找到的正例。",
    )
    h2(367, "35 ms 复验 · 原地图上的新端点")
    g = summary("junction_window")
    n = int(g["gate"]["n"])
    para(
        393,
        f"从迷宫和仓储的第二份任务表按编号等距抽样，排除和第一份样本相同及反向的端点对。四种轮廓全部配对，进入修复的窗口共 {n:,} 个。控制组与偏移组仅在原搜索失败且还有时间时尝试补救。",
    )
    table(
        449,
        ["方法", "严格成功", "比例", "均时 ms", "P95 ms", "超时"],
        [
            [
                name,
                g[k]["ok"],
                pct(g[k]["rate"]),
                fmt(g[k], "ms"),
                fmt(g[k], "p95"),
                g[k]["timeout"],
            ]
            for k, name in [
                ("B2", "Row8"),
                ("C6", "C6"),
                ("gate", "原几何方法"),
                ("centred", "再试格心旋转"),
                ("swing", "允许偏移转向"),
            ]
        ],
        [131, 75, 70, 77, 75, 65],
        (4,),
        rh=22,
        fs=10.4,
    )
    p = pair("junction_window", "swing", "centred")
    para(
        618,
        f"对格心补救，偏移补救多通过 {p['win']} 条，失去 {p['loss']} 条。配对成功率差为 {100*float(p['gain']):+.2f} 个百分点，按地图聚类的 95% 区间为 [{100*float(p['gain_lo']):+.2f}, {100*float(p['gain_hi']):+.2f}]。新端点仍共用旧地图，不能作为新的地图级外推证据。",
    )
    note(
        688,
        "另一个迷宫整路案例通过车体轮廓的支撑距离构造弯道，原几何重新验证通过。离线构造与复核分别约为 1.34 s 和 0.93 s，超出 500 ms 整路预算。",
        True,
        h=60,
    )
    end()


def recovery():
    head(
        "15     /     验证与补救",
        "转弯的瓶颈出在验证阶段吗",
        "对相同输入去掉截止时间，检查仍失败的原因。然后恢复 35 ms 截止，以相同几何标准检验更紧的扫掠外包络。两次实测各自配对，不能互相回填。",
        "junction_capacity   /   sweepbox_tests   /   junction_boxes   /   junction_fresh",
    )
    h2(163, "保留展开上限，去掉 35 ms 截止")
    a = summary("junction_capacity")
    metrics(
        181,
        [
            (v, count(a[k]), fmt(a[k], "ms") + " ms 平均时间")
            for v, k in [
                ("原几何方法", "gate"),
                ("格心转向", "centred"),
                ("允许偏移", "swing"),
            ]
        ],
    )
    para(
        279,
        "偏移转向在原方法未通过的 41 条任务上构造出合格轨迹。其中 39 条在先前的 35 ms 测量中超时。对这 41 条轨迹单独重放，附加几何检查平均用时由 19.32 降至 8.05 ms。",
    )
    h2(350, "恢复共同截止 · 新旧端点实测")
    v = []
    for key, label in [("junction_boxes", "复测"), ("junction_fresh", "新端点")]:
        g = summary(key)
        for k, name in [
            ("swing", "偏移，原检查"),
            ("gate_box", "原方法，外框"),
            ("centred_box", "格心，外框"),
            ("swing_box", "偏移，外框"),
        ]:
            x = g[k]
            v.append(
                [
                    label + " · " + name,
                    count(x),
                    pct(x["rate"]),
                    fmt(x, "ms"),
                    fmt(x, "p95"),
                    x["timeout"],
                ]
            )
    table(
        370,
        ["组别与方法", "严格成功", "比例", "均时 ms", "P95 ms", "超时"],
        v,
        [163, 86, 67, 63, 62, 47],
        (3, 7),
        rh=21,
        fs=10.1,
    )
    p = pair("junction_fresh", "swing_box", "centred_box")
    q = pair("junction_fresh", "swing_box", "swing")
    para(
        586,
        f"第三份任务表排除前两组使用过的双向端点对。偏移加外框相对原偏移算法挽救 {q['win']} 条、损失 {q['loss']} 条。使用相同外框时，偏移相对格心的差值为 {100*float(p['gain']):+.2f} 个百分点，地图聚类 95% 区间 {spread(p)}。",
    )
    note(
        676,
        "只有 9 幅地图。同一幅图可能贡献多个相似的交叉口和轨迹，不能将这些重复现象视为许多次独立的跨地图验证。",
        h=63,
    )
    end()


def extra():
    head(
        "16     /     补充复测",
        "同一验证器与更早的合成任务",
        "两个问题分别使用原始定义。公开窗口全部使用相同的共享时间覆盖树。合成任务只有原始点障碍物，不能作为完整占据区域的证据。",
        "tables/uniform_original    /    tables/historic_6100    /    mf9_replay_manifest.csv",
    )
    h2(162, "所有基线使用共享时间覆盖 · 3,050 个首窗")
    arms = ["B2", "B3", "B5", "C0", "C5", "C6", "base", "gate"]
    g = summary("uniform_original")
    table(
        179,
        ["方法", "成功", "比例", "均时 ms", "P95 ms", "超时", "含回放均时"],
        [
            [
                NAMES[k],
                g[k]["ok"],
                pct(g[k]["rate"]),
                fmt(g[k], "ms"),
                fmt(g[k], "p95"),
                g[k]["timeout"],
                fmt(g[k], "with_audit"),
            ]
            for k in arms
        ],
        [102, 54, 69, 68, 67, 52, 87],
        (6, 7),
        rh=21,
        fs=10.2,
    )
    p = pair("uniform_original", "gate", "B2")
    para(
        401,
        f"在本轮，窗内重构较 Row8 新增 {int(p['win']):,} 条，损失 {p['loss']} 条，净增 {100*float(p['gain']):.2f} 个百分点，地图聚类区间 {spread(p)}。该组为补充复测，同一个窗口没有获得两次尝试或两份预算。",
    )
    h2(481, "MF9 原编号 · 6,100 条合成点任务")
    g = summary("historic_6100")
    labels = [
        ("B2", "Row8"),
        ("B5", "Long"),
        ("C6", "C6"),
        ("fast_base", "零先验"),
        ("fast_bandcoarse-2", "解析五档"),
    ]
    table(
        500,
        ["方案", "成功", "比例", "均时 ms", "P95 ms", "超时"],
        [
            [
                title,
                g[k]["ok"],
                pct(g[k]["rate"]),
                fmt(g[k], "ms"),
                fmt(g[k], "p95"),
                g[k]["timeout"],
            ]
            for k, title in labels
        ],
        [117, 72, 78, 82, 81, 65],
        (4,),
        rh=21,
        fs=10.3,
    )
    p = pair("historic_6100", "fast_bandcoarse-2", "B5")
    para(
        656,
        f"解析五档相对 Long 的成功率差为 {100*float(p['gain']):+.2f} 个百分点，按场景配对区间 {spread(p)}。按相同输入重新求解，共 13 个方法配置，3 个训练种子独立列出。",
    )
    para(
        715,
        "这是历史回测。不得把这 6,100 条重复计入新种子组，也不能将其与公开地图的成功率直接相加。",
        sz=10.3,
        limit=751,
    )
    end()


def boxes():
    head(
        "17     /     连续外包络",
        "何时可以跳过整段的中点查询",
        "外包络只能提前排除已证安全区间。其余区间仍按原标准细分。下面只用同一轮实验检验增加包围盒的实际代价，保留所有失败。",
        "tables/uniform_boxes   /   sweepbox11.py   /   mf11_paper_contributions.md",
    )
    h2(164, "位姿控制量如何约束旋转扫掠")
    para(
        191,
        "取五次 Bernstein 控制位姿，分别变换所有轮廓顶点。平移是控制点的凸组合。对旋转在当前角度展开，角度的一次项加权后抵消，二阶余项由车体包络半径和连续航向角的方差控制。",
    )
    note(
        253,
        "每侧扩张半径乘以角度跨度平方的八分之一，再加净空、数值保护和两套检查末层所需的最大运动余量。地图外墙单独检查，圆柱额外计入半径。",
        True,
        h=61,
    )
    para(
        341,
        "720 个带旋转、平移、轮廓缩放、圆柱或栅格的随机样本中，三种实现都判定 286 个通过、434 个有违反见证。另测两个端点都安全但中间碰撞、距墙及障碍物仅差 0.1 微米的阈值样例。",
    )
    h2(416, "原有 3,050 个窗口 · 35 ms 同轮比较")
    g = summary("uniform_boxes")
    table(
        437,
        ["方法", "严格成功", "比例", "均时 ms", "P95 ms", "超时"],
        [
            [
                name,
                g[k]["ok"],
                pct(g[k]["rate"]),
                fmt(g[k], "ms"),
                fmt(g[k], "p95"),
                g[k]["timeout"],
            ]
            for k, name in [
                ("B2", "Row8 + 外框"),
                ("C6", "C6 + 外框"),
                ("base_shared", "固定支撑"),
                ("base", "固定支撑 + 外框"),
                ("gate_shared", "窗内重构"),
                ("gate", "窗内重构 + 外框"),
            ]
        ],
        [144, 76, 69, 76, 73, 55],
        (3, 5),
        rh=21,
        fs=10.4,
    )
    p = pair("uniform_boxes", "gate", "gate_shared")
    para(
        612,
        f"窗内重构加外框后，时延变化为 {float(p['delta_ms']):+.2f} ms，配对区间 [{float(p['delta_ms_lo']):+.2f}, {float(p['delta_ms_hi']):+.2f}]。多通过 {p['win']} 条，失去 {p['loss']} 条。",
    )
    para(
        677,
        "长直窄道可以一次排除许多区间，旋转或斜行时外框可能覆盖相邻障碍，产生额外计算。不能由专门选择的 41 条轨迹推断全部任务按相同比例加速。",
    )
    end()


def outside():
    head(
        "18     /     数值优化对照",
        "换掉优化器能解释主要收益吗",
        "三条路线使用相同的初始支撑点、完整实体和最终否决条件。每个任务限时 35 ms。各方法有独立的内部更新上限，外层只按相同总时间比较。",
        "reference11.cpp    /    controlled11.json    /    portfolio_limits11.json",
    )
    h2(166, "支撑点固定时，L-BFGS 有竞争力")
    table(
        187,
        ["提议器", "历史组", "有重构", "新端点", "有重构", "历史均时变化 ms"],
        [
            ["约束交换", "2,392", "2,625", "1,115", "1,324", "5.42 → 6.52"],
            ["L-BFGS", "2,428", "2,622", "1,173", "1,324", "5.11 → 5.87"],
            ["STOMP 采样", "2,317", "2,606", "1,111", "1,318", "6.49 → 7.15"],
        ],
        [110, 62, 68, 62, 68, 131],
        (1,),
        rh=25,
    )
    y = para(
        312,
        "历史组有 3,050 条，同图新端点有 1,496 条。每种提议器都可接入相同的重构，列中比较同一轮有无该权限。三种优化器各有优劣。固定支撑的 L-BFGS 两组分别领先约束交换 36 条和 58 条。允许重构后差异变小。",
    )
    para(
        y + 8,
        "STOMP 连接上游实现，固定主种子 94061。这里允许在真实检查通过时接收扰动轨迹。另保留只接收上游更新的对照、两个独立种子和线搜索失败。不能由这次适配推断其他平台上的性能。",
    )
    h2(469, "知道每个算法的结果以后，再选能省多少")
    y = para(
        495,
        "给七个后端逐一记账。先选代价最低的方法，若成功数不足，按改成成功所需的附加成本从小到大替换。每次替换增加一个成功，可得固定代价表的理想上限。在线模型不知道这些结果。",
    )
    para(
        y + 8,
        "原组上要求达到同轮主算法的 2,631 个成功时，理想节时 26.59%。改用较快的 L-BFGS 重构作参照，上限为 14.89%。进一步要求所有候选都有重构权限，即使不约束成功数，最多也只能节省 7.61%。",
    )
    note(
        671,
        "在这组有限方法中，学习挑选后端的空间取决于参照和可选集合。没有证据说明最值得做的是训练更大的分类器。后续实验直接检查几何判据之间的重复计算。",
        h=64,
    )
    end()


def joint():
    head(
        "19     /     推荐实现",
        "一次划分时间，同时验证两种几何界",
        "同一时间区间只有同时满足两套保守条件才可排除。边界未决时回到原判据。12 种方法交错运行，各自共享一个 35 ms 截止时间。",
        "jointcover_original    /    joint_trial11.json    /    tables/factor_original",
    )
    g = summary("jointcover_original")
    arms = [
        ("B2_joint", "MF9 Row8"),
        ("B3_joint", "MF9 A3"),
        ("B5_joint", "MF9 Long"),
        ("C0_joint", "MF10 C0"),
        ("C5_joint", "MF10 C5"),
        ("C6_joint", "MF10 C6"),
        ("base_joint", "原支撑点"),
        ("refine_wide_joint", "L-BFGS 加重构"),
        ("gate", "分开检查，加重构"),
        ("gate_joint", "合并检查，加重构"),
    ]
    table(
        159,
        ["3,050 个首窗", "通过", "比例", "均时", "P95", "P99", "超时", "另计回放"],
        [
            [
                v,
                g[k]["ok"],
                pct(g[k]["rate"]),
                fmt(g[k], "ms"),
                fmt(g[k], "p95"),
                fmt(g[k], "p99"),
                g[k]["timeout"],
                fmt(g[k], "audit"),
            ]
            for k, v in arms
        ],
        [122, 46, 62, 49, 48, 48, 44, 71],
        (9,),
        rh=21.6,
        fs=9.8,
    )
    para(
        417,
        "单位为 ms。各列含失败。回放为额外全样本均时，仅可撤销成功。最后一行连同回放均时 41.85 ms、P95 为 133.37 ms。35 ms 是带超时拒绝的协作式后端预算。",
        col=MUTED,
        sz=10,
    )
    h2(474, "对同一修复方法，均时减少 26.35%")
    y = para(
        500,
        "按地图聚类的 95% 区间为 [24.76%, 27.64%]。2,630 个共同解的系数和时长相同，新增 4 个成功都涉及截止，校正后 p = 0.50。与 L-BFGS 重构相比，净多 9 个成功也未获显著支持，且后者更快。",
    )
    para(
        y + 7,
        "相对同轮 Row8、Long、C6 各多通过 1,778、2,060、1,834 条，均未丢失对方成功。对 Row8 增加 58.30 个百分点，地图簇区间 [51.14, 64.74]。这是同一批历史任务，不能充当新图的独立确认。",
    )
    note(
        678,
        "另做 2×2 交叉实验。合并检查后，再加方向筛查少算 27.23% 的求解器实体对，在线总时长仅下降 1.17%。查询次数与完整时延应分开评价。",
        h=61,
    )
    end()


def outline():
    head(
        "20     /     轮廓反例",
        "凹口里究竟有没有实体材料",
        "同一份多项式、同一时刻和同一占据区域，只改变车体局部材料的有无。蓝绿色轨迹的正证来自整段包围，曲线上的绘图采样只用来解释。",
        "figures/17_notch    /    mf11_public_benchmarks.md    /    mf11_research_log.md",
    )
    picture(17, 153, 245)
    h2(435, "把缺口填平，原本合格的运动会被否决")
    y = para(
        462,
        "矩形轮廓的 664 条合格轨迹全部允许去掉凹口处的材料。反向取一条确实利用凹口转动的轨迹。填平后，存在一个明确的时刻，一对材料点的距离只有 83.862009 mm，低于要求的 90 mm。",
    )
    para(
        y + 8,
        "保留凹口时，用三个闭矩形的并集精确表示该轮廓。27 个二分叶区间覆盖整个时间域，再用 30 个叶区间检查导数。这一判断用原始浮点系数所代表的二进制数，逐项核对 15 段的时长与地图。",
    )
    note(
        668,
        "两种轮廓分别求解时都有可行轨迹。反例只证明用凸包替代真实轮廓会丢掉一条合格的运动，不能由此推断矩形车体无法到达目标。",
        h=66,
    )
    end()


def nav():
    head(
        "21     /     不可行的几何证据",
        "Nav2 的 50 个失败有共同的上界",
        "窗口和整路都要求越过图中相应的封闭障碍链。去掉截止，释放内部结点，甚至任意改变车体朝向，仍然不能在给定地图和轮廓下留下 90 mm。",
        "figures/18_barrier    /    portable    /    mf11_public_benchmarks.md",
    )
    picture(18, 151, 269)
    h2(452, "允许车体变小，再证明连通性被切断")
    y = para(
        478,
        "只保留车体参考点周围、在任何朝向都属于车体的圆盘。将占据角点与该半径及净空组合，若两个禁止区域有重叠，则中心连线是参考点不能跨越的边。连成闭链后，用不同的绕数分开首末位置。",
    )
    para(
        y + 8,
        "从 716 个角点和 13,270 条候选边中取三条链，分别含 12、14、14 个角点。逐例检查原始栅格和端点，50 对都必须经过净空低于 80.765 mm 的位置。单窗分母仍保留全部 50 次失败。",
    )
    note(
        677,
        "缩放像素、更改未知区策略、减小车体或降低安全距离会定义另一个问题。这个证据支持在原协议下停止追逐 Nav2 的 40% 目标。",
        True,
        h=63,
    )
    end()


def barncase():
    head(
        "22     /     地图解释",
        "补回内部柱体和换成方格是两件事",
        "在全部 300 张 BARN 图上核对柱体和栅格，原始 274 个窗口做同输入交错复跑。额外比较只诊断几何表示，不改正式分母。",
        "tables/interior    /    tables/primitive    /    mf11_public_benchmarks.md",
    )
    metrics(
        158,
        [
            ("有差异的位图", "236", "共 300 张"),
            ("缺少的内部柱体", "3,193", "均在满占据九宫格中"),
            ("有删减的窗口", "218", "原有 274 个窗口"),
        ],
    )
    h2(279, "重新运行优化器")
    table(
        298,
        ["使用的障碍", "端点拒绝", "通过 / 274", "均时 ms", "P95 ms"],
        [
            ["XML 的圆柱", "6", "268", "5.09", "13.32"],
            ["补全缺失圆柱", "6", "268", "5.13", "13.45"],
            ["整张图按实心方格", "7", "256", "5.47", "13.41"],
        ],
        [175, 80, 90, 80, 80],
        (0,),
        rh=24,
    )
    para(
        423,
        "补全圆柱后，268 个共同成功的系数摘要完全相同。改用实心方格则少 12 例，7 例在有删减组，5 例在未删减组。按图聚类，成功率变化 −4.38 个百分点，95% 区间 [−6.93, −2.19]。",
    )
    h2(505, "冻结旧曲线，只换障碍")
    para(
        533,
        "对 268 幅图的 1,171 条去重轨迹，补回圆柱后全部通过，改成实心方格后有 861 条违反。对主方法的 268 条原轨迹，257 条在方格约定下出现违反。重新优化能适应许多这样的变化。",
    )
    note(
        655,
        "协议的依据是 world 中半径 75 mm 的圆柱。大多数差异来自把圆周外的四个角也当成材料。相同路径的跨几何回放和重新求解后的成功率必须分列。",
        h=69,
    )
    end()


def fine():
    head(
        "23     /     实测激光地图",
        "细栅格使固定端点成为主要限制",
        "使用波恩大学公开的 fr079、intel、mit 激光占据图。两批端点没有复用起终点格，但地图相同。下图只比较整路实现，表格只比较首窗。",
        "figures/19_indoor    /    tables/bonn_window    /    tables/laserhold_window",
    )
    picture(19, 151, 238)
    h2(422, "首窗 35 ms，各种方法共用原端点和时长")
    table(
        441,
        ["组别", "分母", "Row8", "C6", "普通重构", "细格绕行", "离线有解"],
        [
            ["首批", "415", "24", "18", "135", "147", "156"],
            ["更换端点", "556", "27", "20", "203", "219", "250"],
        ],
        [105, 54, 53, 50, 87, 81, 79],
        (1,),
        rh=24,
    )
    para(
        541,
        "首批有 254 个固定局部端点违反，另有 5 个几何分离。换端点后相应为 298 和 8。细格绕行相对普通重构多通过 12 和 16 个，均时分别下降 39.92% 和 29.98%。仅有三个独立地图簇，不能宣称建筑级显著优势。",
    )
    note(
        669,
        "在分别有 469 与 589 个有效输入的整路问题上，后验构造找到 432、560 条合格运动。静态地图上的离线轨迹不代表机器人在现场完成了导航。",
        h=65,
    )
    end()


def aperture():
    head(
        "24     /     激光地图上的一正一负",
        "同样是搜索失败，证据方向不同",
        "上图是在同一 23.4 s 内穿过狭窄缺口的两条运动。下图以随车体朝向变形的障碍链限制参考点。两个例子都不能改写原时钟内的成绩。",
        "figures/20_aperture    /    figures/21_moving_loop    /    mf11_experiments.md",
    )
    picture(20, 146, 227)
    para(
        393,
        "MIT 首窗 59 必须保留一整圈航向差。在最窄处仅移动 3 mm 就可能违反。一条手工构造把 9 段改为 23 段。后续自动构造也成功。两条轨迹对应同一条输入，只计一次可行。",
        sz=10.1,
        lead=15,
    )
    line(448)
    picture(21, 459, 219)
    para(
        707,
        "fr079 的第 8 条整路用 35 条边连接占据角点。对所有朝向，这条链都被车体禁入集合覆盖。两端绕数不同，任何连续运动都要穿过禁入集合。",
        sz=10.1,
        lead=15,
        limit=750,
    )
    end()


def buildings():
    head(
        "25     /     独立布局",
        "改变室内布局，再测三个轮廓",
        "IPA 数据含绘制的平面图和扫描图。两个图像版本各用相同的端点与车体，完整保留非法端点与简单任务。20 个布局按来源聚为 18 簇。",
        "figures/22_rooms    /    tables/ipa    /    ipa11.json",
    )
    picture(22, 149, 254)
    h2(437, "5,760 个输入的去向")
    y = para(
        463,
        "3,701 个起终点不合法，284 条原始轨迹已安全，1,775 个首窗需修复。35 ms 内 Row8、Long、C6 通过 101、31、63 个，原支撑实体修复通过 636 个，通用重构通过 585 个，细格绕行通过 702 个。",
    )
    para(
        y + 7,
        "比率较低与可解范围有关。1,043 个首窗固定端点已违反，另有 16 个隔断。其余 716 个均有事后构造。保留完整分母，在线通过率 39.55%，可行上界 40.34%。二者相差 14 条。",
    )
    note(
        670,
        "给足释放分段约束的权限后，2,059 个有效整路问题有 1,990 个可行和 69 个几何隔断。500 ms 的方向图方案确认 1,975 个通过，不能把它们算作单窗补救。",
        h=66,
    )
    end()


def rotate_test():
    head(
        "26     /     整路的计算瓶颈",
        "转向时哪些格需要重新检查",
        "固定朝向的平移可用区间已知。剔除两端已经覆盖的格，转向测试只需处理剩余扫掠。剩余格变少仍可能使区间碎片化。",
        "figures/23_rotations    /    tables/shellgraph_ipa_route    /    shell_limits.csv",
    )
    picture(23, 150, 250)
    h2(434, "先求交，再保存转向可用区间")
    y = para(
        461,
        "直接保存余下扫掠掩模，曾经多出三例容量拒绝。先与两个端点的可用区间求交，再存有效部分，可以保留原有连接。交错计时把所有预处理、容量失败、动力学和两条几何检查都算入。",
    )
    para(
        y + 7,
        "IPA 的 16 朝向版本仍通过 1,975 个，均时从 33.52 降至 28.69 ms，P95 从 83.17 降至 69.30 ms。32 朝向均时从 37.11 降至 31.47 ms，超时由 21 降至 9，成功数仍相同。",
    )
    note(
        660,
        "增加朝向分辨率没有自动提高在线通过率。更早发现图搜索失败也会减少超时。需要对照同一任务的轨迹、拒绝原因和计算量。",
        h=66,
    )
    end()


def dual_evidence():
    head(
        "27     /     逐例证据",
        "将局部边界与整路可行性分开",
        "先绑定原始地图和起终状态。正例用实际系数与连续下界，负例用端点、几何分离或时间必要条件。没有把求解器失败标为不可行。",
        "portable/full    /    portable/routes    /    portable/portals    /    proof11.md",
    )
    h2(166, "只看原来的 3,050 个待修任务")
    table(
        187,
        ["局部证据", "整路可行", "整路阻断", "合计"],
        [
            ["存在通过的首窗", "2,628", "17", "2,645"],
            ["首窗已排除", "250", "155", "405"],
            ["总数", "2,878", "172", "3,050"],
        ],
        [192, 105, 108, 94],
        (2,),
        rh=25,
    )
    para(
        315,
        "有 250 个局部负例可以在释放切块限制后完成整路。另有 17 个局部正例仍不能通过后面的障碍。把原本直接安全的 245 条补入整路分母，对 3,295 条任务有 3,123 条构造或原路和 172 个阻隔。",
    )
    h2(396, "四条由时长排除的运动")
    table(
        416,
        ["原图场景", "路长下界 m", "给定时间可走上界 m"],
        [
            ["Random 398", "82.0000", "52.2605"],
            ["Random 1670", "65.8135", "57.0105"],
            ["Sydney 505", "69.8674", "57.0105"],
            ["Sydney 670", "66.7645", "57.0105"],
        ],
        [204, 122, 182],
        rh=23,
    )
    para(
        557,
        "各数按有利于可行的方向取整。第一行在 82 m 截断，没有声称精确最短路。四条都不能在原首窗总时长内完成。通行的必要条件不能反过来给出一条安全运动。",
    )
    note(
        657,
        "去重的 9,585 组首窗及对照曲线包含 116,502 个五次多项式段。3,123 条整路另有 556,467 段。可用独立的标准库检查程序核对，不需要重新训练模型。",
        h=67,
    )
    end()


def milan():
    head(
        "28     /     初始轨迹复查",
        "一次不到 19 ms 的净空违反",
        "Milan 636 的首窗长 45.6 s。对 108 个障碍点做连续时间检查能通过，对完整占据区域逐段均分 128 次检查也能通过。",
        "figures/24_milan    /    tables/before/sampling.csv    /    alias11.py",
    )
    picture(24, 148, 256)
    h2(436, "两种看似仔细的检查都漏掉同一个时刻")
    y = para(
        462,
        "完整实体的采样净空至少为 90.069 mm。第 11 段的 223/256 处，即约 41.31015625 s，车体顶点到格角 (167, 49) 的距离严格低于 89.858 mm。以分段的刚体材料点保守界夹住整个违反时域。",
    )
    para(
        y + 7,
        "违反时长落在 18.695682 到 18.695796 ms。57 个时间叶即可给出这个区间。全部 3,044 条确有违反的输入里，只用连续点检查漏掉 214 条。整格每段八等分漏掉 55 条，两种检查同时漏掉 46 条。",
    )
    note(
        669,
        "另有 6 个原首窗本身已经安全。2,634 个通过中有 2,628 个真实修复，占冻结分母 86.16%。对同轮 Row8 多修好 1,772 条，增加 58.10 个百分点，地图簇区间 [50.95, 64.61]。",
        h=66,
    )
    end()


def foreground():
    head(
        "29     /     MF10 的历史失败",
        "点验通过后，哪些轨迹会被拒绝",
        "按原 C6 记录重建候选并核对 18 个字段。旧表没有留下原始系数摘要，以下几何结论针对可核对的回放。独立生成的新轨迹单列。",
        "figures/25_foreground    /    tables/after    /    portable/transition",
    )
    picture(25, 149, 257)
    h2(439, "多数违反出现在相邻两个支撑时刻之间")
    y = para(
        466,
        "点验通过的 2,502 条中，1,659 条有区域违反，1,364 条只在段内发现。其中 1,647 条仅占据区间距不足，6 条只违反地图边界，6 条同时违反两者。没有发现与占据实体重叠，不能将整组写成实体碰撞。",
    )
    para(
        y + 8,
        "从原始输入重新运行，固定支撑点能处理其中 1,548 条，允许重构后为 1,637 条，即 98.67%，地图簇区间 [97.82%, 99.35%]。其余 21 条边界已违反，1 条几何阻隔。",
    )
    note(
        664,
        "这是按历史失败机制分层检查。它没有让一个算法先运行旧方法再获得新的 35 ms。接续优化的真实收益由下一页的共享时钟实验给出。",
        h=67,
    )
    end()


def handoff():
    head(
        "30     /     验证反馈",
        "拒绝后，沿失败轨迹继续有没有用",
        "使用同一份 C6 点验候选和同一时钟。只有区域拒绝后还剩足够预算，才执行一次实体补救。失败和未触发都计入。末态仅作新的起点。",
        "referral11.py    /    tables/referral_original    /    mf11_experiments.md",
    )
    h2(161, "同一 35 ms 内决定是否接续")
    table(
        183,
        ["处理方法", "通过 / 3,050", "均时 / P95 ms", "通过 / 1,496", "均时 / P95 ms"],
        [
            ["原 C6", "803", "23.50 / 54.61", "482", "21.19 / 55.05"],
            ["回退原始轨迹", "2,063", "25.45 / 54.58", "1,070", "23.17 / 55.07"],
            ["沿候选继续", "2,087", "25.45 / 55.06", "1,090", "23.17 / 55.10"],
            ["直接实体修复", "2,392", "4.06 / 7.93", "1,115", "3.77 / 6.22"],
            ["直接实体并重构", "2,633", "5.21 / 12.93", "1,328", "5.37 / 13.09"],
        ],
        [121, 87, 104, 87, 104],
        (2, 4),
        rh=25,
        fs=10.1,
    )
    y = para(
        363,
        "原组沿候选继续比回退多救 31 条，丢失 7 条，净增 0.79 个百分点，地图聚类区间 [0.30, 1.33]。同图新查询多救 22 条，丢失 2 条，净增 1.34 [0.57, 2.28]。各自校正 p 值为 0.0049 和 0.0039。",
    )
    h2(464, "更早使用正确的约束，能省去哪部分开销")
    y = para(
        491,
        "沿候选继续的方案中，平均每个原任务先用 13.21 ms 做点验内部复核。真正交接后的附加工作折合每个任务只用 0.88 ms。无论回退还是继续，等到最后才使用实体，都会损失原预算的大部分。",
    )
    para(
        y + 7,
        "在同轮固定支撑点的对照中，由第一步就使用完整实体多修好 305 条，平均时长下降 84.03%。新查询多过 25 条，成功差的簇区间含零，不能直接外推为其他地图上相同的收益。",
    )
    note(
        682,
        "已有点法系统可保留一次接续作为兼容选项。能够改造约束时，直接以真实实体生成提议并复核，可以显著降低失败路径的代价。",
        h=62,
    )
    end()


def reserve_check():
    head(
        "31     /     额外裕量",
        "达到 90 mm 还剩多少净空",
        "保持正式通过条件不变。将已经生成的每条轨迹按多个更高阈值重新检查，未决不算通过。这里额外改变的是优化器内部提议目标。",
        "figures/26_reserve    /    reserve11.py    /    reserve_qp11.py",
    )
    picture(26, 149, 255)
    h2(434, "为运动误差留余地，也会付出平顺性成本")
    y = para(
        461,
        "138 mm 固定提议相对常规提议，原组名义成功率差 −0.10 个百分点，同图新组差 −0.25 个百分点。地图簇区间下界分别为 −0.22 和 −0.81。另要求整段达到 110 mm 时，原组由 11 增至 2,005，新组从 18 增至 741。",
    )
    para(
        y + 7,
        "原组共同成功轨迹的 jerk 平方积分均值从 2.775 增至 3.626，新组从 2.015 增至 2.880。各轮接触共享可退让目标能减小平滑性损失。将复查标准提高到 140 mm 时，L-BFGS 的通过数更高。",
    )
    note(
        673,
        "仅由固定端点，已有 548 个原窗口和 706 个新窗口无法留下 20 mm 额外净空。提高内部优化目标并不承诺输出轨迹达到新目标，更不能代替执行误差和传感器模型。",
        True,
        h=66,
    )
    end()


def order_check():
    head(
        "32     /     细格检查次序",
        "先查端点可以省去全图搜索",
        "端点违反即可拒绝。局部图可以帮助推迟昂贵的检查。局部图内找不到路时必须回到全图。任何提议最后仍需完整的独立连续检查。",
        "figures/27_order    /    ordering11.py    /    subset_screen11.py",
    )
    picture(27, 152, 240)
    h2(427, "少搜索与少查询的区别")
    y = para(
        453,
        "原顺序改为先查端点和局部连接，ROS 2 来源、激光图首批、同图新端点与 IPA 的平均时长分别下降 15.05%、26.06%、17.67% 和 16.67%。所有共同通过的轨迹摘要相同，成败差异只涉及超时。",
    )
    para(
        y + 7,
        "四组的平均实体对次数反而分别多了 79、28、28、21 次。节省主要来自少建全图、少走搜索图。立即拒绝的端点贡献总节时的 60% 到 82%。其余窗口平均节时约 4% 到 8%。",
    )
    note(
        667,
        "360 个局部裁剪测试中，有 120 个输入必须绕到框外。仅依据裁剪图不通就返回不可能会错误排除解。保留全图回退，也保留独立的安全否决。",
        h=68,
    )
    end()


def newlayer():
    head(
        "33     /     新图层确认",
        "有多少加速来自不必求解的输入",
        "IPA 原布局加一层与原任务不同的障碍图，端点和一类凹轮廓也独立更换。每层的 35 ms 后端保持配置，只改变检查顺序。",
        "figures/28_endpoints    /    bins_window.csv    /    tables/bins_window",
    )
    picture(28, 147, 255)
    h2(435, "两种顺序都成功 165 / 506，耗时变化并不均匀")
    y = para(
        461,
        "局部优先使均时由 4.59 降到 3.77 ms，减少 17.80%，地图簇区间 [13.62%, 22.73%]。P95 从 13.96 升到 14.17 ms。所有共同通过轨迹相同。该层的 Row8、Long、C6 分别成功 32、10、20 个。",
    )
    para(
        y + 7,
        "335 个端点已受阻的窗口贡献 88.64% 的节时。余下 171 个只快 2.62%，区间 [1.55%, 3.68%]。两层分别记账的 1,740 条放行引用均通过复核。基础层也有 165 个通过，具体编号却有差异。",
    )
    note(
        671,
        "按冻结分母给出总体代价，再把固定边界可行与受阻的任务分开。总体下降不能等同于实际求解过程快了约 18%，更没有给神经网络贡献这一节时。",
        h=65,
    )
    end()


def final_table():
    head(
        "34     /     目标核对",
        "哪一项目标受到了几何限制",
        "本页回到第 19 页的合并验证。所有单窗方法在同一轮、相同输入和相同时限下比较。地图族成功率按各自窗口数计算。",
        "tables/jointcover_original    /    tables/before    /    mf11_goal.md",
    )
    h2(165, "六类原始地图与完整分母")
    fields = ["barn", "room", "maze", "random", "street", "nav", "all"]
    records = []
    for f in fields:
        t = summary("jointcover_original", f)
        r = t["gate_joint"]
        records.append(
            [
                "全部" if f == "all" else FAMILY[f],
                r["n"],
                t["B2_joint"]["ok"],
                t["B5_joint"]["ok"],
                t["C6_joint"]["ok"],
                r["ok"],
                pct(r["rate"]),
                fmt(r, "ms"),
            ]
        )
    table(
        186,
        ["地图", "分母", "Row8", "Long", "C6", "MF11", "成功率", "均时 ms"],
        records,
        [84, 53, 54, 54, 47, 56, 74, 69],
        (6,),
        rh=24,
    )
    para(
        411,
        "五类原始地图达到设定的基础目标。Nav2 的 50 个输入都有几何隔断。新图、同图新查询与同图换障碍图层的结果分别留存，不加入原来的分母。",
        col=MUTED,
        sz=10.2,
    )
    h2(486, "研究结论的四个适用条件")
    para(
        514,
        "第一，只有给定的地图与轮廓。第二，车体允许横移。第三，窗口内重构可以改变内部分段和段时长，但保留总时长和两端的位置、速度与加速度。第四，单窗成功不能替代完整任务成功。",
    )
    para(
        584,
        "更重视运动平顺性时保留常规约束交换。若需要可审核的额外净空，应先规定定位与跟踪误差模型，再比较提议目标。端点密集受阻的细图优先做低成本否决。",
    )
    note(
        674,
        "神经引导的独立优势在公开地图上仍未成立。将这项未达标目标与几何成功率、单窗时延、整路结果分别报告。",
        True,
        h=62,
    )
    end()


def boundary():
    head(
        "35     /     结果边界",
        "固定条件下还有多少改进空间",
        "区分能否找到可行解、能否按时找到以及它在真实机器人上是否可执行。下表中的可行性仅讨论静态几何与本研究的速度和加速度约束。",
        "closure.csv    /    bracket_audit.csv    /    isometry*.csv    /    barn*.csv",
    )
    a = summary("jointcover_original")["gate_joint"]
    m = summary("wave_original")["bucket"]
    h2(161, "给定问题的经验边界与否定证据")
    table(
        182,
        ["条件", "在线通过", "离线有解", "余量", "最大净增百分点"],
        [
            [
                "原窗口，固定总时长",
                a["ok"],
                "2,645",
                2645 - int(a["ok"]),
                f"{100*(2645-int(a['ok']))/3050:.2f}",
            ],
            [
                "全路线，允许换前端",
                m["ok"],
                "3,123",
                3123 - int(m["ok"]),
                f"{100*(3123-int(m['ok']))/3295:.2f}",
            ],
        ],
        [173, 73, 72, 63, 112],
        rh=26,
    )
    para(
        293,
        "余量把所有尚未在线通过的可解任务都假设为成功。它限制了同样几何和时长下可再提升的成功率，不能说明计算时间已经最优。精简验收或更换物理模型都需要单列协议。",
    )
    h2(374, "三个混杂因素")
    para(
        401,
        "BARN 中 236 幅地图的 grid 与 world 柱体列表有差异。相差的 3,193 个内部格都处于全占据的 3×3 邻域。主协议使用 world 实际列出的半径 75 mm 圆柱，保留全部 300 幅地图。",
    )
    para(
        470,
        "Moving AI 的 1 m/格是预先设定的换算。改变尺度会同时影响起终点合法性、时间分配和通道宽度。同一原始数据集上的地图类型与机器人轮廓还存在关联，不能把差异全部归给轮廓。",
    )
    para(
        539,
        "在 280 个开发窗口中换坐标和重排轮廓，重新求解的成败一致，但旋转后的路径最大差达 0.813 m。在地图坐标中规范化提议并恢复原输入逐项验证后，129 个采样位置的最大偏差低于 1.5×10⁻¹⁴ m。该补充接口未用于主时钟。",
    )
    note(
        658,
        "当前运动模型允许横移，且不考虑地图噪声、轮地约束和跟踪漂移。研究结论不等于真实底盘具备相同的可通行性。",
        True,
        h=65,
    )
    end()


def conclusion():
    head(
        "36     /     科研判断",
        "可以开始写哪些结论",
        "最有依据的主线是闭实体接触、违反见证反馈与可审查的可行性边界。在这个主线上，学习实验提供了有价值的限制条件。",
        "docs/mf11_paper_contributions.md    /    docs/mf11_reproduction.md",
    )
    h2(164, "保留的实现与证据")
    para(
        191,
        "需要保持原始支撑点时优先用实体约束和有限次校正。固定首尾状态及总时长但允许换内部结点时，可增加窗内几何重构。遇到切块端点阻塞时，把支撑域移到可行位置或单列整路重搜。对每个输出保留系数、时长、验证和复核记录。",
    )
    h2(279, "不再扩大什么")
    para(
        305,
        "不继续堆叠对偶或逐接触预测器，不以单一学习停止模型替换几何判断。给足简单几何搜索后，网络的跨图独立优势尚不成立。不能将已有的分离轴、约束交换、图搜索、Bernstein 包围或神经分类器本身宣称为首创。",
    )
    h2(397, "下一项值得投入的比较")
    para(
        424,
        "现有外部优化器对照可用于方法与消融章节。投稿前在新的建筑上做独立人员的盲测，统一几何与验收。面向部署应单设非完整动力学和误差余量，优先验证定位、地图和跟踪误差怎样影响净空与可行率。",
    )
    line(505)
    h2(538, "如何核查")
    para(
        563,
        "仓库基准提交 63ebcda36228725306bb231262240eb5c8279f5e。运行说明、完整统计表、失败分析、数学证明与研究日志分别在 docs/mf11_*.md。原始数据的索引、表格和证书位于 results/mf11。结果页可按方法、地图、轮廓和任务编号复查。",
        sz=10.2,
        limit=623,
    )
    text(M, 648, "数据来源与说明", 10.5, INK)
    refs = [
        ("BARN 官方资料", "https://www.cs.utexas.edu/~xiao/BARN/BARN.html"),
        (
            "Moving AI 静态地图与原始场景",
            "https://movingai.com/benchmarks/mapf/index.html",
        ),
        ("Stern 等，SoCS 2019", "https://movingai.com/benchmarks/mapf.html"),
        (
            "Glass-aware SLAM",
            "https://github.com/VincentasR/Glass-aware-SLAM-project/tree/c15f2b942e9d36da29a4284679831164175c0c56",
        ),
        (
            "warehouse_project",
            "https://github.com/AlexanderRex/warehouse_project/tree/4566daf8e20437a70a3e00e7910aae939883a47d",
        ),
        ("研究仓库", "https://github.com/aaz-cell/Neural-Swept-Volume-Planner"),
        (
            "激光图与数据准备",
            "https://github.com/PRBonn/ir-mcl/blob/main/PREPARE_DATA.md",
        ),
        (
            "IPA 房间与布局数据",
            "https://github.com/ipa320/ipa_coverage_planning/blob/986c18384ed884dadd3bc857cd0c47c13b7d4716/ipa_room_segmentation/readme.md",
        ),
        (
            "STOMP 代码",
            "https://github.com/ros-industrial/stomp/tree/b1a87c80f7338caae25a5c689b876da15492aa75",
        ),
        ("STOMP 原论文", "https://doi.org/10.1109/ICRA.2011.5980280"),
    ]
    for i, (v, url) in enumerate(refs):
        x = M + (i % 2) * D / 2
        y = 670 + 17 * (i // 2)
        text(x, y, v, 10.2, BLUE)
        line(y + 3, x, width(v, 10.2), BLUE, 0.5)
        c.linkURL(
            url, (x, H - y - 5, x + width(v, 10.2), H - y + 12), relative=0, thickness=0
        )
    text(
        M,
        761,
        "本报告为实验研究记录。公开任务用于静态离线比较，不构成官方导航竞赛成绩。",
        9.8,
        MUTED,
    )
    end()


def build(root, output):
    global c, BASE, PAGE, layers, toc
    BASE = root
    PAGE = 0
    layers = {}
    toc = []
    fonts()
    primary = summary("oneclock_original")
    if [int(primary[k]["ok"]) for k in ("B2", "C6", "gate")] != [840, 784, 2578]:
        raise ValueError(
            "This text refers to the original run. Use your own tables in a replica."
        )
    data = io.BytesIO()
    c = canvas.Canvas(data, pagesize=A4, pageCompression=1, invariant=1)
    for render in (
        overview,
        method,
        certificate,
        timed,
        scoped,
        reach,
        entire,
        independent,
        recorded,
        synthesis,
        learned,
        safety,
        resource,
        turns,
        recovery,
        extra,
        boxes,
        outside,
        joint,
        outline,
        nav,
        barncase,
        fine,
        aperture,
        buildings,
        rotate_test,
        dual_evidence,
        milan,
        foreground,
        handoff,
        reserve_check,
        order_check,
        newlayer,
        final_table,
        boundary,
        conclusion,
    ):
        render()
    c.save()
    writer = PdfWriter()
    pdf = PdfReader(io.BytesIO(data.getvalue()))
    if not len(pdf.pages) == PAGE == PAGES:
        raise RuntimeError(PAGE)
    for i, p in enumerate(pdf.pages):
        item = writer.add_page(p)
        for fig, transform in layers.get(i, []):
            item.merge_transformed_page(fig, transform)
        writer.add_outline_item(toc[i], i)
    writer.add_metadata(
        {
            "/Title": "MF11 | 连续时间实体轨迹修复与独立复核",
            "/Subject": "公开地图与合成实验报告",
            "/Author": "Neural-Swept-Volume-Planner",
        }
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    staging = output.with_suffix(".tmp")
    with staging.open("wb") as f:
        writer.write(f)
    check = PdfReader(staging)
    if any(
        title not in p.extract_text().replace("\n", "")
        for title, p in zip(toc, check.pages)
    ):
        raise ValueError("missing title")
    staging.replace(output)
    print(len(pdf.pages), "pages", output)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--source", type=Path, default=Path("results/mf11"))
    a.add_argument("--output", type=Path, default=Path("output/pdf/mf11-report.pdf"))
    args = a.parse_args()
    build(args.source, args.output)
