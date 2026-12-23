"""从 smoke 对照实测记录生成 T 形车离线回放，独立播放无需 ROS。"""

import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from report import read, gaps, poses
import json

d = Path(sys.argv[1])
batch = "batch" if (d / "batch").exists() else "compare"
rows = map(json.loads, next((d / batch).glob("*/runs.jsonl")).read_text().splitlines())
r = next(
    row
    for row in rows
    if row["method_name"] == "neural_hybrid"
    and row["executable"]
    and row["map_name"] == "test"
    and row["random_seed"] == 1
)
folder = next((d / batch).glob("*/runs/" + r["run_id"]))
tr = np.loadtxt(folder / "trajectory.csv", delimiter=",", skiprows=1)
c = next(
    i
    for i in read(folder / "swept.trace")[1]
    if i["idx"] == r["selected_candidate_index"]
)
poly = np.array(c["vertex"])
pieces = [v for v in c["piece"] if v[0] == 0]
res = 0.05
cells = np.ascontiguousarray(
    (
        np.argwhere(np.array(Image.open(d / "maps/test/map.pgm"))[::-1] < 100)[:, ::-1]
        + 0.5
    )
    * res
)
obs = cells[
    (cells[:, 1] > 2) & (cells[:, 1] < 4) & (cells[:, 0] > 0.5) & (cells[:, 0] < 7.5)
]
# 两条曲线按各自总时长同步进度，优化前按原五次多项式重建。
coeff = {int(v[1]): np.array(v[2:]).reshape(6, 3) for v in c["coeff"] if v[0] == 0}


def sample(v, u):
    if coeff:
        return np.polynomial.polynomial.polyval(
            np.asarray(u) * v[3], coeff[int(v[1])]
        ).T
    return poses(np.array([[*v[4:], 0, 1, 0, 0]]), u)[0]


before = np.concatenate([sample(v, np.linspace(0, 1, 101)) for v in pieces])
after = np.ascontiguousarray(tr[:, 1:4])
gap = [gaps(q, cells, res) for q in (before, after)]
print("min gap (cm)", [100 * g.min() for g in gap])
fonts = {
    s: ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", s, index=2
    )
    for s in (20, 24, 30)
}
bg = Image.new("RGB", (1280, 720), "#f1f5fa")
draw = ImageDraw.Draw(bg)
draw.text(
    (44, 19), "T 形机器人   /   神经距离引导的局部避障", font=fonts[30], fill="#152941"
)
draw.text(
    (922, 27), "Neural Hybrid    ·    2× 轨迹回放", font=fonts[20], fill="#415775"
)
colors = [(210, 121, 17), (1, 132, 126)]
for j, label in enumerate(["初始轨迹", "优化后轨迹"]):
    y = 92 + j * 236
    draw.rounded_rectangle((32, y, 1248, y + 218), 16, fill="white")
    draw.text((52, y + 9), label, font=fonts[24], fill=colors[j])
    draw.text(
        (918, y + 10),
        f"最小采样净空   {100*gap[j].min():.2f} cm",
        font=fonts[24],
        fill=colors[j],
    )
draw.text(
    (46, 584),
    "紫色区域为障碍物     ·     灰线为初始路径     ·     右侧为横向位移曲线",
    font=fonts[20],
    fill="#344762",
)
draw.text(
    (46, 634), "先向下避让上方障碍，再向上避让下方障碍", font=fonts[24], fill="#152941"
)
base = np.array(bg)


def pix(q, j):
    return np.rint((q[..., :2] - [4, 3]) * [175, -175] + [640, 221 + 236 * j]).astype(
        "int32"
    )


for j in range(2):
    for p in pix(obs, j):
        cv2.rectangle(base, p - 4, p + 4, (95, 66, 145), -1)
    cv2.line(base, (115, 221 + j * 236), (1165, 221 + j * 236), (172, 182, 199), 2)
cv2.polylines(base, [pix(after, 1)], False, colors[1], 2, cv2.LINE_AA)


def graph(t, y):
    return np.rint(np.stack([632 + 560 * t, 635 - 1130 * y], -1)).astype("int32")


cv2.line(base, (632, 635), (1192, 635), (171, 182, 200), 1)
cv2.polylines(
    base,
    [graph(tr[:, 0] / tr[-1, 0], after[:, 1] - 3)],
    False,
    colors[1],
    3,
    cv2.LINE_AA,
)
(d / "report").mkdir(exist_ok=True)
out = d / "report" / "playback.mp4"
proc = subprocess.Popen(
    [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
        "-r",
        "30",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out),
    ],
    stdin=subprocess.PIPE,
)
n = round(15 * tr[-1, 0])
for i in range(n + 31):
    f = min(1, max(0, (i - 15) / n))
    t = f * (pieces[-1][2] + pieces[-1][3])
    v = next((v for v in pieces if t <= v[2] + v[3]), pieces[-1])
    a = sample(v, [(t - v[2]) / v[3]])[0]
    b = np.array([np.interp(f * tr[-1, 0], tr[:, 0], col) for col in after.T])
    frame = base.copy()
    for j, q in enumerate([a, b]):
        co, si = np.cos(q[2]), np.sin(q[2])
        points = pix(poly @ np.array([[co, si], [-si, co]]) + q[:2], j)
        cv2.fillPoly(frame, [points], colors[j], cv2.LINE_AA)
        cv2.polylines(frame, [points], True, (23, 47, 64), 2, cv2.LINE_AA)
        cv2.circle(frame, pix(q, j), 4, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, graph(f, b[1] - 3), 7, (25, 48, 70), -1, cv2.LINE_AA)
    proc.stdin.write(frame.tobytes())
proc.stdin.close()
assert proc.wait() == 0
print(out)
