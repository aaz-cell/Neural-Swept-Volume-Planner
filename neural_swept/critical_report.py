"""核对 MINCO 实际窗口第一轮内循环预测与同轮几何精查。"""

import json
import sys
from pathlib import Path
from collections import Counter
import numpy as np


def read(trace):
    for line in trace.read_text().splitlines():
        s = line.split()
        if not s:
            continue
        if s[0] == "candidate":
            hits, windows, pieces = {}, {}, {}
        elif s[0] == "piece":
            pieces[s[1], s[2]] = float(s[4])
        elif s[0] == "window":
            windows[s[1], s[2]] = tuple(map(float, s[4:6]))
        elif s[0] == "hit":
            hits[s[1], s[2], s[5]] = float(s[13])
        elif s[0] == "critical":
            _, iteration, window, cell, region, piece, seconds = s
            t = hits.get((iteration, window, cell))
            if t is None:
                continue
            lo, hi = windows[iteration, window]
            dur = pieces[iteration, piece]
            pred = float(seconds) / dur
            assert lo - 1e-7 <= pred <= hi + 1e-7
            yield int(region), abs(pred - t) * dur, abs(pred - t) / (hi - lo), abs(
                (lo + hi) * 0.5 - t
            ) / (hi - lo)


def main(d):
    data = []
    for f in d.glob("batch/*/runs/*/swept.trace"):
        data.extend(read(f))
    if not data:
        raise ValueError("No matched critical times")
    _, err, relative, mid = np.asarray(data).T
    report = dict(
        n=len(data),
        mean_ms=1000 * err.mean(),
        p90_ms=1000 * np.quantile(err, 0.9),
        relative_mae=relative.mean(),
        midpoint_mae=mid.mean(),
        regions=dict(Counter(x[0] for x in data)),
    )
    (d / "critical.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
