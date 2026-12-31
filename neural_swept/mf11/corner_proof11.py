"""Pure-Python audit of one *negative* claim in figure 17.

No NumPy, geometry library, compiled code, cached robot object or solver imports.
Run with an optional path to the upstream zip to check the map assertion too.
"""

import argparse
import hashlib
import json
import math
from fractions import Fraction as Q
from pathlib import Path
import struct
import zipfile

MAP_DIGEST = "9da2e4c5ce03aa4e063b3a283ce874590b36cc4f31a297fe7ecb00d105abf288"
MAP_ID = "room-32-32-4.map"
TRAJECTORY_DIGEST = "b12c466d30232a8ac2fc81d3ca7383afcfdf9b0e28cafe0b92a984ef04bf4621"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def map_check(filename):
    require(
        hashlib.sha256(filename.read_bytes()).hexdigest() == MAP_DIGEST,
        "wrong map archive",
    )
    with zipfile.ZipFile(filename) as z:
        lines = z.read(MAP_ID).decode("ascii").splitlines()
    require(lines[:4] == ["type octile", "height 32", "width 32", "map"], "format")
    # 0-based row from bottom: 23. The row in the file increases downwards.
    char = lines[4 + 31 - 23][7]
    require(char not in ".GS", "corner is not occupied under this protocol")
    return char


def de_casteljau(coeff, t, fraction):
    """Convert power coefficients to Bernstein controls, with exact arithmetic."""
    n = len(coeff) - 1
    a = [Q(c) * t**i for i, c in enumerate(coeff)]
    level = [
        sum(Q(math.comb(j, i), math.comb(n, i)) * a[i] for i in range(j + 1))
        for j in range(n + 1)
    ]
    while len(level) > 1:
        level = [(1 - fraction) * x + fraction * y for x, y in zip(level, level[1:])]
    return level[0]


def orient(theta):
    """Enclose the complex unit vector by a rational disk.

    Taylor at one sixteenth angle has a remainder bounded in Euclidean
    norm by |a|**21/21! since every derivative of exp(i*a) has norm one.
    Four squarings propagate the radius with outward rounding.
    """
    a = theta / 16
    require(abs(a) < 1, "unexpected angle")
    p, q = Q(1), Q(0)
    real, imag = p, q
    for j in range(1, 21):
        p, q = -q * a / j, p * a / j
        real += p
        imag += q
    eps = abs(a) ** 21 / math.factorial(21)
    base = 10**32
    for j in range(4):
        real, imag = real * real - imag * imag, 2 * real * imag
        real = Q(math.floor(real * base), base)
        imag = Q(math.floor(imag * base), base)
        eps = Q(math.ceil((2 * eps + eps * eps) * base) + 2, base)
    return real, imag, eps


def check(item):
    require(item["corner"] == [7, 24] and item["cell_rc"] == [23, 7], "wrong location")
    require(
        item["segment"] == 12 and item["numerator"] == 55 and item["denominator"] == 64,
        "wrong time",
    )
    require(
        item["contour"] == "rect" and item["uid"] == "e4.room-32-32-4.map.0.bay11.100",
        "wrong case",
    )
    c = bytes.fromhex(item["source_le_hex"])
    require(
        hashlib.sha256(c).hexdigest() == TRAJECTORY_DIGEST == item["source_sha"],
        "source coefficients",
    )
    require(len(c) == 15 * 19 * 8, "payload shape")
    count = 15
    nums = struct.unpack("<" + "d" * (len(c) // 8), c)
    j = 12
    u = Q(55, 64)
    dt = Q(nums[-count + j])
    row = nums[18 * j : 18 * (j + 1)]
    x, y, theta = [de_casteljau(row[k::3], dt, u) for k in range(3)]
    cs, sn, err = orient(theta)
    left = 7 - x
    top = 24 - y
    gap = left * cs + top * sn - Q(0.40)
    offset = top * cs - left * sn
    error = (abs(left) + abs(top)) * err
    require(abs(offset) + error < Q(0.30), "corner not opposite front edge")
    require(0 < gap - error and gap + error < Q(9, 100), "insufficient evidence")
    for key, d in (("witness_dist_pm", gap), ("lateral_pm", offset)):
        lo, hi = item[key]
        require(
            hi - lo == 1 and Q(lo, 10**12) <= d - error and d + error <= Q(hi, 10**12),
            "inconsistent bound",
        )
    return float(gap * 1000), float(error * 1000)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "case", type=Path, nargs="?", default=Path(__file__).with_suffix(".json")
    )
    cli.add_argument("--map", type=Path)
    args = cli.parse_args()
    if args.map:
        print("Verified", MAP_ID, "occupied cell", repr(map_check(args.map)))
    else:
        print("Assuming an occupied corner at (7,24). Pass --map to check its source.")
    mm, err = check(json.loads(args.case.read_text()))
    print(
        "A point of the rectangular footprint is %.12f mm from the corner (enclosure radius < %.3g mm)."
        % (mm, 2 * err)
    )
    print(
        "This trajectory violates 90 mm for the rectangle. No global infeasibility follows."
    )
