"""Find occupied-corner cycles, not shortest paths for the robot.

The cycle-space search uses only integers and standard-library collections.
The supplementary binding check compares the archived MF10 input scenes.
"""

from __future__ import annotations
from collections import deque
from pathlib import Path
import argparse
import json
from barrier11 import E, W, SPEC, PITCH, F, require, tasks, verify


def search(filled, pairs):
    # Retain mixed corners only. This restriction can miss a certificate
    # but cannot make an invalid certificate pass barrier11.py.
    sites = set()
    for u in range(1, W):
        for v in range(1, W):
            n = sum((u + x, v + y) in filled for x in [-1, 0] for y in [-1, 0])
            if 0 < n < 4:
                sites.add((u, v))
    sites = sorted(sites)
    bits = {}
    for j, p, q in pairs:
        bits[p] = bits.get(p, 0) ^ (1 << j)
        bits[q] = bits.get(q, 0) ^ (1 << j)
    edges = []
    access = [[] for _ in sites]
    # Parity crossed by an x-positive horizontal ray from either endpoint.
    for v, (x, y) in enumerate(sites):
        for u in range(v + 1, len(sites)):
            a, b = sites[u]
            if a - x > E:
                break
            k = (a - x) ** 2 + (b - y) ** 2
            if k > E**2:
                continue
            flips = 0
            for (i, j), value in bits.items():
                if min(y, b) <= j < max(y, b):
                    cross = (2 * x - 2 * i - 1) * (b - y) + (a - x) * (
                        2 * j + 1 - 2 * y
                    )
                    if cross == 0:
                        break
                    if (cross > 0) == (b > y):
                        flips ^= value
            else:
                edges.append((v, u, flips))
                access[v].append((u, flips))
                access[u].append((v, flips))
    # One cycle basis per shortest-hop spanning forest. Choosing several
    # deterministic roots only reduces the size of the output certificates.
    shortest = {}
    for start in range(0, len(sites), max(1, len(sites) // 32)):
        seen = {}
        for root in [start] + list(range(len(sites))):
            if root in seen:
                continue
            seen[root] = ([root], 0)
            queue = deque([root])
            while queue:
                cur = queue.popleft()
                chain, parity = seen[cur]
                for other, label in access[cur]:
                    if other in seen:
                        continue
                    seen[other] = (chain + [other], parity ^ label)
                    queue.append(other)
        for i, j, label in edges:
            left, a = seen[i]
            right, b = seen[j]
            sep = a ^ b ^ label
            if not sep:
                continue
            p = 1
            while p < min(len(left), len(right)) and left[p] == right[p]:
                p += 1
            ring = left[p - 1 :] + right[p:][::-1]
            if sep not in shortest or len(ring) < len(shortest[sep]):
                shortest[sep] = ring
    need = sum(1 << k for k, _, _ in pairs)
    out = []
    while need:
        options = [k for k in shortest if k & need]
        if not options:
            raise ValueError(("no barrier for", hex(need)))
        k = min(
            options,
            key=lambda m: (
                F(len(shortest[m]), (need & m).bit_count()),
                len(shortest[m]),
                m,
            ),
        )
        need &= ~k
        out.append([list(sites[v]) for v in shortest[k]])
    print(
        "vertices",
        len(sites),
        "candidate edges",
        len(edges),
        "distinct masks",
        len(shortest),
    )
    return out


def associate(filled, pairs):
    import numpy as np
    from protocol import load, partition, key, OUT, read, write

    g, items = load(("nav", 0, "circle"))
    require(set((int(x), int(y)) for y, x in np.argwhere(g.a)) == filled, "raster")
    require(
        F(g.r) == PITCH and list(g.origin) == [-10.0, -10.0, 0.0] and not g.discs,
        "grid",
    )
    require(np.array_equal(partition("circle")[0], SPEC["footprint"]), "outline")
    manifest = {d["uid"]: d for d in read(OUT / "frozen.csv") if d["dataset"] == "nav"}
    evidence = []
    require(len(manifest) == len(items) == len(pairs), "wrong number of Nav2 tasks")
    for (j, p, q), (m, sc) in zip(pairs, items):
        uid = key(m)
        require(uid == "nav.0." + str(j) and sc[0] == "circle", "association")
        raw = manifest[uid]
        XY = np.array([p, q])
        require(
            np.array_equal(
                XY[:, ::-1], np.array([json.loads(raw[k]) for k in ("src", "dst")])
            ),
            "endpoints",
        )
        leaf = g.world(XY[:, ::-1])
        from hashlib import sha256

        require(
            raw["init_sha"]
            == sha256(
                sc[0].encode() + b"".join(x.tobytes() for x in sc[1:])
            ).hexdigest(),
            "input hash",
        )
        ends = sc[1][[0, -1], :2]
        err = max(
            abs((F(int(i)) + F(1, 2)) * PITCH - 10 - F(x))
            for point, window, route in zip(XY, ends, leaf)
            for coords in (window, route)
            for i, x in zip(point, coords)
        )
        require(err < F(1, 10**7), "unbound end")
        evidence.append(dict(uid=uid, initial=raw["init_sha"], max_error=float(err)))
    write(OUT / "tables" / "barrier_inputs.csv", evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("results/mf10/raw"))
    parser.add_argument("--table", type=Path, default=Path("results/mf10/points.csv"))
    parser.add_argument(
        "--proof", type=Path, default=Path(__file__).with_name("rings11.json")
    )
    parser.add_argument("--bind", action="store_true")
    args = parser.parse_args()
    f, p = tasks(args.raw, args.table)
    rings = search(f, p)
    covered = verify(f, p, rings)
    if args.proof.exists():
        require(json.loads(args.proof.read_text()) == rings, "the saved rings differ")
    else:
        with args.proof.open("x") as target:
            json.dump(rings, target, separators=(",", ":"))
            target.write("\n")
    # Destructive mutations in memory only must fail validation.
    for invalid in (
        [],
        [[[0, 0], [1, 0], [0, 1]]],
        [[[0, 0], [1, 0], [W, W]]],
        [[[0, 0], [0, 0], [1, 0]]],
        [[[1.3, 1], [2, 2], [2, 1]]],
    ):
        try:
            verify(f, p, invalid, emit=False)
        except ValueError:
            continue
        else:
            raise AssertionError("vacuous proof accepted")
    for i in range(len(rings)):
        require(
            any(len(labels) == 1 and labels[0][0] == i for labels in covered.values()),
            "redundant ring",
        )
    if args.bind:
        associate(f, p)
        from protocol import OUT, write

        write(
            OUT / "tables" / "barrier_winding.csv",
            [
                dict(uid="nav.0." + str(j), chain=k, start=a, end=b)
                for j, values in sorted(covered.items())
                for k, a, b in values
            ],
        )
