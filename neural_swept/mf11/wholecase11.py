"""Make and verify an independent whole-route evidence bundle using python3 -I.

The packer reads only arrays and CSV files. The checker needs neither a planner
nor any Python packages outside the standard library. Maps remain upstream.
"""

from __future__ import annotations
import argparse, ast, base64, gzip, hashlib, json, math, multiprocessing, runpy, struct, time, zipfile, zlib
from collections import Counter, defaultdict
from fractions import Fraction as Q
from pathlib import Path
from itertools import groupby

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "wholecase11.json").read_text())
COVER = runpy.run_path(str(HERE / "cutset11.py"))
S = COVER["scope"]
POS = S["POS"]
require, digest = S["require"], S["digest"]


def encode(d):
    return json.dumps(
        d, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def array(z, name):
    raw = z.read(name + ".npy")
    require(raw[:8] == b"\x93NUMPY\x01\x00", "array header")
    header = 10 + int.from_bytes(raw[8:10], "little")
    x = ast.literal_eval(raw[10:header].decode("ascii"))
    require(
        x["descr"] == "<f8"
        and not x["fortran_order"]
        and set(x) == {"descr", "fortran_order", "shape"},
        "expected plain binary64",
    )
    shape = x["shape"]
    require(len(raw) == header + 8 * math.prod(shape), "array dimensions")
    return shape, raw[header:]


def pack(o):
    table = S["readfile"](o / "joint_original.csv")
    accepted = {
        r["uid"]: r
        for r in S["readfile"](o / "bracket_audit.csv")
        if r["certificate"] == "verified"
    }
    require(len({r["uid"] for r in table}) == len(table) == 3850, "duplicate identity")
    groups = defaultdict(list)
    for r in table:
        if r["uid"] in accepted:
            groups[r["archive"]].append(r)
    paths = {}
    total = 0
    for file, rows in sorted(groups.items()):
        require(Path(file).name == file and file.endswith(".npz"), "source archive")
        with zipfile.ZipFile(o / "joint_original" / file) as z:
            for r in rows:
                uid = r["uid"]
                shape, c = array(z, r["record"] + "_c")
                size, t = array(z, r["record"] + "_t")
                (n,) = size
                require(0 < n < 10**5 and shape == (n, 6, 3), "wrong coefficient count")
                sha = digest(c + t)
                require(
                    r["success"] == "1"
                    and r["coef_sha"] == sha == accepted[uid]["coef_sha"],
                    "coefficient digest mismatch",
                )
                paths[uid] = base64.b64encode(zlib.compress(c + t, 6)).decode()
                total += n
    require(paths.keys() == accepted.keys(), "missing paths")
    data = encode(
        dict(
            protocol=SPEC,
            paths=paths,
            manifest=digest((o / "frozen.csv").read_bytes()),
            route=digest((o / "bracket_audit.csv").read_bytes()),
            segments=total,
        )
    )
    path = o / "portable/capsule_routes.json.gz"
    if path.exists():
        require(
            gzip.decompress(path.read_bytes()) == data, "new claim needs new output"
        )
    else:
        h = path.with_suffix(".tmp")
        h.write_bytes(gzip.compress(data, compresslevel=4, mtime=0))
        h.replace(path)
    print("packed", len(paths), total, digest(data), flush=True)


def lift(z, angle):
    """Use an outward bracket for the endpoint angle modulo 2π. No change
    to the lifted yaw on any segment or at any interior junction."""
    a = Q(angle)
    j = round((z - a) / (2 * COVER["PI"]))
    low, high = sorted([a + 2 * j * p for p in (COVER["LOW"], COVER["HIGH"])])
    require(max(abs(z - low), abs(z - high)) <= POS["EPS"], "terminal yaw")
    return (low + high) / 2, j


def task(buf, ep, name, elapsed):
    n = len(buf) // 152
    require(0 < n < 10**5 and len(buf) == 152 * n, "route bytes")
    ts = struct.unpack_from("<" + str(n) + "d", buf, 144 * n)
    require(all(math.isfinite(t) and t > 0 for t in ts), "time")
    require(abs(sum(map(Q, ts)) - Q(elapsed)) <= POS["EPS"], "duration mismatch")
    start, end = ep
    start_yaw = Q(struct.unpack_from("<d", buf, 16)[0])
    stop_yaw = sum(
        Q(struct.unpack_from("<d", buf, 144 * (n - 1) + 24 * i + 16)[0])
        * Q(ts[-1]) ** i
        for i in range(6)
    )
    a, j = lift(start_yaw, start[2])
    b, k = lift(stop_yaw, end[2])
    return dict(times=ts, start=[*start[:2], a], goal=[*end[:2], b], name=name), k - j


def check(job):
    key, spec, records, raw, dest, proof = job
    grid = S["grid_data"](raw, dict(grids={key: spec} if spec else {}), key, None)
    result = []
    for f, s, packed in records:
        name, uid = f["name"], f["uid"]
        b = zlib.decompress(base64.b64decode(packed, validate=True))
        n = len(b) // 152
        need = s["coef_sha"]
        require(need == digest(b), "source buffer")
        ep = S["endpoints"](f, grid)
        query, turns = task(b, ep, name, float(s["duration"]))
        marker = dest / "plans" / (digest(uid.encode()) + ".json")
        if marker.exists():
            saved = json.loads(marker.read_text())
            require(
                saved["proof"] == proof
                and saved["sha"] == need
                and saved["uid"] == uid,
                "checkpoint source changed",
            )
            result.append(saved)
            continue
        row = dict(
            grid=key, uid=uid, proof=proof, sha=need, body=name, winding=turns, n=n
        )
        try:
            row.update(POS["prove"](b, query, grid))
        except (ValueError, ArithmeticError) as e:
            row.update(status="unresolved", failure=str(e))
        mark = marker.with_suffix(".writing")
        mark.write_bytes(encode(row))
        mark.replace(marker)
        result.append(row)
    return result


def selection(groups, plans, whole, raw, nav, specs):
    hold = {}
    for key, items in groups.items():
        for x in items:
            n = x["uid"]
            if n not in plans:
                continue
            b = zlib.decompress(base64.b64decode(plans[n]))
            initial = (
                S["endpoints"](x, S["grid_data"](raw, dict(grids=specs), key, nav))
                if key.startswith("barn/")
                else [[0, 0, 0]] * 2
            )
            _, w = task(b, initial, x["name"], float(whole[n]["duration"]))
            for node in ("body_" + x["name"], "turn_" + str(w)):
                hold[node] = max(hold.get(node, (0, "")), (len(b), n))
    return {n for _, n in hold.values()}


def verify(o, raw, points, workers, pilot, dest, expected):
    doc, groups, nav, whole = S["census"](o, raw, points)
    data = gzip.decompress((o / "portable/capsule_routes.json.gz").read_bytes())
    sig = digest(data)
    if expected:
        require(sig == expected, "mismatched digest")
    d = json.loads(data)
    plans = d["paths"]
    require(
        d["protocol"] == SPEC
        and d["manifest"] == doc["source"]
        and d["route"] == digest((o / "bracket_audit.csv").read_bytes()),
        "route evidence changed",
    )
    require(
        set(plans) == {n for n, r in whole.items() if r["certificate"] == "verified"},
        "route identities",
    )
    chosen = (
        selection(groups, plans, whole, raw, nav, doc["grids"]) if pilot else set(plans)
    )
    implementation = [
        "wholecase11.py",
        "wholecase11.json",
        "scope11.py",
        "scope11.json",
        "cutset11.py",
        "cutset11.json",
        "verify_capsule11.py",
        "notch_cert11.py",
        "corner_proof11.py",
        "proof_inputs11.json",
        "capsule11.json",
    ]
    proof = digest(
        b"".join((HERE / f).read_bytes() for f in implementation) + sig.encode()
    )
    dest = dest or o / "portable" / ("routes_pilot" if pilot else "routes")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "plans").mkdir(exist_ok=True)
    source = [sig, proof, sorted(chosen) if pilot else []]
    meta = dest / "binding.json"
    if meta.exists():
        require(
            json.loads(meta.read_text()) == source,
            "use a new directory to re-check a different bundle",
        )
    else:
        meta.write_bytes(encode(source))
    jobs = []
    for key, items in groups.items():
        tasks = [
            (t, whole[t["uid"]], plans[t["uid"]]) for t in items if t["uid"] in chosen
        ]
        if not tasks:
            continue
        require(not key.startswith("nav/"), "blocked dataset")
        # Divide long map jobs into several batches to avoid worker imbalance.
        for i in range(0, len(tasks), 12):
            jobs.append(
                (key, doc["grids"].get(key), tasks[i : i + 12], raw, dest, proof)
            )
    jobs.sort(key=lambda j: -sum(len(r[2]) for r in j[2]))
    rows = []

    def collect(it):
        for j, chunk in enumerate(it, 1):
            rows.extend(chunk)
            if j % 20 == 0:
                print("completed", j, len(jobs), "paths", len(rows), flush=True)

    if workers > 1:
        with multiprocessing.Pool(workers) as pool:
            collect(pool.imap_unordered(check, jobs))
    else:
        collect(map(check, jobs))
    require(
        len(chosen) == len(rows) and {r["uid"] for r in rows} == chosen, "lost rows"
    )
    rows.sort(key=lambda x: x["uid"])
    S["writefile"](dest / "checks.csv", rows)
    result = dict(
        claim=sig,
        checker=proof,
        selected=len(chosen),
        maps=len({r["grid"] for r in rows}),
        segments=sum(r["n"] for r in rows),
        winding=Counter(r["winding"] for r in rows),
        outcomes=Counter(r["status"] for r in rows),
        depth=max(r.get("depth", 0) for r in rows),
        maximum_pva=max(r.get("max_error", 0) for r in rows),
        leaves=sum(r.get("leaves", 0) for r in rows),
    )
    require(pilot or result["segments"] == d["segments"], "segment count")
    print(result, flush=True)
    (dest / "summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    require(
        result["outcomes"]["verified"] == len(chosen),
        "some whole-route claims remain unresolved",
    )


def tests():
    ep = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    zero = struct.pack("<19d", *([0.0] * 18 + [1.0]))
    a, k = task(zero, ep, "L", 1.0)
    require(k == 0 and a["name"] == "L", "in-place route")
    for w in (-8, -1, 2, 7):
        c = struct.pack("<19d", 0.0, 0.0, 2 * math.pi * w, *([0.0] * 15 + [1.0]))
        a, k = task(c, ep, "L", 1.0)
        require(k == 0 and abs(a["goal"][2] - 2 * math.pi * w) < 1.0e-9, "lift")
    for b, elapsed in (
        (zero, 1.1),
        (zero[:-8], 1.0),
        (struct.pack("<19d", 0.0, 0.0, 0.005, *([0.0] * 15 + [1.0])), 1.0),
    ):
        try:
            task(b, ep, "L", elapsed)
        except (ValueError, ArithmeticError):
            continue
        raise AssertionError("bad endpoint or time accepted")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["test", "pack", "pilot", "verify"])
    p.add_argument("--root", type=Path, default=Path("results/mf11"))
    p.add_argument("--raw", type=Path, default=Path("results/mf10/raw"))
    p.add_argument("--table", type=Path, default=Path("results/mf10/points.csv"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path)
    p.add_argument("--digest")
    a = p.parse_args()
    require(1 <= a.workers <= 64, "worker count")
    tests()
    if a.mode == "test":
        print("standalone route parameter checks passed")
    elif a.mode == "pack":
        pack(a.root)
    else:
        verify(a.root, a.raw, a.table, a.workers, a.mode == "pilot", a.out, a.digest)
