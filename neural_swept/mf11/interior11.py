"""BARN world audit. No decision here is an input to the planner.
Changing the grid primitive is a counterfactual, never a replacement protocol.
"""

import io, gzip, json, base64, hashlib, sys, math, zipfile, os
from fractions import Fraction as Q
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.ndimage import binary_erosion
from protocol import raw, old, OUT, write, read, group, dump, sha, Grid, parallel
from solid11 import Solid, contacts
from verify_capsule11 import validate, raster, prove, digest, LOCK, require
from corner_proof11 import orient

CFG = Path(__file__).with_suffix(".json")
S = json.loads(CFG.read_text())
H = Q(S["pitch_mm"], 1000)
D = Q(S["clearance_mm"], 1000)
A = Q(S["radius_mm"], 1000)
origin = (Q("-4.5"), Q(0))
dest = OUT / "tables/interior"
cache = OUT / "interior"


def gap(x, y):
    return x * x + y * y


def check_mask(a, w):
    require(a.shape == w.shape and a.dtype == w.dtype == bool, "world and raw masks")
    inside = binary_erosion(a, np.ones((3, 3), bool))
    require(np.array_equal(a & ~inside, w), "difference must equal erosion")
    # Every boundary face of this exact union of closed cells has a
    # grid neighbour in the XML model. Its centre covers both corners.
    count = 0
    for j, i in np.argwhere(inside):
        for x, y in [(j + 1, i), (j - 1, i), (j, i + 1), (j, i - 1)]:
            if not inside[x, y]:
                require(w[x, y], "uncovered face")
                count += 1
    require(A == H / 2 and gap(H / 2, H / 2) < (A + D) ** 2, "clearance too small")
    return inside, count


def gap_to_hidden(p, missing):
    if not len(missing):
        return None
    x, y = p[:2]
    return min(
        max(
            abs(x - origin[0] - (int(i) + Q(1, 2)) * H),
            abs(y - origin[1] - (int(j) + Q(1, 2)) * H),
        )
        - H / 2
        for j, i in missing
    )


def pose(c, u):
    return [sum(Q(float(v)) * u**i for i, v in enumerate(a)) for a in c.T]


def square_counter(c, t, hit, grid, name):
    """Exact material point and square cell. Floats suggest candidates only."""
    idx = int(hit[12])
    oid = int(hit[1])
    if oid < 0:
        return
    require(0 <= idx < len(c), "invalid chord")
    j, i = divmod(oid, grid.shape[1])
    require(grid[j, i], "unknown occupied cell")
    u = Q(float(hit[9]))
    require(0 <= u <= Q(float(t[idx])), "event outside the trajectory")
    p = pose(c[idx], u)
    px, py, theta = p
    # Round only the anchor, not the trajectory. Carry its angular
    # displacement into the distance inequality as a Lipschitz error.
    anchor = Q(round(theta * 2**32), 2**32)
    if abs(anchor) >= 16:
        return
    co, si, rotation_error = orient(anchor)
    body = LOCK["bodies"][name]
    dims = [max(map(abs, v)) for v in zip(*body)]
    require(
        len(body) == 4
        and set(map(tuple, body))
        == {(sx * dims[0], sy * dims[1]) for sx in [-1, 1] for sy in [-1, 1]},
        "control requires a centred rectangle",
    )
    require(sum(Q(v) ** 2 for v in dims) < 1, "radius outside bound")
    # Choose any point of the robot. Clamping the hint keeps it on
    # material even near a discontinuous support switch.
    x, y = Q(float(hit[4])) - px, Q(float(hit[5])) - py
    hint = co * x + si * y, co * y - si * x
    a, b = [
        max(-Q(r), min(Q(r), Q(round(v * 10**9), 10**9))) for v, r in zip(hint, dims)
    ]
    X, Y = px + co * a - si * b, py + si * a + co * b
    L, B = origin[0] + i * H, origin[1] + j * H
    x1, y1 = max(L, min(L + H, X)), max(B, min(B + H, Y))
    err = abs(anchor - theta) + rotation_error
    sq = gap(X - x1, Y - y1)
    if err < D and sq < (D - err) ** 2:
        return dict(
            piece=idx,
            time_hex=float(u).hex(),
            cell_row=j,
            cell_col=i,
            point_body_x=str(a),
            point_body_y=str(b),
            upper_mm=math.nextafter(
                (math.sqrt(float(sq)) + float(err)) * 1000, math.inf
            ),
        )


def countercheck(buf, sweep, mask, name):
    n = len(buf) // (19 * 8)
    values = np.frombuffer(buf, dtype="<f8")
    c = values[: 18 * n].reshape(n, 6, 3)
    t = values[-n:]
    cand = contacts(
        sweep, c, t, bins=12, k=3, refine=8, merge=0.1, maxhits=max(n * 20, 90)
    )
    for i in np.argsort(cand[:, 0]):
        if cand[i, 0] > 0.09000001:
            break
        proof = square_counter(c, t, cand[i], mask, name)
        if proof:
            return proof
    code, v, _, _ = sweep.check(c, t, depth=19)
    if code < 1 and v[0] < 0.09:
        return square_counter(c, t, v, mask, name)


def test():
    require(H == Q(3, 20) and D == Q(9, 100), "changed units")
    a = np.ones((7, 7), bool)
    w = a.copy()
    w[1:-1, 1:-1] = False
    inside, sides = check_mask(a, w)
    require(sides == 20 and inside.sum() == 25, "wall")
    # The centre of the removed solid is free under the boundary-only
    # model in R^2, but cannot be reached from outside at 90 mm.
    require(3 * H > A + D and 0 < A + D, "global equality counterexample")
    damaged = w.copy()
    damaged[0, 3] = False
    try:
        check_mask(a, damaged)
    except ValueError:
        pass
    else:
        raise ValueError("accepted damaged mask")
    # The diagonal of the 150 mm square extends beyond its inscribed
    # circle. One point can be safe for the circle but unsafe for the cell.
    p = Q(".13")
    require(gap(p, p) > (A + D) ** 2 and gap(p - A, p - A) < D**2, "square discrepancy")
    # Unit and exact-threshold controls for witness membership and timing.
    b = np.zeros((1, 6, 3))
    t = np.ones(1)
    b[0, 0] = [
        float(origin[0] + 3 * H + H / 2),
        float(4 * H + Q(".215") + D - Q("1e-8")),
        0.0,
    ]
    hit = np.zeros(13)
    hit[1] = 24
    hit[4:6] = b[0, 0, :2] - [0.0, 0.215]
    require(
        square_counter(b, t, hit, w | inside, "jackal") is not None,
        "near-bound violation",
    )
    b[0, 0, 1] += 2.0e-8
    require(
        square_counter(b, t, hit, w | inside, "jackal") is None, "outside violation"
    )
    print("interior controls passed", flush=True)


def inspect(job):
    i, task, spec, source = job
    key = f"barn/{i}"
    label = f"barn.{i}.{i}"
    filename = cache / (str(i) + ".json")
    if filename.exists():
        saved = json.loads(filename.read_text())
        require(
            saved["binding"] == source and saved["row"]["key"] == key,
            "checkpoint mismatch",
        )
        return saved["row"], saved["plans"]
    ref, queries = old.barn(i)
    if not spec:
        spec = dict(
            pitch=0.15,
            origin=[-4.5, 0.0, 0.0],
            cylinders=True,
            shape=[70, 30],
            occ=digest(ref.a.tobytes()),
        )
    world, pitch, W, B, is_disc, org = raster(raw, key, spec)
    require(is_disc and tuple(org) == (*origin, Q(0)), "coordinate convention")
    mask = np.array([list(x) for x in world], bool)
    require(np.array_equal(mask, ref.a), "different map sources")
    with zipfile.ZipFile(raw / "BARN_dataset.zip") as z:

        def load(k):
            return np.load(
                io.BytesIO(z.read(f"BARN_dataset/{k}_files/{k}_{i}.npy")),
                allow_pickle=False,
            )

        a, path = load("grid").astype(bool), load("path")
    inside, faces = check_mask(a.T, mask[34:64])
    filled = mask.copy()
    filled[34:64] = a.T
    missing = np.argwhere(filled & ~mask)
    require(len(missing) == inside.sum(), "truncated complement")
    body = LOCK["bodies"]["jackal"]
    R = Q(1, 3)
    require(all(gap(*map(Q, v)) < R**2 for v in body), "failed initial radius")
    endpoints = []
    for k in [0, -1]:
        x, y = map(int, path[k])
        require(
            tuple(map(int, queries[0][1 if k == 0 else 2])) == (y + 34, x),
            "raw task alignment",
        )
        p = origin[0] + (x + Q(1, 2)) * H, origin[1] + (y + 34 + Q(1, 2)) * H
        endpoints.append(gap_to_hidden(p, missing))
    result = dict(
        key=key,
        uid=label,
        missing=len(missing),
        faces=faces,
        map=i,
        xml=int(mask.sum()),
        within=int(mask[34:64].sum()),
        raw=int(a.sum()),
        window=int(bool(task)),
    )
    if task:
        require(task["grid"] == key and task["name"] == "jackal", "task identity")
        for point in ["start", "goal"]:
            endpoints.append(gap_to_hidden(tuple(map(Q, task[point])), missing))
    for value, field in zip(
        endpoints, ["start", "goal", "splice_start", "splice_goal"]
    ):
        if value is not None:
            require(value > R, "start or goal could overlap a missing square")
            result[field] = float(value)
    report = []
    if task and task["plans"]:
        f = ([bytearray(row) for row in filled.astype("u1")], pitch, W, B, True, org)
        square = (*f[:4], False, org)
        sweep = Solid(np.array(body), Grid(filled, 0.15, [-4.5, 0.0, 0.0]), gate=2)
        for k, data in task["plans"].items():
            buf = base64.b64decode(data, validate=True)
            require(digest(buf) == k, "changed plan")
            rec = prove(buf, task, f)
            require(rec["status"] == "verified", "restored cylinder disagreement")
            info = countercheck(buf, sweep, filled, "jackal")
            if info:
                state = "strict_witness"
            else:
                try:
                    state = prove(buf, task, square)["status"]
                except ArithmeticError:
                    state = "unresolved"
            refs = [
                name + "/" + mode
                for name, col in task["status"].items()
                for mode, (why, sig) in col.items()
                if sig == k
            ]
            if task["closure"][1] == k:
                refs += ["closure"]
            report.append(
                dict(
                    uid=label,
                    sha=k,
                    missing=len(missing),
                    disk=rec["status"],
                    n=rec["segments"],
                    square=state,
                    references=refs,
                    **(info or {}),
                )
            )
    dump(filename, dict(binding=source, row=result, plans=report))
    return result, report


def run(scope):
    fn = OUT / "portable/capsule_full.json.gz"
    content = gzip.decompress(fn.read_bytes())
    tag = digest(content)
    d = json.loads(content)
    require(
        d["scope"] == "full"
        and tag
        == json.loads((OUT / "portable/full/summary.json").read_text())["claim"],
        "capsule hash",
    )
    validate(d, raw, None)
    design = dict(capsule=tag, raw=sha(raw / "BARN_dataset.zip"), config=sha(CFG))
    indices = [0, 3, 7] if scope == "smoke" else range(S["worlds"])
    jobs = [
        (i, d["tasks"].get(f"barn.{i}.{i}"), d["grids"].get("barn/" + str(i)), design)
        for i in indices
    ]
    results = parallel(inspect, jobs, min(int(os.getenv("WORKERS", 4)), 8))
    maps = [a for a, b in results]
    paths = [x for a, b in results for x in b]
    if scope == "smoke":
        print(maps, Counter(x["square"] for x in paths))
        return
    require(len(maps) == 300 and sum(v["window"] for v in maps) == 274, "wrong scope")
    require(
        sum(v["missing"] for v in maps) == 3193
        and sum(v["missing"] > 0 for v in maps) == 236,
        "missing interior",
    )
    index = {
        (v["uid"], v["sha"])
        for v in read(OUT / "portable/full/checks.csv")
        if v["grid"].startswith("barn/")
    }
    require(
        len(paths) == len(index) and {(v["uid"], v["sha"]) for v in paths} == index,
        "wrong references",
    )
    stats = []
    for sub, batch in [("all", paths), ("differ", [v for v in paths if v["missing"]])]:
        for method in ["all"] + sorted({arm for v in paths for arm in v["references"]}):
            sel = [v for v in batch if method == "all" or method in v["references"]]
            counts = Counter(v["square"] for v in sel)
            stats.append(
                dict(
                    scope=sub,
                    method=method,
                    n=len(sel),
                    uids=len({x["uid"] for x in sel}),
                    disk=sum(x["disk"] == "verified" for x in sel),
                    **{
                        k: counts[k]
                        for k in ["strict_witness", "verified", "unresolved"]
                    },
                )
            )
    write(dest / "maps.csv", maps)
    write(dest / "plans.csv", paths)
    write(dest / "summary.csv", stats)
    dump(dest / "inputs.json", design)
    print(
        "records", len(maps), "exposed sides", sum(v["faces"] for v in maps), flush=True
    )
    for v in stats:
        if v["method"] in ["all", "jointcover_original/gate_joint"]:
            print(v)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "test":
            test()
        elif arg in ["smoke", "full"]:
            run(arg)
        else:
            raise ValueError(arg)
