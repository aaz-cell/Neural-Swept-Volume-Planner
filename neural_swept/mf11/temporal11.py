"""What solid violations evade initial support or boundary-cloud checks?"""

from collections import Counter
from pathlib import Path
import argparse, gzip, json, multiprocessing, runpy

BEGIN = runpy.run_path(str(Path(__file__).with_name("start11.py")))
S, P, require, parts, point, bind = map(
    BEGIN.__getitem__, "S P require parts point bind".split()
)

SPEC = json.loads(Path(__file__).with_suffix(".json").read_text())


def level(g, body, t, c):
    tasks = []
    for j, (dt, raw) in enumerate(zip(t, c)):
        v = parts(raw, dt)[0]
        poly = [tuple(x - y for x, y in zip(pt, g[-1])) for pt in v]
        tasks.append((j, 0, poly))
    uncertain = []
    stats = Counter()
    for d in range(1, SPEC["max_power"] + 1):
        children = []
        for seg, l, v in tasks:
            if P["interval"](v, body, g, stats):
                continue
            left, right = P["halves"](v)
            if not P["interval"]([right[0]], body, g, stats):
                hit = point(g, body, right[0])
                if hit is not None:
                    return dict(
                        first=d,
                        maybe=min(uncertain, default=-1),
                        segment=seg,
                        sample=2 * l + 1,
                        divisions=1 << d,
                        entity=hit[0],
                        part=hit[1],
                    )
                uncertain.append(d)
            children.extend(((seg, 2 * l, left), (seg, 2 * l + 1, right)))
        tasks = children
        if not tasks:
            break
    return dict(first=-1, maybe=min(uncertain, default=-1))


def one(data):
    key, g, rows = data
    result = []
    for info, task, b in rows:
        q, t, c, _ = bind(g, info, task, b)
        rec = level(g, info["name"], t, c)
        result.append(dict(uid=info["uid"], dataset=info["dataset"], **rec))
    return result


def control():
    # Quintic rest-to-rest, one side of a full square to the other.
    u = S["U"]
    rows = [bytearray(16) for i in range(8)]
    rows[3][7] = 1
    g = rows, u, u * 16, u * 8, False, (0, 0, 0)
    z = [2.5, 3.5, 0] + [0] * 6 + [110, 0, 0, -165, 0, 0, 66, 0, 0]
    require(level(g, "rect", [1], [z])["first"] == 1, "midpoint")
    rows[3][7] = 0
    require(level(g, "rect", [1], [z])["first"] == -1, "clear")
    rows[3][3] = 1
    require(level(g, "rect", [1], [z])["first"] == 2, "quarter")
    return True


def run(o, raw, points, workers):
    doc, groups, nav, _ = S["census"](o, raw, points)
    start = S["readfile"](o / "portable/start/checks.csv")
    truth = {r["uid"]: r for r in start if r["front"] == "repair"}
    cases = json.loads(
        gzip.decompress((o / "portable/capsule_start.json.gz").read_bytes())
    )["initial"]
    jobs = []
    detections = []
    for key, items in groups.items():
        data = []
        for r in items:
            if r["front"] != "repair":
                continue
            uid = r["uid"]
            status = truth[uid]["status"]
            if status == "interior":
                source = doc["tasks"][uid]
                data.append(
                    (
                        r,
                        {k: source[k] for k in ["start", "goal", "times", "init"]},
                        cases[uid],
                    )
                )
            else:
                require(status in ("knot", "verified"), "unknown tag")
                detections.append(
                    dict(
                        uid=uid,
                        dataset=r["dataset"],
                        first=0 if status == "knot" else -1,
                        maybe=-1,
                    )
                )
        if data:
            jobs.append((key, S["grid_data"](raw, doc, key, nav), data))
    with multiprocessing.get_context("fork").Pool(workers) as p:
        for block in p.imap_unordered(one, jobs):
            detections += block
    require(
        len(detections) == 3050 and set(truth) == {r["uid"] for r in detections},
        "scope",
    )
    for r in detections:
        init = truth[r["uid"]]
        r["origin"] = init["status"]
        if (
            r["origin"] == "interior"
            and int(init["denominator"]) <= 1 << SPEC["max_power"]
        ):
            require(
                0 < r["first"] and 1 << r["first"] <= int(init["denominator"]),
                "nesting",
            )
    area = o / "portable/sampling"
    S["writefile"](area / "checks.csv", sorted(detections, key=lambda r: r["uid"]))
    stats = dict(
        first=Counter(r["first"] for r in detections),
        maybe=Counter(r["maybe"] for r in detections),
        seed=SPEC["seed"],
        source=doc["source"],
    )
    print(stats)
    (area / "summary.json").write_text(
        json.dumps(stats, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/mf11"))
    parser.add_argument("--raw", type=Path, default=Path("results/mf10/raw"))
    parser.add_argument("--table", type=Path, default=Path("results/mf10/points.csv"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--test", action="store_true")
    arg = parser.parse_args()
    control()
    if not arg.test:
        run(arg.root, arg.raw, arg.table, arg.workers)
