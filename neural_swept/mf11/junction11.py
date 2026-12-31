"""Independent endpoint test on an existing family of maps, supplementary only."""

import collections
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import shapely as sh
from protocol import (
    partition,
    old,
    legacy,
    OUT,
    SAFE,
    write,
    read,
    atomic,
    sha,
    dump,
    group,
    bc0,
)
from trial11 import scene_hash, startup
from bend11 import propose, now, ms, Solid, ramps, stretch
from lift11 import lift
from common11 import common, Fused
from integer11 import joints, limits, exact, Plan, paired11
import maps2
import oneclock11

config = Path(__file__).with_suffix(".json")
design = json.loads(config.read_text())
root = OUT / "junction"
tag = design["tag"]


def shapes():
    bodies = maps2.shapes()
    key = "fork11"
    p = np.array(design[key])
    assert sh.Polygon(p).is_valid and sh.Polygon(p).exterior.is_ccw
    legacy.register(key, p)
    assert np.array_equal(partition(key)[0], p)
    bodies[key] = hashlib.sha256(p.tobytes()).hexdigest()
    return bodies


def queries(file, issue=2):
    if issue not in (2, 3):
        raise ValueError("unsupported scenario file")
    g, previous = maps2.read_grid(file)
    if issue == 3:
        previous += queries(file, 2)[1]
    path = "scen-even/" + file[:-4] + f"-even-{issue}.scen"
    with zipfile.ZipFile(maps2.source / "mapf-scen-even.zip") as z:
        lines = z.read(path).decode().splitlines()
    assert lines[0].strip() == "version 1"

    def pair(t):
        return tuple(sorted(map(tuple, t[1:3])))

    used = {pair(t) for t in previous}
    candidates = []
    for i, row in enumerate(lines[1:]):
        if not row.strip():
            continue
        a = row.split()
        assert (
            a[1] == file
            and len(a) == 9
            and g.a.shape == tuple(int(a[k]) for k in (3, 2))
        )
        x, y, u, v = map(int, a[4:8])
        p, q = [len(g.a) - 1 - y, x], [len(g.a) - 1 - v, u]
        t = i, p, q, float(a[-1])
        for r, c in [p, q]:
            assert 0 <= r < len(g.a) and 0 <= c < g.a.shape[1] and not g.a[r, c]
        if pair(t) in used:
            continue
        candidates.append(t)
        used.add(pair(t))
    n = len(candidates)
    if not n:
        raise ValueError("no new input")
    take = np.linspace(0, n - 1, min(n, design["rows"]), dtype=int)
    return g, [candidates[i] for i in take]


def maps():
    return [
        r for r in read(maps2.root / "maps.csv") if r["family"] in design["families"]
    ]


def cache(one, root=root, config=config, issue=2):
    g, cases = queries(one["file"], issue)
    file = one["file"]
    assert maps2.fingerprint(g.a) == one["bitmap"]
    path = root / (file + ".npz")
    csv = root / (file + ".csv")
    if path.is_file() and csv.is_file():
        with np.load(path, allow_pickle=False) as z:
            assert str(z["config"]) == sha(config)
        return read(csv)
    data = {"config": sha(config)}
    rows = []
    for name in design["names"]:
        for t in cases:
            r, sc = old.prep(g, t, name)
            r.pop("front_ms", None)
            idx = len(rows)
            r.update(
                id=idx,
                scenario_row=t[0],
                dataset=one["family"],
                map=file,
                name=name,
                uid=f"even{issue}.{file}.{t[0]}.{name}",
                corridor=int(file[:-4].split("-")[-1]),
            )
            assert (r["front"] == "repair") == (sc is not None)
            if sc is not None:
                r.update(scene_sha=scene_hash(sc))
                for k, a in zip("qtp", sc[1:], strict=True):
                    data[f"{idx}_{k}"] = a
            rows.append(r)
    d = io.BytesIO()
    np.savez_compressed(d, **data)
    atomic(path, d.getvalue())
    write(csv, rows)
    return read(csv)


def identity(root=root, config=config):
    return dict(
        design=sha(config),
        shapes=shapes(),
        tasks=sha(root / "tasks.csv"),
        source=sha(maps2.root / "tasks.csv"),
        caches={p.name: sha(p) for p in sorted(root.glob("*.npz"))},
    )


def freeze(root=root, config=config, issue=2):
    maps2.fetch()
    assert maps2.settings() == json.loads((maps2.root / "lock.json").read_text())
    shapes()
    trials = [r for m in maps() for r in cache(m, root, config, issue)]
    assert len(trials) == len({x["uid"] for x in trials})
    if not (root / "lock.json").exists():
        write(root / "tasks.csv", trials)
        dump(root / "lock.json", identity(root, config))
    assert (
        identity(root, config) == json.loads((root / "lock.json").read_text())
        and read(root / "tasks.csv") == trials
    )
    print(
        sha(root / "tasks.csv"),
        len(trials),
        collections.Counter((x["dataset"], x["front"]) for x in trials),
    )


def stream(root=root, config=config, issue=2):
    assert identity(root, config) == json.loads((root / "lock.json").read_text())
    index = group(read(root / "tasks.csv"), "map")
    keys = design["names"]
    for i, m in enumerate(maps()):
        file = m["file"]
        g, problems = queries(file, issue)
        assert maps2.fingerprint(g.a) == m["bitmap"]
        series = []
        with np.load(root / (file + ".npz"), allow_pickle=False) as z:
            for n, (r, t) in enumerate(
                zip(index.pop((file,)), problems * len(keys), strict=True)
            ):
                assert (
                    r["src"] == str(t[1])
                    and r["dst"] == str(t[2])
                    and int(r["scenario_row"]) == t[0]
                )
                assert int(r["id"]) == n and r["name"] == keys[n // len(problems)]
                sc = None
                if r["front"] == "repair":
                    sc = (r["name"], *(z[f"{n}_{k}"] for k in "qtp"))
                    assert scene_hash(sc) == r["scene_sha"]
                series.append((r, sc))
        yield i, g, series
    assert not index


def backend(g, sc, name, method, cap):
    if method in ("B2", "C6", "gate"):
        return common(g, sc, name, method, cap)
    assert method in ("centred", "swing")
    start = now()
    r, p = common(g, sc, name, "gate", cap)
    if p is not None or r["reason"] not in (
        "front",
        "front_limit",
        "duration",
        "limit",
    ):
        return r, p
    # No second clock. The status of the first (failed) attempt remains recorded.
    initial = r["reason"]
    _, q, t0, _ = sc
    b = partition(name)[0]
    s = Solid(b, g, gate=1)
    left = cap - ms(start)
    if left <= 0:
        return r, None
    path, log = propose(
        s,
        q[[0, -1]],
        method == "swing",
        left,
        design["max_expansions"],
        diagnostic=False,
    )
    r.update(first_stop=initial, **{"junction_" + k: v for k, v in log.items()})
    r["queries"] += log["pairs"]
    if path is None or ms(start) >= cap:
        return r, None
    ans = lift(path, t0)
    if ans is None:
        c, t = ramps(path)
        ans = stretch(c, t, t0)
    if ans is None:
        r.update(reason="duration")
        return r, None
    c, t = ans
    r.update(repair_front=1, new_knots=len(t) - len(t0), stop_count=len(path) - 2)
    tick = now()
    d, _, bounds, _ = s.check(c, t, depth=16)
    r["queries"] += s.counts()["pairs"] - log["pairs"]
    r.update(
        area_ms=r.get("area_ms", 0.0) + ms(tick),
        area_checks=r.get("area_checks", 0) + 1,
    )
    if d != 1 or bounds[0] < SAFE:
        r.update(reason="junction_witness" if d == 0 else "junction_unresolved")
        return r, None
    tick = now()
    gate = Fused(g)
    code, lo, hi, count = gate.review_trajectory(b, c, t)
    r.update(
        review_poses=r.get("review_poses", 0) + gate.n,
        review_pairs=r.get("review_pairs", 0) + gate.pairs,
        review_cells=r.get("review_cells", 0) + gate.cells,
        lower=lo,
        clearance=hi,
        area_lower=bounds[0],
        area_upper=bounds[1],
        junction_review_ms=ms(tick),
        junction_calls=count,
    )
    if code != "ok" or lo < SAFE:
        r.update(reason="junction_" + code)
        return r, None
    ep = joints(c, t)
    if (
        abs(t.sum() - t0.sum()) > 1.0e-8
        or abs(ep[0, -1] - bc0(q)[3:]).max() > 1.0e-7
        or abs(ep[1, 0] - bc0(q)[:3]).max() > 1.0e-7
        or abs(ep[0, :-1] - ep[1, 1:]).max(initial=0.0) > 1.0e-7
    ):
        r.update(reason="junction_endpoint")
        return r, None
    status, info = limits(c, t)
    if not (status == 1).all():
        r.update(reason="junction_limits")
        return r, None
    tick = now()
    proof = exact.verify(g, b, c, t)
    r.update(
        derivative_upper=info[:, 1].max(),
        integer_ms=ms(tick),
        **{"integer_" + k: v for k, v in proof.items()},
    )
    if proof["code"] != 1 or r.get("wrong"):
        r.update(reason="junction_" + proof["status"])
        return r, None
    r.update(success=1, reason="ok", junction_result=1)
    return r, Plan(c, t)


def execute(g, sc, name, m, cap):
    return oneclock11.execute(
        g, sc, name, m, cap, backend=backend, verification="shared"
    )


def run():
    methods = design["methods"]
    startup(methods)
    n = sum(x["front"] == "repair" for x in read(root / "tasks.csv"))
    paired11.compare(
        tag,
        "junction",
        False,
        methods,
        design["cap"],
        design["seed"],
        execute,
        oneclock11.control,
        stamp=design,
        source=stream,
        population=n,
    )


def report():
    import paired_report11
    import stats11

    stats11.K.extend(
        k
        for k in (
            "junction_shifts",
            "junction_proposals",
            "junction_pairs",
            "junction_result",
            "junction_review_ms",
            "integer_ms",
            "veto_ms",
        )
        if k not in stats11.K
    )
    paired_report11.evidence(tag, [tag], design["contrasts"])
    index = {r["uid"]: r for r in read(root / "tasks.csv")}
    stats = []
    for r in read(OUT / (tag + ".csv")):
        meta = index[r["uid"]]
        stats.append(dict(r, corridor=meta["corridor"]))
    breakdown = []
    for (name, family, span, k), rows in group(
        stats, "name", "dataset", "corridor", "method"
    ).items():
        breakdown.append(
            dict(
                name=name,
                dataset=family,
                pitch=span,
                method=k,
                n=len(rows),
                ok=sum(int(x["success"]) for x in rows),
                attempts=sum(bool(x.get("first_stop")) for x in rows),
                added=sum(
                    bool(x.get("junction_result")) and int(x["success"]) for x in rows
                ),
                mean_ms=np.mean([float(x["ms"]) for x in rows]),
            )
        )
    write(root / "subgroups.csv", breakdown)


if __name__ == "__main__":
    for cmd in sys.argv[1:]:
        {"freeze": freeze, "run": run, "report": report}[cmd]()
