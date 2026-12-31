"""A single 500 ms route. No oracle inputs. Save trajectory arrays independently of timing."""

from portfolio11 import *
from challenge11 import outline_jobs
from zipfile import ZipFile
from tiles11 import attempt
from flow11 import limits
from trial11 import scene_hash
import shapely as sh

CONF = Path(__file__).with_suffix(".json")
C = json.loads(CONF.read_text())


def register():
    poly = np.asarray(C["stair11"], float)
    assert sh.Polygon(poly).is_valid and sh.is_ccw(sh.LinearRing(poly))
    legacy.register("stair11", poly)


def heldout():
    register()
    used = (
        {j[1] for j in old.spec()}
        | {j[1] for j in jobs("confirm")}
        | {j[1] for j in outline_jobs()}
    )
    for d in ("room", "maze", "random", "street"):
        with ZipFile(raw / (d + "-map.zip")) as z:
            names = [
                f
                for f in sorted(z.namelist())
                if f.endswith(".map")
                and f not in used
                and (d != "street" or f.endswith("_256.map"))
            ]
        ix = np.linspace(0, len(names) - 1, C["unseen"]["maps_per_dataset"], dtype=int)
        assert len(set(ix)) == len(ix)
        for j in ix:
            for n in C["unseen"]["shapes"]:
                yield d, names[j], n


def load_new(job):
    register()
    g, t = prepare(job)
    assert len(t) == 100 and g.r == C["unseen"]["metres_per_cell"]
    return g, [
        t[i] for i in np.linspace(0, len(t) - 1, C["unseen"]["task_count"], dtype=int)
    ]


def cache(job):
    d, f, n = job
    dest = OUT / "bracket_inputs" / f"{d}_{f}_{n}.pkl"
    if not dest.exists():
        g, tasks = load_new(job)
        rows = []
        for task in tasks:
            m, sc = old.prep(g, task, n)
            m.pop("front_ms", None)
            m.update(
                dataset=d,
                map=f,
                uid=f"{d}.{f}.{task[0]}.{n}",
                geom=hashlib.sha256(
                    g.a.tobytes() + partition(n)[0].tobytes()
                ).hexdigest(),
            )
            if sc is not None:
                m["sha"] = scene_hash(sc)
            rows.append((m, sc))
        atomic(dest, pickle.dumps(rows, protocol=5))
    return pickle.loads(dest.read_bytes())


def freeze():
    tasks = list(heldout())
    assert len(tasks) == 96
    data = parallel(cache, tasks)
    v = [m for p in data for m, _ in p]
    assert len({x["uid"] for x in v}) == len(v) == 1536
    p = OUT / "unseen.csv"
    if p.exists():
        assert {x.get("sha") for x in v if "sha" in x} == {
            x["sha"] for x in read(p) if x["sha"]
        }
    else:
        write(p, v)
    files = [CONF, p] + [
        Path(__file__).with_name(x)
        for x in ("tiles11.cpp", "tiles11.py", "front11.hpp", "front11.py")
    ]
    summary = dict(sha={str(x): sha(x) for x in files}, jobs=tasks)
    h = OUT / "unseen_lock.json"
    if h.exists():
        assert json.loads(h.read_text())["sha"] == summary["sha"]
    else:
        dump(h, summary)
    print(sha(h), collections.Counter(r["front"] for r in v))


def scenes(which):
    if which in ("original", "dev"):
        yield from iterator(which)
        return
    assert which == "unseen"
    expected = {x["uid"]: x for x in read(OUT / "unseen.csv")}
    for idx, j in enumerate(heldout()):
        g, t = load_new(j)
        rows = []
        for (r, sc), task in zip(cache(j), t):
            assert r["id"] == task[0]
            label = expected[r["uid"]]
            assert (
                label["geom"]
                == hashlib.sha256(
                    g.a.tobytes() + partition(j[2])[0].tobytes()
                ).hexdigest()
            )
            if sc is not None:
                assert label["sha"] == scene_hash(sc)
            rows.append((r, task))
        yield idx, g, rows


def execute(g, task, name, which="bracket", cap=500.0, record=None):
    start = now()
    # Original A* marks one-pose routes no_path. Retain all such requests as
    # frontend failures for both arms. Do not award an unplanned success.
    if np.array_equal(task[1], task[2]):
        return dict(
            ms=ms(start),
            reason="zero_length",
            queries=0,
            success=0,
            wrong=0,
            audit_ms=0.0,
        )
    f = C["frontends"] if which == "bracket" else ["turn"]
    R = float(np.linalg.norm(partition(name)[0], axis=1).max())
    seen = {}
    cost = collections.Counter()
    for tag in f:
        if tag != "turn":
            p = C[tag]
            if g.discs or R + 0.090001 >= g.r * (1 - 1 / p["phase"]):
                continue
        left = cap - ms(start)
        if left <= 0:
            break
        sol = {}
        if tag == "turn":
            r = replan(g, task, name, "turn", left, sol)
        else:
            r = attempt(g, task, name, p["phase"], p["angles"], p["joint"], left, sol)
        selected = tag
        seen[tag + "_ms"] = r["ms"]
        seen[tag + "_why"] = r["reason"]
        for k in [
            "ms",
            "queries",
            "poses",
            "audit_ms",
            "expanded",
            "area_checks",
            "verify_ms",
            "pairs",
            "fit_ms",
            "front_ms",
            "graph_edges",
            "stencils",
            "templates",
            "links",
            "patterns",
            "wrong",
            "segments_checked",
            "splits",
        ]:
            cost[k] += r.get(k, 0)
        if r["reason"] != "front":
            break
    if not seen:
        return dict(ms=ms(start), reason="timeout", success=0, wrong=0, audit_ms=0.0)
    why = r["reason"]
    if why == "ok":
        # Analytical profiles in both front ends. Check continuous bounds again.
        bound, detail = limits(sol["c"], sol["t"])
        if not np.all(bound == 1):
            why = "bounds"
        seen["derivative_upper"] = float(detail[:, 1].max())
    elapsed = ms(start) - cost["audit_ms"]
    if elapsed > cap:
        why = "timeout"
    if why == "ok" and record is not None:
        record.update(sol)
    r.update(cost)
    r.update(
        **seen,
        ms=elapsed,
        reason=why,
        success=int(why == "ok"),
        selected=selected,
        over=max(0.0, elapsed - cap),
    )
    return r


def run(split):
    check_lock()
    if split == "unseen":
        for p, h in json.loads((OUT / "unseen_lock.json").read_text())["sha"].items():
            assert sha(p) == h, (p, "frozen source changed")
    tag = "joint_" + split
    cpu = pin()
    cap = C["budget_ms"]
    methods = ["bracket"] if split == "original" else ["turn", "bracket"]
    settings = dict(
        cap=cap, methods=methods, split=split, cpu=cpu, definition=sha(CONF)
    )
    root = OUT / tag
    cfgfile = root / "settings.json"
    if cfgfile.exists():
        assert json.loads(cfgfile.read_text()) == settings
    dump(cfgfile, settings)
    negatives = set()
    # Never read a failure list or certificate during execution.
    rows = []
    for i, g, examples in scenes(split):
        dest = root / f"batch_{i}.csv"
        arrays = root / f"accepted_{i}.npz"
        if not dest.exists() or not arrays.exists():
            part = []
            rec = {}
            for m, task in examples:
                for method in np.random.default_rng(
                    113211 + i * 1000 + int(m["id"])
                ).permutation(methods):
                    r = {k: m[k] for k in ("uid", "name", "dataset", "map", "front")}
                    r["method"] = str(method)
                    if m["front"] == "endpoint":
                        r.update(reason="endpoint", success=0)
                    else:
                        sol = {}
                        r.update(execute(g, task, m["name"], method, cap, sol))
                        assert bool(sol) == bool(r["success"])
                        if sol:
                            label = f"{method}_{m['id']}"
                            assert (
                                r["ms"] <= cap
                                and not r["wrong"]
                                and r["audit_ms"] > 0.0
                                and r["lower"] >= SAFE
                            )
                            rec[label + "_c"] = sol["c"]
                            rec[label + "_t"] = sol["t"]
                            r.update(
                                record=label,
                                archive=arrays.name,
                                coef_sha=hashlib.sha256(
                                    sol["c"].tobytes() + sol["t"].tobytes()
                                ).hexdigest(),
                            )
                    part.append(r)
            blob = io.BytesIO()
            np.savez_compressed(blob, **rec)
            atomic(arrays, blob.getvalue())
            write(dest, part)
        rows.extend(read(dest))
        if i % 10 == 0 or i >= 300:
            print(i, len(rows), flush=True)
    for item in rows:
        if item["reason"] == "zero_length":
            item["queries"] = 0
    write(OUT / (tag + ".csv"), rows)
    summary([x for x in rows if x["front"] != "endpoint"])


if __name__ == "__main__":
    for split in sys.argv[1:]:
        if split == "freeze":
            freeze()
        else:
            run(split)
