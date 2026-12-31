"""Last confirmatory pair of tests. Keep every untouched Maze and Random file.

The methods, primary comparisons and footprints are immutable before any
outcome is read. Each block is resumable, keyed to the manifest.
"""

import terminal_data11 as previous
import bracket11 as route
from confirm11 import *
import certified11 as cert
from trial11 import startup, check_lock, scene_hash
from frozen_base import baseline
from ledger11 import replay
from threshold11 import threshold
from zipfile import ZipFile

SPEC = Path(__file__).with_name("final_holdout11.json")
SET = json.loads(SPEC.read_text())
ROOT = OUT / "sealed"


def add_shape():
    poly = np.asarray(SET["vertices"], float)
    legacy.register(SET["shape"], poly)
    s = sh.Polygon(poly)
    assert s.is_valid and s.exterior.is_ccw and s.area < s.convex_hull.area
    assert np.array_equal(partition(SET["shape"])[0], poly)


def fingerprints(file_names):
    return {
        f: hashlib.sha256(old.dataset(d, f)[0].a.tobytes()).hexdigest()
        for d, f in file_names
    }


def plan_files():
    prev = old.spec()
    used = {
        (j[0], j[1])
        for js in [
            prev,
            jobs("confirm"),
            route.outline_jobs(),
            route.heldout(),
            previous.public_jobs(),
        ]
        for j in js
        if j[0] in SET["source"]
    }
    now = []
    for d, expected in SET["source"].items():
        with ZipFile(raw / (d + "-map.zip")) as z:
            names = sorted(
                f for f in z.namelist() if f.endswith(".map") and (d, f) not in used
            )
        assert len(names) == expected, (d, names)
        now.extend((d, f) for f in names)
    before = fingerprints(sorted(used))
    after = fingerprints(now)
    assert len(set(after.values())) == len(now)
    assert not set(after.values()) & set(before.values())
    new = [[d, f, s, SET["metres_per_cell"]] for d, f in now for s in SET["footprints"]]
    return new, before, after


def generated(job):
    add_shape()
    return generate(job)


def state():
    names = [
        "final_holdout11.json",
        "experiments.json",
        "bracket11.json",
        "front11.hpp",
        "front11.py",
        "tiles11.cpp",
        "tiles11.py",
    ]
    code = {p: sha(SPEC.parent / p) for p in names}
    return dict(
        algorithm=code,
        manifest_sha=sha(ROOT / "tasks.csv"),
        maps_sha=sha(ROOT / "maps.json"),
    )


def freeze():
    add_shape()
    new, before, after = plan_files()
    print(len(before), len(after), len(new), flush=True)
    dump(ROOT / "maps.json", dict(prior=before, holdout=after, jobs=new))
    batches = parallel(generated, new, int(os.getenv("WORKERS", 6)))
    data = []
    for j, rows in zip(new, batches):
        assert len(rows) == 24
        for meta, sc in rows:
            row = {k: v for k, v in meta.items() if k != "front_ms"}
            if sc is not None:
                row["digest"] = scene_hash(sc)
            assert row["front"] != "repair" or sc is not None
            row["map_sha"] = after[j[1]]
            data.append(row)
    assert len(data) == len({r["uid"] for r in data}) == 3024
    dest = ROOT / "tasks.csv"
    if dest.exists():
        assert [x["uid"] for x in read(dest)] == [r["uid"] for r in data]
        assert [x.get("digest", "") for x in read(dest)] == [
            r.get("digest", "") for r in data
        ]
    else:
        write(dest, data)
    path = ROOT / "freeze.json"
    if path.exists():
        assert json.loads(path.read_text()) == state()
    else:
        dump(path, state())
    print(
        "frozen", sha(path), collections.Counter(x["front"] for x in data), flush=True
    )


def stream():
    add_shape()
    assert json.loads((ROOT / "freeze.json").read_text()) == state()
    data = {r["uid"]: r for r in read(ROOT / "tasks.csv")}
    jobs = json.loads((ROOT / "maps.json").read_text())
    for i, j in enumerate(jobs["jobs"]):
        g, ts = setup(j)
        assert hashlib.sha256(g.a.tobytes()).hexdigest() == jobs["holdout"][j[1]]
        items = generate(j)
        for (m, s), t in zip(items, ts):
            r = data[m["uid"]]
            assert r["front"] == m["front"] and int(r["id"]) == int(t[0])
            if s is not None:
                assert scene_hash(s) == r["digest"]
        yield i, g, list(zip(items, ts))


def window(g, s, method, budget):
    if method in BASES:
        r, c = baseline(g, s, method, cap=budget)
        return r, c, s[2]
    rec = {}
    r, c = cert.protect(g, s, method, budget, rec)
    return r, c, rec.get("durations")


def solve(part):
    check_lock()
    cfg = SET[part]
    budget = cfg["budget"]
    methods = cfg["methods"]
    cpu = startup(methods)
    tag = "sealed_" + part
    root = OUT / tag
    settings = dict(
        core=cpu, budget=budget, freeze=sha(ROOT / "freeze.json"), methods=methods
    )
    dest = root / "settings.json"
    if dest.exists():
        assert json.loads(dest.read_text()) == settings
    else:
        dump(dest, settings)
    rows = []
    warmed = False
    for i, g, entries in stream():
        path = root / f"job_{i}.csv"
        arrfile = root / f"accepted_{i}.npz"
        if not path.exists() or not arrfile.exists():
            out = []
            arrays = {}
            for (m, s), task in entries:
                if part == "window" and s is None:
                    continue
                if not warmed and s is not None:
                    for method in methods:
                        if part == "window":
                            window(g, s, method, budget)
                        else:
                            route.execute(g, task, m["name"], method, budget)
                    warmed = True
                order = np.random.default_rng(SET["seed"] + i * 100000 + int(m["id"]))
                for name in order.permutation(methods):
                    name = str(name)
                    c = t = None
                    if part == "window":
                        r, c, t = window(g, s, name, budget)
                    elif m["front"] == "endpoint":
                        r = dict(reason="endpoint", success=0)
                    else:
                        result = {}
                        r = route.execute(g, task, m["name"], name, budget, result)
                        c = result.get("c")
                        t = result.get("t")
                    assert bool(r["success"]) == (c is not None)
                    if c is not None:
                        assert r["ms"] <= budget and r["audit_ms"] > 0 and t is not None
                        if part == "window":
                            assert abs(t.sum() - s[2].sum()) < 1.0e-7
                        label = f"{name}_{m['id']}"
                        assert label + "_c" not in arrays
                        arrays[label + "_c"] = c
                        arrays[label + "_t"] = t
                        r.update(
                            record=label,
                            archive=arrfile.name,
                            coef_sha=hashlib.sha256(
                                c.tobytes() + t.tobytes()
                            ).hexdigest(),
                        )
                    r.update(
                        method=name,
                        **{k: m[k] for k in ("name", "uid", "map", "dataset", "front")},
                    )
                    out.append(r)
            buf = io.BytesIO()
            np.savez_compressed(buf, **arrays)
            atomic(arrfile, buf.getvalue())
            write(path, out)
        if path.stat().st_size > 2:
            rows += read(path)
        if i % 10 == 0:
            print(part, i, len(rows), flush=True)
    data = read(ROOT / "tasks.csv")
    eligible = {r["uid"] for r in data if part == "route" or r["front"] == "repair"}
    assert (
        len(rows)
        == len({(r["uid"], r["method"]) for r in rows})
        == len(eligible) * len(methods)
    )
    assert {r["uid"] for r in rows} == eligible
    write(OUT / (tag + ".csv"), rows)
    replay(tag)


def veto(part):
    # Evaluate a separately reconstructed occupancy grid on every trajectory.
    tag = "sealed_" + part
    directory = OUT / tag
    rows = read(OUT / (tag + ".csv"))
    byfile = group([r for r in rows if int(r["success"])], "archive")
    audits = []
    for i, g, entries in stream():
        file = f"accepted_{i}.npz"
        dest = directory / f"veto_{i}.csv"
        if not dest.exists():
            out = []
            with np.load(directory / file, allow_pickle=False) as values:
                for r in byfile[file,]:
                    c = values[r["record"] + "_c"]
                    t = values[r["record"] + "_t"]
                    assert (
                        hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
                        == r["coef_sha"]
                    )
                    tic = time.perf_counter()
                    status, lo, _, calls, _ = threshold(
                        g, partition(r["name"])[0], c, t
                    )
                    out.append(
                        dict(
                            uid=r["uid"],
                            method=r["method"],
                            status=status,
                            lo=lo,
                            calls=calls,
                            ms=(time.perf_counter() - tic) * 1.0e3,
                        )
                    )
            write(dest, out)
        if dest.stat().st_size > 2:
            audits += read(dest)
    write(ROOT / (part + "_replay.csv"), audits)
    assert {(r["uid"], r["method"]) for r in audits} == {
        (r["uid"], r["method"]) for r in rows if int(r["success"])
    }
    print(part, len(audits), collections.Counter(r["status"] for r in audits))
    assert all(r["status"] == "ok" and float(r["lo"]) >= SAFE for r in audits)


if __name__ == "__main__":
    for part in sys.argv[1:]:
        if part == "freeze":
            freeze()
        elif part.startswith("replay_"):
            pin()
            veto(part[7:])
        else:
            solve(part)
