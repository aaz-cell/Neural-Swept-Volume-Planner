"""Untuned, disjoint large bitmap transfer. No sampling based on route success."""

from sealed11 import previous, route, jobs, ZipFile, scene_hash, parallel, dump
from protocol import *
from scipy.ndimage import distance_transform_edt
import shapely as sh
import parity11
import wave11
import integer11
from paired11 import compare
from trial11 import startup

CONFIG = Path(__file__).with_suffix(".json")
SET = json.loads(CONFIG.read_text())
FOLDER = OUT / "city"


def register():
    name = SET["shapes"][1]
    body = np.array(SET[name])
    legacy.register(name, body)
    s = sh.Polygon(body)
    assert (
        s.is_valid
        and s.exterior.is_ccw
        and s.area < s.convex_hull.area
        and np.array_equal(partition(name)[0], body)
    )


def city(f):
    return f.split("_")[0]


def names():
    d = SET["dataset"]
    used = {
        j[1]
        for sample in (
            old.spec(),
            jobs("confirm"),
            route.outline_jobs(),
            route.heldout(),
            previous.public_jobs(),
        )
        for j in sample
        if j[0] == d
    }
    with ZipFile(raw / (d + "-map.zip")) as z:
        fs = sorted(f for f in z.namelist() if f.endswith(".map") and f not in used)
        assert len(fs) == SET["count"]
        prior = {f: hashlib.sha256(z.read(f)).hexdigest() for f in sorted(used)}
        later = {f: hashlib.sha256(z.read(f)).hexdigest() for f in fs}
    assert not set(prior.values()) & set(later.values())
    return prior, later


def grid(f):
    g, t = old.dataset(SET["dataset"], f)
    assert len(t) == 100 and g.r == SET["resolution"]
    g.setup()
    g.front = np.ascontiguousarray(distance_transform_edt(~g.a) * g.r < 0.21, np.uint8)
    return g, [t[i] for i in SET["indices"]]


def bitmap(g):
    return hashlib.sha256(
        np.array(g.a.shape, "<i8").tobytes() + g.a.tobytes()
    ).hexdigest()


def stamp(f):
    return FOLDER / "cache" / (f + ".pkl")


def compute(job):
    register()
    f, filehash = job
    target = stamp(f)
    if target.exists():
        obj = pickle.loads(target.read_bytes())
        assert obj[0] == sha(CONFIG) and obj[1] == filehash
        return obj[2]
    g, t = grid(f)
    points = []
    records = []
    for n in SET["shapes"]:
        for item in t:
            m, sc = old.prep(g, item, n)
            m.pop("front_ms", None)
            m.update(
                dataset=SET["dataset"],
                map=f,
                city=city(f),
                pixels=len(g.a),
                bitmap=bitmap(g),
                uid=f"street.{f}.{m['id']}.{n}",
                name=n,
            )
            assert (m["front"] == "repair") == (sc is not None)
            if sc is not None:
                m["scene_sha"] = scene_hash(sc)
            records.append(m)
            points.append((sc, item))
    atomic(target, pickle.dumps((sha(CONFIG), filehash, records, points), protocol=5))
    return records


def fingerprint():
    return {
        str(p.name): sha(p)
        for p in (
            CONFIG,
            FOLDER / "tasks.csv",
            FOLDER / "files.json",
            raw / "street-map.zip",
            raw / "street-scen.zip",
        )
    }


def freeze():
    register()
    prior, later = names()
    h = {f: bitmap(old.dataset("street", f)[0]) for f in prior}
    batches = parallel(compute, list(later.items()))
    rows = [r for b in batches for r in b]
    assert (
        len(rows)
        == len(set(v["uid"] for v in rows))
        == len(SET["indices"]) * len(SET["shapes"]) * SET["count"]
    )
    w = {r["map"]: r["bitmap"] for r in rows}
    assert len(set(w.values())) == len(later) and not set(h.values()) & set(w.values())
    if not (FOLDER / "lock.json").exists():
        dump(
            FOLDER / "files.json",
            dict(excluded=prior, remaining=later, previous=h, used=w),
        )
        write(FOLDER / "tasks.csv", rows)
        dump(FOLDER / "lock.json", fingerprint())
    assert json.loads((FOLDER / "lock.json").read_text()) == fingerprint()
    print(
        "locked",
        sha(FOLDER / "lock.json"),
        len(rows),
        len(w),
        len({city(k) for k in w}),
        collections.Counter(r["front"] for r in rows),
        flush=True,
    )


def stream(route=False):
    register()
    assert json.loads((FOLDER / "lock.json").read_text()) == fingerprint()
    check = {r["uid"]: r for r in read(FOLDER / "tasks.csv")}
    later = json.loads((FOLDER / "files.json").read_text())["remaining"]
    for j, f in enumerate(sorted(later)):
        g, tasks = grid(f)
        sig, h, meta, problems = pickle.loads(stamp(f).read_bytes())
        assert h == later[f] and sig == sha(CONFIG)
        rows = []
        for m, (s, t), t0 in zip(
            meta, problems, tasks * len(SET["shapes"]), strict=True
        ):
            r = check.pop(m["uid"])
            assert (
                t == t0
                and r["front"] == m["front"]
                and r["bitmap"] == bitmap(g)
                and int(r["id"]) == t[0]
            )
            if s is not None:
                assert r["scene_sha"] == scene_hash(s)
            rows.append((m, t if route else s))
        yield j, g, rows
    assert not check


def evaluate(g, sc, name, k, cap):
    if k == "axial":
        return integer11.window(g, sc, name, k, cap)
    return parity11.one(g, sc, k, cap)


def run(part):
    assert part in ("route", "window")
    isroute = part == "route"
    cap = SET[part]["cap"]
    methods = SET[part]["methods"]
    population = sum(
        (r["front"] != "endpoint" if isroute else r["front"] == "repair")
        for r in read(FOLDER / "tasks.csv")
    )
    register()
    startup(methods)
    compare(
        "city_" + part,
        "city",
        isroute,
        methods,
        cap,
        SET["seed"],
        wave11.evaluate if isroute else evaluate,
        integer11.audit_route if isroute else integer11.audit_window,
        stamp=SET,
        source=lambda: stream(isroute),
        population=population,
    )


def report(part):
    import paired_report11 as evidence

    tag = "city_" + part
    pairs = SET[part]["primary"]
    evidence.evidence(tag, [tag], pairs)
    rows = evidence.load([tag])
    for r in rows:
        r["pixels"] = r["map"].split("_")[-1].split(".")[0]
        r["map"] = city(r["map"])
    evidence.contrasts(rows, tag + "_cluster", pairs, False)
    write(
        OUT / "tables" / tag / "dimensions.csv",
        [
            dict(method=k, dimension=n, shape=b, **evidence.metrics11(rs))
            for (k, n, b), rs in group(rows, "method", "pixels", "name").items()
        ],
    )
    if part == "route":
        check = 0
        for rs in group(rows, "uid").values():
            two = [r for r in rs if r["method"] in ("heap", "bucket")]
            if not any(r["reason"] == "timeout" for r in two):
                assert len({(r["reason"], r.get("coef_sha")) for r in two}) == 1
                check += 1
        print("queue equality (both completed)", check)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if k == "freeze":
            freeze()
        elif k == "report":
            report("window")
            report("route")
        else:
            run(k)
