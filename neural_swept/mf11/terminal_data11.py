"""Frozen, disjoint procedural splits and new archive members. No timing labels here."""

import solid_data11 as ds
from bracket11 import heldout, outline_jobs, register, scene_hash
from confirm11 import *
from predict11 import MODEL

PARAM = Path(__file__).with_name("terminal11.json")
PREF = json.loads(PARAM.read_text())
ROOT = OUT / "late"


def set_seeds():
    for k in ("train", "validation", "test"):
        for s, seed, n in PREF[k]:
            assert s not in ds.SPLITS or ds.SPLITS[s] == seed
            ds.SPLITS[s] = seed
    assert len(set(ds.SPLITS.values())) == len(ds.SPLITS)


def generate_proc(k):
    set_seeds()
    rows = []
    for s, seed, n in PREF[k]:
        a = ds.collection(s, n)
        for m, sc in a:
            r = dict(m)
            if sc is not None:
                r["input_sha"] = scene_hash(sc)
            rows.append(r)
    print(k, len(rows), collections.Counter(r["front"] for r in rows), flush=True)
    p = ROOT / (k + ".csv")
    if p.exists():
        assert [r.get("input_sha", "") for r in rows] == [
            r["input_sha"] for r in read(p)
        ]
    else:
        write(p, rows)


def public_jobs():
    used = (
        {j[1] for j in old.spec()}
        | {j[1] for j in jobs("confirm")}
        | {j[1] for j in outline_jobs()}
        | {j[1] for j in heldout()}
    )
    conf = PREF["public"]
    for d in ("room", "maze", "random", "street"):
        with ZipFile(raw / (d + "-map.zip")) as z:
            files = [
                f
                for f in sorted(z.namelist())
                if f.endswith(".map")
                and f not in used
                and (d != "street" or f.endswith(conf["street_resolution_tag"]))
            ]
        selected = [
            files[i] for i in np.linspace(0, len(files) - 1, conf[d], dtype=int)
        ]
        assert len(set(selected)) == conf[d], (d, len(files))
        for f in selected:
            for n in conf["shapes"]:
                yield d, f, n, conf["resolution"]


def public_job(job):
    register()
    return generate(job)


def public_prepare():
    register()
    jobs0 = list(public_jobs())
    print("archive members", len(jobs0), flush=True)
    data = parallel(public_job, jobs0)
    rows = []
    for job, ls in zip(jobs0, data):
        assert len(ls) == PREF["public"]["tasks_each"]
        for m, sc in ls:
            r = {k: v for k, v in m.items() if k != "front_ms"}
            if sc is not None:
                r["input_sha"] = scene_hash(sc)
            rows.append(r)
    assert len(rows) == len({r["uid"] for r in rows}) == 2304
    p = ROOT / "public.csv"
    if p.exists():
        assert [r.get("input_sha", "") for r in rows] == [
            r["input_sha"] for r in read(p)
        ]
    else:
        write(p, rows)
    print(len(rows), collections.Counter(r["front"] for r in rows), flush=True)


def freeze():
    files = [ROOT / (k + ".csv") for k in ("train", "validation", "test", "public")]
    h = set()
    for p in files:
        u = {r["input_sha"] for r in read(p) if r["input_sha"]}
        assert not u & h, "identical problem in more than one split"
        h.update(u)
    files.extend(
        [
            PARAM,
            MODEL / "terminal.json",
            *[MODEL / f"sel{i}.npz" for i in PREF["seeds"]],
        ]
    )
    hashes = {str(f): sha(f) for f in files}
    p = ROOT / "lock.json"
    if p.exists():
        assert json.loads(p.read_text()) == hashes
    else:
        dump(p, hashes)
    print("lock", sha(p), flush=True)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if k == "public":
            public_prepare()
        elif k == "freeze":
            freeze()
        else:
            generate_proc(k)
