"""Second transfer study. Uninspected archive members and a new nonconvex outline."""

from confirm11 import *
from trial11 import scene_hash
from predict11 import MODEL

NEW_NAME = "rail11"
BODY = np.array(
    [
        [-0.42, -0.26],
        [-0.08, -0.26],
        [-0.08, -0.15],
        [0.12, -0.15],
        [0.12, -0.33],
        [0.39, -0.33],
        [0.45, 0.20],
        [0.27, 0.31],
        [-0.42, 0.31],
    ]
)


def register():
    shapes()
    assert sh.Polygon(BODY).is_valid and sh.is_ccw(sh.LinearRing(BODY))
    legacy.register(NEW_NAME, BODY)


def outline_jobs():
    blocked = {j[1] for j in jobs("confirm")} | {j[1] for j in old.spec()}
    for d in ("room", "maze", "random", "street"):
        with ZipFile(raw / (d + "-map.zip")) as z:
            files = [
                f
                for f in sorted(z.namelist())
                if f.endswith(".map")
                and f not in blocked
                and (d != "street" or f.endswith("_256.map"))
            ]
        if d == "street":
            # All ten available cities have been seen in at least one earlier
            # benchmark. Hold out new files, from eight different city families.
            files = list({p.split("_")[0]: p for p in files}.values())
        selected = [files[i] for i in np.linspace(0, len(files) - 1, 8, dtype=int)]
        assert len(set(selected)) == 8
        for m in selected:
            for n in ["rect", NEW_NAME]:
                yield d, m, n, 1.0


def collection(job):
    register()
    return generate(job)


def frozen():
    register()
    path = OUT / "risk_data" / "challenge.csv"
    n = list(outline_jobs())
    data = parallel(collection, n, int(os.getenv("WORKERS", 4)))
    rows = []
    for job, parts in zip(n, data):
        for m, sc in parts:
            r = {k: v for k, v in m.items() if k != "front_ms"}
            if sc is not None:
                r.update(sha=scene_hash(sc))
            rows.append(r)
    assert len(rows) == 1536 and len({r["uid"] for r in rows}) == len(rows)
    write(path, rows)
    print("new input counts", collections.Counter(v["front"] for v in rows))
    files = [path, MODEL / "decision.json", *MODEL.glob("*_risk.npz")] + [
        OUT / "solids" / (k + ".csv") for k in ["train", "val", "holdout", "transfer"]
    ]
    files += [
        Path(__file__).with_name(x) for x in ["decide11.json", "cost_controls11.json"]
    ]
    keys = {str(p): sha(p) for p in files}
    p = path.parent / "challenge.json"
    if p.exists():
        assert json.loads(p.read_text())["hashes"] == keys
    dump(p, dict(hashes=keys, body=BODY.tolist(), jobs=n))
    print("frozen", sha(p))


if __name__ == "__main__":
    frozen()
