"""New endpoint pairs and footprints on the same two contributed scans."""

import json, sys
from pathlib import Path
from slam11 import real_map, uid, distance_transform_edt, shapes
from sealed11 import add_shape
from trial11 import startup
from protocol import *
from integer11 import audit_route, paired11
from stripe11 import more
from common11 import common
import traverse11
import flat11

spec = Path(__file__).with_suffix(".json")
SET = json.loads(spec.read_text())
folder = OUT / "transfer"


def new_file(key):
    return folder / f"{key}.pkl"


def endpoints(key, seed):
    g, prior = real_map(key)
    free = np.argwhere(distance_transform_edt(~g.a) * g.r > SET["nearest_pixel_m"])
    rng = np.random.default_rng(seed)

    def key_of(a, b):
        return tuple(sorted([tuple(a), tuple(b)]))

    keep = {key_of(a, b) for _, a, b, _ in prior}
    pairs = []
    for _ in range(50000):
        a, b = free[rng.choice(len(free), 2, replace=False)]
        dist = float(np.linalg.norm(a - b) * g.r)
        lower, upper = SET["length_m"]
        if lower <= dist <= upper and key_of(a, b) not in keep:
            keep.add(key_of(a, b))
            pairs.append((len(pairs), a, b, dist))
            if len(pairs) == SET["n"]:
                break
    assert len(pairs) == SET["n"]
    return g, pairs


def make(key, seed):
    shapes()
    add_shape()
    g, pairs = endpoints(key, seed)
    f = new_file(key)
    config = sha(spec)
    if f.exists():
        h, v = pickle.loads(f.read_bytes())
        assert h == config
        return v
    variants = []
    for name in SET["names"]:
        items = []
        for task in pairs:
            meta, sc = old.prep(g, task, name)
            meta.update(
                uid=uid(("rosplus", key, name, g.r), meta),
                map=key,
                resolution=g.r,
                dataset="rosplus",
            )
            items.append((meta, sc, task))
        variants.append(items)
    atomic(f, pickle.dumps((config, variants), protocol=5))
    return variants


def source(routes=False):
    shapes()
    add_shape()
    for index, key in enumerate(SET["scenes"]):
        g, pairs = endpoints(key, SET["seed"] + index)
        h, v = pickle.loads(new_file(key).read_bytes())
        assert h == sha(spec)
        for j, items in enumerate(v):
            assert len(pairs) == len(items)
            block = []
            for (m, sc, task), b in zip(items, pairs, strict=True):
                assert all(np.array_equal(x, y) for x, y in zip(task, b, strict=True))
                block.append((m, task if routes else sc))
            yield index * len(v) + j, g, block


def freeze():
    rows = []
    for index, key in enumerate(SET["scenes"]):
        for items in make(key, SET["seed"] + index):
            for m, sc, task in items:
                v = {k: x for k, x in m.items() if k != "front_ms"}
                v.update(config=sha(spec))
                if sc is not None:
                    v["sha256"] = hashlib.sha256(
                        b"".join(a.tobytes() for a in sc[1:])
                    ).hexdigest()
                rows.append(v)
            print(
                key,
                items[0][0]["name"],
                collections.Counter(m["front"] for m, sc, t in items),
                flush=True,
            )
    assert (
        len(rows)
        == len(set(x["uid"] for x in rows))
        == len(SET["scenes"]) * len(SET["names"]) * SET["n"]
    )
    write(folder / "manifest.csv", rows)
    print(
        "total",
        len(rows),
        collections.Counter(r["front"] for r in rows),
        sha(folder / "manifest.csv"),
    )


def measure(g, sc, name, key, cap):
    if key in BASES:
        return common(g, sc, name, key, cap)
    methods = {
        "regular": flat11.Fused,
        "retry": flat11.Retry,
        "sweep": flat11.Sweep,
        "detour": flat11.Wider,
    }
    return flat11.window(g, sc, name, "axial", cap, review=methods[key])


def run(routes):
    v = read(folder / "manifest.csv")
    assert all(r["config"] == sha(spec) for r in v)
    methods = SET["routes"] if routes else SET["methods"]
    kind = "route" if routes else "window"
    n = sum(r["front"] != "endpoint" if routes else r["front"] == "repair" for r in v)
    engine = traverse11.measure if routes else measure
    validate = audit_route if routes else more
    startup(methods)
    paired11.compare(
        "transfer_" + kind,
        "rosplus",
        routes,
        methods,
        SET[kind + "_cap"],
        SET["measurement_seed"] + int(routes),
        engine,
        validate,
        stamp=SET,
        source=lambda: source(routes),
        population=n,
    )


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if k == "freeze":
            freeze()
        elif k in ("window", "route"):
            run(k == "route")
        else:
            raise ValueError(k)
