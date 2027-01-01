"""Build WC3 holdout. No candidate solver, controller or measured outcome is used."""
import hashlib
import io
from collections import Counter
from zipfile import ZipFile
import json
import numpy as np
from scipy.ndimage import distance_transform_edt

from fresh12 import SPEC, SPEC_FILE, DATA, batches, load
from dedup12 import grid, source, ROOT, fingerprint
from external12 import register
from replay12 import coeff, partition
from protocol import old, Grid, write, dump, sha, atomic
from block import joints
from solid11 import Solid


def generate():
    register("maps2")
    distinct = json.loads((ROOT / "distinct.json").read_text())
    if distinct["config"] != sha(SPEC_FILE) or distinct["evidence"] != sha(ROOT / "dedup.csv"):
        raise ValueError("dedup evidence mismatch")
    rows = []
    manifest = []
    with ZipFile(source("map")) as maps, ZipFile(source("scen")) as scenarios:
        for k, file in enumerate(SPEC["files"]):
            a = grid(maps, file)
            if fingerprint(a) != distinct["grids"][file]:
                raise ValueError("image mismatch")
            g = Grid(a, SPEC["metres_per_cell"]).setup()
            g.front = np.ascontiguousarray(distance_transform_edt(~a)*g.r < .21, np.uint8)
            text = scenarios.read(file + ".scen").decode().splitlines()
            if text[0].strip() != "version 1":
                raise ValueError(file)
            samples = [s.split() for s in text[1:] if s.strip()]
            points = np.linspace(0, len(samples)-1, SPEC["rows_per_map"], dtype=int)
            z = dict(a=g.a, r=g.r, origin=g.origin, discs=g.discs)
            tasks = []
            for idx in map(int, points):
                v = samples[idx]
                if len(v) != 9 or v[1] != file or (int(v[3]), int(v[2])) != a.shape:
                    raise ValueError(v)
                x, y, u, w = map(int, v[4:8])
                src, dst = [len(a)-1-y, x], [len(a)-1-w, u]
                if (not np.array_equal(g.index(g.world(np.array([src, dst]))), [src, dst])
                        or min(src + dst) < 0 or np.any(np.array([src, dst]) >= a.shape)):
                    raise ValueError(v)
                for name in SPEC["names"]:
                    m, sc = old.prep(g, (idx, src, dst, float(v[8])), name)
                    m.pop("front_ms", None)
                    uid = f"wc3.{file}.{idx}.{name}"
                    m.update(uid=uid, map=file, dataset="wc3", scenario_row=idx, bucket=int(v[0]))
                    rows.append(m)
                    if (sc is None) != (m["front"] != "repair"):
                        raise ValueError(uid)
                    if sc is None:
                        continue
                    j = len(tasks)
                    _, q, t, cloud = sc
                    c = coeff(q, t)
                    ends = joints(c, t)
                    body = partition(name)[0]
                    tasks.append(dict(
                        uid=uid, name=name, dataset="wc3", map=file, slot=j, scenario_row=idx,
                        initial_code=int(Solid(body, g).check(c, t)[0]), n=len(t), seconds=float(t.sum()),
                        pva=np.stack([ends[1, 0], ends[0, -1]]).tolist(),
                        curve_sha=hashlib.sha256(c.tobytes()+t.tobytes()).hexdigest(),
                        body_sha=hashlib.sha256(body.tobytes()).hexdigest(),
                    ))
                    z.update({f"{j}_{s}": v for s, v in zip("qto", (q, t, cloud))})
            out = ROOT / f"map{k}.npz"
            blob = io.BytesIO()
            np.savez_compressed(blob, **z)
            if out.exists() and out.read_bytes() != blob.getvalue():
                raise ValueError("changed input " + file)
            if not out.exists():
                atomic(out, blob.getvalue())
            record = dict(key=k, sha=sha(out), tasks=tasks)
            manifest.append(record)
            _, checked = load(SPEC["split"], record)
            for m, (_, q, t, _) in checked:
                if hashlib.sha256(coeff(q, t).tobytes()+t.tobytes()).hexdigest() != m["curve_sha"]:
                    raise ValueError(m["uid"])
            print(k, file, Counter(r["front"] for r in rows if r["map"] == file))
    if len(set(r["uid"] for r in rows)) != len(rows) or len(rows) != 180:
        raise ValueError("invalid selection")
    write(ROOT / "raw_tasks.csv", rows)
    dump(ROOT / "manifest.json", manifest)
    lock = dict(config=sha(SPEC_FILE), manifest=sha(ROOT / "manifest.json"),
                dedup=sha(ROOT / "distinct.json"), tasks=sha(ROOT / "raw_tasks.csv"),
                counts=Counter(r["front"] for r in rows))
    prior = ROOT / "lock.json"
    if prior.exists() and json.loads(prior.read_text()) != lock:
        raise ValueError("changed manifest")
    dump(prior, lock)
    print(lock, len(batches("wc3")))


if __name__ == "__main__":
    generate()
