"""Archive the exact first blocked MF10 curves, before any MF11 correction."""

from pathlib import Path
import base64, gzip, hashlib, json, zlib
import numpy as np
from protocol import OUT, old, original, key, read, coeff, sha, atomic, HIST
from route11 import prepare, path10, fit10


def main():
    spec = json.loads(Path(__file__).with_name("start11.json").read_text())
    if sha(HIST / "front.csv") != spec["front_sha"]:
        raise ValueError("changed front table")
    table = OUT / "portable/mf10_front.csv"
    if table.is_file() and sha(table) != spec["front_sha"]:
        raise ValueError("history mismatch")
    if not table.is_file():
        atomic(table, (HIST / "front.csv").read_bytes())
    cases = {r["uid"]: r for r in read(OUT / "frozen.csv") if r["front"] != "endpoint"}
    packs = {}
    for job in old.spec():
        env = None
        for m, scene in original(job):
            uid = key(m)
            if uid not in cases:
                continue
            info = cases[uid]
            if scene is None:
                if info["front"] != "direct":
                    raise ValueError("missing repair")
                if env is None:
                    env, rows = prepare(job)
                    tasks = {int(r[0]): r for r in rows}
                pair = path10(env, tasks[int(info["id"])])
                q, t, c, _ = fit10(env, *pair)
            else:
                name, q, t, o = scene
                if (
                    info["init_sha"]
                    != hashlib.sha256(
                        name.encode() + q.tobytes() + t.tobytes() + o.tobytes()
                    ).hexdigest()
                ):
                    raise ValueError("original cache changed")
                c = coeff(q, t)
            if (
                c.shape != (len(t), 6, 3)
                or q.shape != (len(t) + 1, 3)
                or any(x.dtype != np.dtype("<f8") for x in (q, t, c))
            ):
                raise ValueError("not little-endian quintic")
            blob = q.tobytes() + t.tobytes() + c.tobytes()
            packs[uid] = base64.b64encode(zlib.compress(blob, 6)).decode()
    if len(packs) != 3295 or packs.keys() != cases.keys():
        raise ValueError("scope differs")
    group = dict(protocol=spec, source=sha(OUT / "frozen.csv"), initial=packs)
    raw = json.dumps(group, sort_keys=True, separators=(",", ":")).encode()
    p = OUT / "portable/capsule_start.json.gz"
    if p.exists() and gzip.decompress(p.read_bytes()) != raw:
        raise ValueError("existing export differs")
    if not p.exists():
        atomic(p, gzip.compress(raw, compresslevel=3, mtime=0))
    print(p, len(packs), p.stat().st_size, hashlib.sha256(raw).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
