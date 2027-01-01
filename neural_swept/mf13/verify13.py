"""Read and verify every completed bench13 archive, deduplicating only offline.

Usage: source neural_swept/mf13/env.sh
       "$P" neural_swept/mf13/verify13.py results/mf13/runs/first/<hash> ...
"""
import csv
import hashlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import shapely

from audit13 import quality
import audit13
import inputs13
from inputs13 import batches, load, manifest, BASE
from protocol import atomic, sha


OUT = Path('results/mf13')
# Physical cores disjoint from benchmark workers on the original 2x32-core machine.
PREFERRED = [*range(12), *range(32, 40), *range(52, 64)]
FIELDS = ('split', 'uid', 'initial_sha', 'coef_sha')


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def check(condition, context):
    if not condition:
        raise ValueError(context)


def init(q):
    os.sched_setaffinity(0, [q.get()])


def certify(row, batch, g, sc, c, t, cache, root):
    ident = {k: row[k] for k in FIELDS}
    key = digest(encode([ident, row["body_sha"], batch["sha"]]))
    entry = cache / key[:2] / (key + ".json")
    if entry.exists():
        blob = json.loads(entry.read_bytes())
        rec = blob["record"]
        check(digest(encode([key, rec])) == blob["hash"]
              and all(rec[k] == ident[k] for k in FIELDS)
              and rec["recheck_ok"] == 1, entry)
        return rec
    rec = {**ident, **quality(g, sc, c, t)}
    if not rec["recheck_ok"]:
        path = root / f"review_{key}.alert"
        atomic(path, encode(dict(source=row, recheck=rec)))
        raise RuntimeError(("independent archive review failed", str(path)))
    atomic(entry, encode(dict(record=rec, hash=digest(encode([key, rec])))))
    return rec


def replay(job):
    root, split, batch, offset, cache, cfg = job
    g, items = load(split, batch)
    expected = {i: pair for i, pair in enumerate(items)
                if offset <= i < offset + 5}
    proofs = {}
    total = passed = 0
    fingerprint = hashlib.sha256()
    for cap in cfg['cap_ms']:
        for rep in range(cfg['rounds']):
            name = root / split / str(cap) / str(rep) / f"{batch['key']}_{offset}"
            log, archive = name.with_suffix('.json'), name.with_suffix('.npz')
            buf = log.read_bytes()
            raw = archive.read_bytes()
            fingerprint.update(encode([str(log.relative_to(root)), digest(buf), digest(raw)]))
            todo = {(slot, method) for slot in expected for method in cfg['methods']}
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                checked = set()
                for row in json.loads(buf):
                    slot, method = row['slot'], row['method']
                    todo.remove((slot, method))
                    m, sc = expected[slot]
                    check(row['uid'] == m["uid"] and row['split'] == split
                          and row["shape"] == sc[0] and row['initial_sha'] == m['curve_sha']
                          and row['body_sha'] == m['body_sha'] and row['batch'] == batch['key']
                          and row['map'] == str(m['map']) and row['dataset'] == m['dataset']
                          and row['budget'] == cap and row["repeat"] == rep
                          and row['archive'] == str(archive.relative_to(root))
                          and not row['wrong'] and row['success'] == row['online_ok']
                          and np.isfinite(row["ms"]) and row["ms"] >= 0, (log, m["uid"], method))
                    total += 1
                    if not row['success']:
                        check(not row.get('coef_sha'), (log, m["uid"], method))
                        continue
                    passed += 1
                    check(row['ms'] <= cap and row["over"] == 0 and row["integer_code"] == 1
                          and row["lower"] >= .09 and row["area_lower"] >= .09
                          and all(row[k] == "ok"
                                  for k in ("veto_code", "replay_code", "extra_why")),
                          ("invalid acceptance", log, m["uid"], method))
                    h = row["coef_sha"]
                    key = (row['uid'], h)
                    if h not in checked or key not in proofs:
                        c, t = z[h + '_c'], z[h + '_t']
                        check(t.dtype == c.dtype == np.float64 and c.shape == (len(t), 6, 3)
                              and t.ndim == 1 and digest(c.tobytes() + t.tobytes()) == h,
                              ("bad output hash or layout", archive, h))
                        checked.add(h)
                    if key not in proofs:
                        proofs[key] = certify(row, batch, g, sc, c, t, cache, root)
                check(not todo and set(z.files) == {h + suffix for h in checked
                                                    for suffix in ("_c", "_t")},
                      ("missing, duplicated or extra records", log, todo))
    return total, passed, fingerprint.hexdigest(), list(proofs.values())


def verify(root):
    start = perf_counter()
    check((root / 'complete').read_bytes() == b'ok\n', ("run incomplete", root))
    stamp = sha(root / 'protocol.json')
    check(root.name == stamp[:16] and
          (root / 'protocol.sha256').read_text().split()[0] == stamp, root)
    cfg = json.loads((root / 'protocol.json').read_bytes())
    for file, value in cfg["sources"].items():
        check(sha(root / 'source' / file) == value, file)
    check(cfg["freeze"] == sha(OUT / 'freeze/assets.json')
          and cfg['history'] == sha(BASE / 'results/mf11/tables/task_index.csv'),
          "baseline or task table mismatch")
    versions = dict(audit=sha(audit13.__file__), inputs=sha(inputs13.__file__),
                    verifier=sha(__file__), baseline=cfg["freeze"],
                    numpy=np.__version__, shapely=shapely.__version__,
                    geos=shapely.geos_version_string)
    allowed = os.sched_getaffinity(0)
    cpus = [i for i in PREFERRED if i in allowed] or sorted(allowed)[:32]
    print(root, "offline replay CPUs", cpus, flush=True)
    jobs = []
    for split, input_sha in cfg["inputs"].items():
        check(sha(manifest(split)) == input_sha, split)
        if split == 'pilot' and not (root / split).exists():
            continue
        cache = OUT / "audit_cache" / digest(encode([versions, input_sha]))
        jobs += [(root, split, b, j, cache, cfg)
                 for b in batches(split) for j in range(0, len(b["tasks"]), 5)]
    check(bool(jobs), root)
    queue = mp.Queue()
    for cpu in cpus:
        queue.put(cpu)
    total = passed = 0
    proofs, hashes = [], []
    with mp.get_context("fork").Pool(len(cpus), initializer=init, initargs=(queue,)) as pool:
        for i, (n, s, h, result) in enumerate(pool.imap_unordered(replay, jobs), 1):
            total += n
            passed += s
            proofs.extend(result)
            hashes.append(h)
            if i % 500 == 0:
                print(i, "/", len(jobs), "shards", total, "records", passed, "passes", flush=True)
    proofs.sort(key=lambda r: tuple(r[k] for k in FIELDS))
    check(len({tuple(r[k] for k in FIELDS) for r in proofs}) == len(proofs), root)
    buf = io.StringIO()
    fields = [*FIELDS, *sorted(set().union(*(r.keys() for r in proofs)) - set(FIELDS))]
    writer = csv.DictWriter(buf, fields)
    writer.writeheader()
    writer.writerows(proofs)
    raw = buf.getvalue().encode()
    seal = dict(protocol=stamp, versions=versions, coverage_sha=digest(encode(sorted(hashes))),
                shards=len(jobs), attempts=total, passed=passed, distinct=len(proofs),
                quality_sha=digest(raw))
    outputs = [(root / "quality.csv", raw), (root / "quality.lock.json", encode(seal))]
    for path, blob in outputs:
        check(not path.exists() or path.read_bytes() == blob, ("prior output mismatch", path))
    for path, blob in outputs:
        if not path.exists():
            atomic(path, blob)
    print("verified", root, total, "records", passed, "passes", len(proofs),
          "distinct", round(perf_counter()-start, 3), "s", seal["quality_sha"], flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: verify13.py <completed-run-directory> [...]")
    for run in sys.argv[1:]:
        verify(Path(run))
