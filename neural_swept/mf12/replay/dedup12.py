"""D4 and exact rectangular subimage checks against legacy MovingAI archives."""
from pathlib import Path
import io
from zipfile import ZipFile
import numpy as np
from fresh12 import SPEC, SPEC_FILE, DATA
from maps2 import fingerprint, canonical
from protocol import write, dump, sha, raw

ROOT = DATA / SPEC["split"]


def source(kind):
    path = DATA / "raw" / f"wc3maps512-{kind}.zip"
    if sha(path) != SPEC[kind + "_archive_sha256"]:
        raise ValueError(path)
    return path


def grid(z, n):
    rows = z.read(n).splitlines()
    if rows[0].strip() != b"type octile" or rows[3].strip() != b"map":
        raise ValueError(n)
    h, w = [int(x.split()[1]) for x in rows[1:3]]
    a = np.frombuffer(b"".join(rows[4:]), np.uint8).reshape(h, w)
    return np.ascontiguousarray(~np.isin(a[::-1], [46, 71, 83]))


def crop(a, mask):
    y = np.flatnonzero(mask.any(axis=1))
    x = np.flatnonzero(mask.any(axis=0))
    return a[y[0]:y[-1]+1, x[0]:x[-1]+1] if len(x) else a


def contains(a, b):
    """Exact contiguous subarray match. Mixed anchor line discards blank regions."""
    h, w = b.shape
    H, W = a.shape
    if h > H or w > W:
        return False
    if a.shape == b.shape:
        return np.array_equal(a, b)
    row = int(np.argmax(np.count_nonzero(b[:, 1:] != b[:, :-1], axis=1)))
    needle = b[row].tobytes()
    hay = a[row:H-h+row+1].tobytes()
    pos = hay.find(needle)
    while pos >= 0:
        y, x = divmod(pos, W)
        if x + w <= W and np.array_equal(a[y:y+h, x:x+w], b):
            return True
        pos = hay.find(needle, pos+1)
    return False


def relation(a, b):
    if a.shape == b.shape and np.array_equal(a, b):
        return "same"
    if not a.any() or a.all() or not b.any() or b.all():
        return "uniform"
    for i in range(4):
        x = np.rot90(a, i)
        for v in (x, x[::-1]):
            if contains(v, b) or contains(b, v):
                return "D4" if v.shape == b.shape else "crop"
    return "distinct"


def archive_maps():
    history = [raw / f"{x}-map.zip" for x in ("room", "maze", "random", "street")]
    history.append(Path("results/mf11/raw/maps2/mapf-map.zip"))
    for path in history:
        with ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if name.endswith(".map"):
                    yield name, grid(z, name)


def trimmed(a):
    return {canonical(crop(a, mask)) for mask in (a, ~a)}


def check():
    with ZipFile(source("map")) as z:
        chosen = sorted(x for x in z.namelist() if x.endswith(".map"))[:6]
        if chosen != SPEC["files"]:
            raise ValueError("selection drift")
        selected = {n: grid(z, n) for n in chosen}
    records = []
    edges = {k: trimmed(v) for k, v in selected.items()}

    def compare(name, b, group, items):
        code = fingerprint(b)
        key = trimmed(b)
        for new, a in items:
            state = "border_crop" if key & edges[new] else relation(a, b)
            records.append(dict(candidate=new, against=name, group=group, state=state,
                                reference_sha=code, height=b.shape[0], width=b.shape[1]))
    n = 0
    for name, b in archive_maps():
        compare(name, b, "old", selected.items())
        n += 1
    if n != 293:
        raise ValueError(n)
    for i, (name, b) in enumerate(selected.items()):
        compare(name, b, "new", list(selected.items())[:i])
    write(ROOT / "dedup.csv", records)
    failed = [r for r in records if r["state"] not in ("distinct", "uniform")]
    if failed:
        raise ValueError(failed)
    dump(ROOT / "distinct.json", dict(config=sha(SPEC_FILE), checked=n,
         pairs=len(records), evidence=sha(ROOT / "dedup.csv"),
         grids={k: fingerprint(v) for k, v in selected.items()}))
    print("legacy files", n, "comparisons", len(records), "rejected", len(failed))


if __name__ == "__main__":
    a = np.random.default_rng(120114).random((31, 43)) < .27
    assert relation(a, a) == "same" and relation(a, np.rot90(a)) == "D4"
    assert relation(a, a[4:11, 12:24][::-1]) == "crop"
    assert relation(a[-9:, -12:].T, a) == "crop"
    assert relation(a, ~a) == "distinct"
    check()
