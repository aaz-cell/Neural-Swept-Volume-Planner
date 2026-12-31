"""Read MF11 tables & plans ZIPs using only the standard library.

This is a transport and relational consistency check, not a geometric oracle.
Use evidence11.py with the original maps to independently check the primary
benchmark. Never execute code read out of these ZIPs or load a Python pickle.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import struct
import zipfile

ROOT = "results/mf11/"
TOL = 0.09


def require(ok, *message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def archive_digest(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for piece in iter(lambda: f.read(4 << 20), b""):
            h.update(piece)
    return h.hexdigest()


class Bundle:
    def __init__(self, file, kind):
        self.file = file
        require(file.is_file(), file)
        h = file.with_suffix(".sha256").read_text().strip().split()
        require(len(h) == 2 and h[1] == file.name, "bundle name", file)
        require(h[0] == archive_digest(file), "bundle digest", file)
        self.digest = h[0]
        self.z = zipfile.ZipFile(file)
        m = "CHECKSUMS-" + kind + ".json"
        cfg = json.loads(self.z.read(m))
        require(cfg["scope"] == kind and cfg["format"] == 1, "unexpected scope")
        self.base = cfg["base"]
        self.files = cfg["entries"]
        names = self.z.namelist()
        require(
            len(names) == len(set(names)) and set(names) == set(self.files) | {m},
            "duplicate or missing members",
        )
        for path in self.files:
            require(
                path.startswith(ROOT)
                and "\\" not in path
                and ".." not in PurePosixPath(path).parts,
                "bad path",
                path,
            )

    def get(self, path):
        key = ROOT + path
        data = self.z.read(key)
        require(sha(data) == self.files[key], "transport", key)
        return data

    def rows(self, path, expected=None):
        raw = self.get(path)
        if expected is not None:
            require(sha(raw) == expected, path, "book digest")
        return csv.DictReader(io.StringIO(raw.decode("utf8"), newline=""))

    def close(self):
        self.z.close()


@lru_cache(maxsize=4096)
def header(data):
    require(0 < len(data) <= 4096, "unexpected array header length")
    desc = ast.literal_eval(data.decode("ascii"))
    require(
        isinstance(desc, dict) and set(desc) == {"descr", "fortran_order", "shape"},
        "array fields",
    )
    require(
        desc["descr"] == "<f8" and desc["fortran_order"] is False,
        "expected little-endian, C-order, binary64",
    )
    shape = desc["shape"]
    require(
        isinstance(shape, tuple)
        and len(shape) in (1, 3)
        and all(type(v) is int and v > 0 for v in shape),
        "array dimensions",
    )
    return shape


def read_array(buf, shape, timing):
    require(buf[:8] == b"\x93NUMPY\x01\x00" and len(buf) >= 10, "NPY version")
    p = 10 + int.from_bytes(buf[8:10], "little")
    require(
        header(buf[10:p]) == shape and p + math.prod(shape) * 8 == len(buf),
        "shape or size",
        shape,
    )
    raw = buf[p:]
    for (v,) in struct.iter_unpack("<d", raw):
        if not math.isfinite(v) or (timing and v <= 0):
            raise ValueError("non-finite coefficient or non-positive segment time")
    return raw


def check_npz(buf, receipts):
    with zipfile.ZipFile(io.BytesIO(buf)) as z:
        expect = {r["record"] + s for r in receipts for s in ("_c.npy", "_t.npy")}
        require(
            len(z.namelist()) == len(expect) == 2 * len(receipts)
            and set(z.namelist()) == expect,
            "archive membership",
        )
        for r in receipts:
            n, key = int(r["segments"]), r["record"]
            require(0 < n <= 100000, key, "segment count")
            c = read_array(z.read(key + "_c.npy"), (n, 6, 3), False)
            t = read_array(z.read(key + "_t.npy"), (n,), True)
            require(sha(c + t) == r["coef_sha"], "coefficient bytes", key)


def check_gate(raw, cert, cap, signature):
    for field in (
        "archive",
        "record",
        "coef_sha",
        "uid",
        "method",
        "dataset",
        "name",
        "map",
    ):
        require(raw[field] == cert[field] and bool(raw[field]), field, raw["uid"])
    ms = float(raw["ms"])
    audit = float(raw["audit_ms"] or 0)
    in_clock = (
        raw["method"].startswith("triple_") and 0 < float(raw["third_inside"]) <= ms
    )
    require(
        math.isfinite(ms)
        and 0 <= ms <= cap
        and math.isfinite(audit)
        and (audit > 0 or in_clock),
        "timer",
        raw["uid"],
    )
    require(
        raw["reason"] == "ok"
        and not int(raw.get("wrong") or 0)
        and float(raw.get("over") or 0) == 0,
        "status",
        raw["uid"],
    )
    for field in ("lower", "area_lower"):
        if field == "lower" or raw.get(field):
            require(
                math.isfinite(float(raw[field])) and float(raw[field]) >= TOL,
                "threshold",
                raw["uid"],
            )
    require(
        raw.get("integer_code", "") in ("", "1")
        and raw.get("replay_code", "") in ("", "ok"),
        "sweep",
        raw["uid"],
    )
    require(
        cert["code"] == "1" and cert["status"] == "ok" and cert["checker"] == signature,
        "receipt",
    )
    require(0 <= int(cert["join_units"]) <= 1e-7 * 2**40, "PVA")
    for field in ("grid_sha", "body_sha", "archive_sha", "coef_sha"):
        require(re.fullmatch("[0-9a-f]{64}", cert[field]), "digest", field)


def verify_trial(tables, plans, archives, tag, spec, signature, unique):
    p = tag + "/paired.json"
    cap = (
        float(json.loads(tables.get(p))["cap"])
        if ROOT + p in tables.files
        else math.inf
    )
    if not math.isfinite(cap) and ROOT + p in tables.files:
        raise ValueError(("invalid deadline", tag))
    keys, accepted, rejected = set(), {}, 0
    by_method = defaultdict(set)
    for r in tables.rows(tag + ".csv", spec["sha"]):
        m, u = r["method"], r["uid"]
        require(
            (m, u) not in keys and r["success"] in ("0", "1"),
            "duplicate or invalid label",
            m,
            u,
        )
        keys.add((m, u))
        by_method[m].add(u)
        if r["success"] == "1":
            accepted[m, u] = r
        else:
            require(
                not r.get("record") and not r.get("coef_sha"),
                "failed row has trajectory",
                m,
                u,
            )
            rejected += bool(int(r.get("wrong") or 0))
    group = next(iter(by_method.values()))
    require(
        len(group) == int(spec["raw"]) and all(g == group for g in by_method.values()),
        "paired population",
    )
    require(
        len(keys) == int(spec["rows"]) and len(by_method) == int(spec["methods"]),
        "population sizes",
    )
    require(rejected == int(spec["rejections_flagged"]), "flagged rejections")
    records = defaultdict(list)
    total = len(accepted)
    for c in tables.rows("dyadic_axial/" + tag + ".csv", spec["proof_sha"]):
        require(c["tag"] == tag, "foreign trial receipt")
        a = accepted.pop((c["method"], c["uid"]))
        check_gate(a, c, cap, signature)
        unique.add((c["grid_sha"], c["body_sha"], c["coef_sha"]))
        records[c["archive"]].append(c)
    require(not accepted and total == int(spec["archived"]), "missing receipt")
    require(
        len(records) == int(spec["archives"]) and int(spec["arrays_verified"]) == 1,
        "archive count",
    )
    empty = 0
    for path in sorted(archives):
        data = plans.get(path)
        entries = records.pop(path.split("/")[-1], [])
        if entries:
            expected = sha(data)
            require(
                all(r["archive_sha"] == expected for r in entries),
                "archive digest",
                path,
            )
        else:
            empty += 1
        check_npz(data, entries)
    require(not records, "absent archive", tag)
    return dict(
        rows=len(keys),
        checks=total,
        rejected_flags=rejected,
        empty_archives=empty,
        files=len(archives),
    )


def review(tables, plans):
    require(tables.base == plans.base, "version mismatch")
    book = json.loads(tables.get("tables/book.json"))
    rows = list(tables.rows("tables/book.csv"))
    groups = defaultdict(list)
    for name in plans.files:
        rel = name[len(ROOT) :]
        if re.fullmatch(r"[\w.-]+/accepted_\d+\.npz", rel):
            groups[rel.split("/")[0]].append(rel)
    require(
        len(rows) == len(groups) == book["proofs"]
        and {v["tag"] for v in rows} == set(groups),
        "stage set",
    )
    totals, unique = Counter(), set()
    for i, row in enumerate(rows, 1):
        tag = row["tag"]
        try:
            counts = verify_trial(
                tables, plans, groups[tag], tag, row, book["axial11"], unique
            )
        except Exception as exc:
            raise RuntimeError(f"trial failed {tag}") from exc
        totals.update(counts)
        if i % 25 == 0:
            print(f"{i}/{len(rows)} checked", flush=True)
    totals["proofs"] = len(rows)
    totals["distinct_grid_body_trajectory"] = len(unique)
    for k in (
        "proofs",
        "rows",
        "checks",
        "rejected_flags",
        "distinct_grid_body_trajectory",
    ):
        require(totals[k] == book[k], "book mismatch", k)
    return dict(**totals, base=tables.base, tables=tables.digest, plans=plans.digest)


def selftest():
    # Small in-memory counterexamples. The checked table files remain untouched.
    def npy(data, shape):
        meta = repr(dict(descr="<f8", fortran_order=False, shape=shape)).encode()
        return b"\x93NUMPY\x01\x00" + len(meta).to_bytes(2, "little") + meta + data

    coeff = bytes(18 * 8)
    time = struct.pack("<d", 1.0)

    def make(t=time, c=coeff):
        fp = io.BytesIO()
        with zipfile.ZipFile(fp, "w") as z:
            z.writestr("x_c.npy", npy(c, (1, 6, 3)))
            z.writestr("x_t.npy", npy(t, (1,)))
        return fp.getvalue()

    r = dict(record="x", segments=1, coef_sha=sha(coeff + time))
    check_npz(make(), [r])
    for raw, entries in [
        (make(), []),
        (make(), [r, r]),
        (make(), [dict(r, segments=2)]),
        (make(), [dict(r, coef_sha="0" * 64)]),
        (make(bytes(8)), [dict(r, coef_sha=sha(coeff + bytes(8)))]),
        (make(c=struct.pack("<d", math.nan) + coeff[8:]), [r]),
    ]:
        try:
            check_npz(raw, entries)
        except ValueError:
            continue
        raise AssertionError("corrupt trajectory passed")
    # The acceptance table, certificate, archive identity and real timer
    # are different evidence sources. Inject one error per check.
    key = dict(
        uid="unit",
        method="A",
        dataset="sim",
        name="body",
        map="m",
        record="x",
        archive="accepted_1.npz",
        coef_sha=r["coef_sha"],
    )
    ok = dict(
        key,
        reason="ok",
        ms="35",
        audit_ms="1",
        lower="0.090",
        integer_code="1",
        replay_code="ok",
    )
    cert = dict(
        key,
        checker="bound",
        status="ok",
        code="1",
        join_units="0",
        archive_sha=sha(make()),
        grid_sha=sha(b"grid"),
        body_sha=sha(b"body"),
    )
    check_gate(ok, cert, 35, "bound")
    defects = [
        ("ms", "35.000001"),
        ("lower", "0.08999999999"),
        ("area_lower", "0.08"),
        ("over", "1"),
        ("audit_ms", "0"),
        ("integer_code", "0"),
        ("wrong", "1"),
        ("reason", "timeout"),
        ("replay_code", "unresolved"),
        ("lower", "NaN"),
    ]
    holes = [
        ("method", "B"),
        ("map", "elsewhere"),
        ("status", "unknown"),
        ("code", "2"),
        ("join_units", "200000"),
        ("checker", "other"),
    ]
    for raw, receipt in [(dict(ok, **{k: v}), cert) for k, v in defects] + [
        (ok, dict(cert, **{k: v})) for k, v in holes
    ]:
        try:
            check_gate(raw, receipt, 35, "bound")
        except ValueError:
            continue
        raise AssertionError("invalid status or audit binding passed")
    return len(defects) + len(holes)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--release", type=Path, default=Path("results/mf11-release"))
    cli.add_argument("--test", action="store_true")
    arg = cli.parse_args()
    cases = selftest()
    if arg.test:
        print(
            f"accepted exact thresholds, rejected 6 corrupt arrays and {cases} invalid status or certificate records"
        )
    else:
        a = Bundle(arg.release / "mf11-tables.zip", "tables")
        b = Bundle(arg.release / "mf11-plans.zip", "plans")
        try:
            print(json.dumps(review(a, b), sort_keys=True))
        finally:
            b.close()
            a.close()
