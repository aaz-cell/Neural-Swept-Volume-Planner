"""Paired BARN sensitivity study. These alternative scenes have no impact on MF10."""

import os, sys, time, hashlib, io, zipfile, gzip, json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from protocol import (
    raw,
    old,
    OUT,
    Grid,
    read,
    write,
    dump,
    key,
    atomic,
    sha,
    partition,
    original,
)
from verify_capsule11 import raster, validate, prove, require, digest
from interior11 import check_mask
from joint_trial11 import attempt, control, startup

CFG = Path(__file__).with_suffix(".json")
S = json.loads(CFG.read_text())
dest = OUT / "tables/primitive"
cache = OUT / "primitive"


def overlays(rawfile, i, task, record):
    name, q, t, o = task
    assert name == record["name"] == "jackal"
    assert np.array_equal(q[[0, -1]], np.array([record["start"], record["goal"]]))
    assert np.array_equal(t, record["times"])
    grid, coords = old.barn(i)
    mask = (
        np.load(
            io.BytesIO(rawfile.read(f"BARN_dataset/grid_files/grid_{i}.npy")),
            allow_pickle=False,
        )
        .astype(bool)
        .T
    )
    baseline = grid.a.copy()
    extra, _ = check_mask(mask, baseline[34:64])
    filled = baseline.copy()
    filled[34:64] = mask
    models = {}
    for mode in S["arms"]:
        a = (baseline if mode == "xml" else filled).copy()
        models[mode] = Grid(a, grid.r, grid.origin.copy(), mode != "square").setup()
    return models, int(extra.sum())


def validate_plan(geom, variant, claim, coeff):
    c, t = coeff
    buf = c.tobytes() + t.tobytes()
    alternative = (
        [bytearray(r) for r in variant.a.astype("u1")],
        *geom[1:4],
        variant.discs,
        geom[-1],
    )
    # All three use the same metric units, bounds, polynomial and endpoints.
    stats = prove(buf, claim, alternative)
    require(stats["status"] == "verified", "new geometry replay failed")
    inside = prove(buf, claim, geom) if geom != alternative else stats
    require(inside["status"] == "verified", "original cylinder replay failed")
    return digest(buf), stats["segments"]


def experiment(size):
    cpu = startup(["gate"])
    f = OUT / "portable/capsule_full.json.gz"
    content = gzip.decompress(f.read_bytes())
    doc = json.loads(content)
    design = json.loads((OUT / "tables/interior/inputs.json").read_text())
    if design["capsule"] != digest(content):
        raise ValueError("input bundle mismatch")
    validate(doc, raw, None)
    seeds = read(OUT / "frozen.csv")
    cohort = [r for r in seeds if r["dataset"] == "barn" and r["front"] == "repair"]
    if len(cohort) != S["n"]:
        raise ValueError("population")
    smoke = size == "smoke"
    if smoke:
        sub = {
            x["map"]
            for x in read(OUT / "tables/interior/maps.csv")
            if int(x["missing"])
        }
        cohort = [r for r in cohort if r["map"] not in sub][:3] + [
            r for r in cohort if r["map"] in sub
        ][:3]
        if len({r["uid"] for r in cohort}) != 6:
            raise ValueError("pilot cases")
    folder = cache / size
    frozen = folder / "inputs.json"
    cfg = dict(**design, script=sha(CFG), cohort=[r["uid"] for r in cohort], cpu=cpu)
    if frozen.is_file():
        if json.loads(frozen.read_text()) != cfg:
            raise ValueError("input changed")
    else:
        dump(frozen, cfg)
    rows = []
    warm = False
    with zipfile.ZipFile(raw / "BARN_dataset.zip") as z:
        for ix, r in enumerate(cohort):
            i = int(r["map"])
            u = r["uid"]
            (before,) = original(("barn", i, "jackal"))
            meta, sc = before
            if key(meta) != u:
                raise ValueError("map seed")
            name, q, t, o = sc
            identity = lambda: digest(
                name.encode() + q.tobytes() + t.tobytes() + o.tobytes()
            )
            if identity() != r["init_sha"]:
                raise ValueError("initial trajectory")
            claim = doc["tasks"][u]
            geom = raster(raw, claim["grid"], doc["grids"][claim["grid"]])
            models, erased = overlays(z, i, sc, claim)
            summary = folder / (str(i) + ".csv")
            arc = folder / f"accepted_{i}.npz"
            order = np.random.default_rng(S["seed"] + i).permutation(S["arms"]).tolist()
            if not summary.is_file():
                if not warm:
                    for mode in order:
                        stats, plan = attempt(
                            models[mode], sc, name, S["method"], S["cap"]
                        )
                        control(models[mode], sc, name, S["method"], stats, plan)
                    warm = True
                staged = []
                results = []
                arrays = {}
                for mode in order:
                    staged.append(
                        attempt(models[mode], sc, name, S["method"], S["cap"])
                    )
                for mode, (v, p) in zip(order, staged):
                    g = models[mode]
                    control(g, sc, name, S["method"], v, p)
                    if v["success"]:
                        if (
                            v["ms"] > S["cap"]
                            or p is None
                            or v.get("wrong")
                            or v.get("replay_code") != "ok"
                            or v.get("veto_code") != "ok"
                        ):
                            raise ValueError("unverified status")
                        arrays[mode + "_c"] = p.coefficients
                        arrays[mode + "_t"] = p.durations
                        v.update(
                            coef_sha=digest(
                                p.coefficients.tobytes() + p.durations.tobytes()
                            )
                        )
                    dist = float(g.distances(partition(name)[0], q[[0, -1]]).min())
                    results.append(
                        dict(
                            **{
                                **v,
                                "mode": mode,
                                "uid": u,
                                "removed": erased,
                                "map": i,
                                "min_endpoint": dist,
                                "endpoint_invalid": int(dist < 0.09),
                                "init_sha": identity(),
                            }
                        )
                    )
                if identity() != r["init_sha"]:
                    raise ValueError("mutated trajectory")
                buf = io.BytesIO()
                np.savez_compressed(buf, **arrays)
                atomic(arc, buf.getvalue())
                write(summary, results)
            saved = read(summary)
            if [x["mode"] for x in saved] != order:
                raise ValueError("wrong permutation")
            with np.load(arc, allow_pickle=False) as p:
                for x in saved:
                    mode = x["mode"]
                    assert x["init_sha"] == identity() and u == x["uid"]
                    if int(x["success"]):
                        beg = time.perf_counter()
                        sig, n = validate_plan(
                            geom, models[mode], claim, (p[mode + "_c"], p[mode + "_t"])
                        )
                        if x["coef_sha"] != sig:
                            raise ValueError("corrupt archive")
                        x.update(
                            disk_replay="verified",
                            alternate_replay="verified",
                            segments=n,
                            offline_ms=1000 * (time.perf_counter() - beg),
                        )
            rows.extend(saved)
            if ix % 50 == 0:
                print("checked", ix, "of", len(cohort), flush=True)
    if not smoke:
        write(dest / "trial.csv", rows)
    report(rows, smoke)


def report(rows, smoke):
    accounts = []
    contrasts = []
    pop = {r["uid"] for r in rows}
    for scope, tasks in [
        ("all", sorted(pop)),
        ("missing", sorted({r["uid"] for r in rows if int(r["removed"])})),
    ]:
        labels = {}
        for mode in S["arms"]:
            items = {v["uid"]: v for v in rows if v["mode"] == mode}
            if set(items) != pop:
                raise ValueError(("missing", mode))
            a = [items[u] for u in tasks]
            labels[mode] = a
            n = len(a)
            if not n:
                continue
            ms = np.array([float(v["ms"]) for v in a])
            ok = [v for v in a if int(v["success"])]
            orig = [v for v in ok if v["disk_replay"] == "verified"]
            assert len(orig) == len(ok)
            p = dict(
                scope=scope,
                mode=mode,
                n=n,
                passed=len(ok),
                fixed=sum(int(r["endpoint_invalid"]) for r in a),
                timeout=sum(v["reason"] == "timeout" for v in a),
                replayed=len(orig),
                mean=ms.mean(),
                p95=np.quantile(ms, 0.95),
                mean_archive=np.mean([float(v.get("audit_ms") or 0) for v in a]),
                mean_checks=np.mean([float(v.get("offline_ms") or 0) for v in a]),
            )
            accounts.append(p)
            print(scope, mode, len(ok), n, p["mean"], p["p95"], flush=True)
        for mode in S["arms"][1:]:
            u, v = labels[mode], labels["xml"]
            if not u:
                continue
            diff = np.array(
                [int(x["success"]) - int(y["success"]) for x, y in zip(u, v)]
            )
            win, loss = (int(np.sum(diff == z)) for z in (1, -1))
            joint = [
                (x, y) for x, y in zip(u, v) if int(x["success"]) * int(y["success"])
            ]
            identical = sum(x["coef_sha"] == y["coef_sha"] for x, y in joint)
            rng = np.random.default_rng(S["seed"])
            # One first repair window per map.
            lo, hi = np.quantile(
                rng.choice(diff, (S["bootstrap"], len(diff))).mean(axis=1),
                [0.025, 0.975],
            )
            p = binomtest(win, win + loss).pvalue if win + loss else 1.0
            contrasts.append(
                dict(
                    scope=scope,
                    mode=mode,
                    n=len(u),
                    gain=win,
                    loss=loss,
                    paired=len(joint),
                    same=identical,
                    p=p,
                    delta=diff.mean(),
                    low=lo,
                    high=hi,
                )
            )
    if not smoke:
        write(dest / "summary.csv", accounts)
        write(dest / "paired.csv", contrasts)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if name not in ("smoke", "full"):
            raise ValueError(name)
        experiment(name)
