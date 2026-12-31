"""Cross-scope audit and posterior diagnosis, never a scheduler.

Only joins task identifiers in two independently executed protocols.
"""

import csv, hashlib, json, argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from protocol import OUT, sha, write, dump, group

CONFIG = Path(__file__).with_suffix(".json")
S = json.loads(CONFIG.read_text())
POS = {"verified", "feasible", "constructed"}
NEG = {
    "fixed",
    "fixed_endpoint",
    "duration",
    "nav_ball",
    "cspace",
    "separated",
    "geometry_path",
    "moving_cut",
}


def lines(p):
    with p.open(newline="") as f:
        yield from csv.DictReader(f)


def register(records, row, part, label):
    if row.get("front") == "endpoint":
        return
    if part == "local":
        part = "window"
    if part not in ("window", "route") or label not in POS | NEG:
        raise ValueError(("unknown result", part, label))
    u = row["uid"]
    if u in records[part]:
        raise ValueError(("duplicate", part, u))
    records[part][u] = dict(row, state=label)


def trial(path, reference, order, invalid=0):
    groups = defaultdict(set)
    endpoints = defaultdict(set)
    ret = {}
    for x in lines(path):
        k = x["method"]
        u = x["uid"]
        if x.get("front") == "endpoint":
            if u in reference or u in endpoints[k] or int(x["success"]):
                raise ValueError(("endpoint", k, u))
            endpoints[k].add(u)
            continue
        if u in reference:
            ref = reference[u]
            for col in ("name", "map", "dataset", "front", "view"):
                if ref.get(col) and x.get(col) and x[col] != ref[col]:
                    raise ValueError(("incompatible design", col, u, x[col], ref[col]))
        if u not in reference or u in groups[k]:
            raise ValueError(("scope mismatch", str(path), k, u))
        groups[k].add(u)
        outcome = reference[u]["state"]
        if int(x["success"]):
            if outcome not in POS or int(x.get("wrong") or 0):
                raise ValueError(("contradictory success", path, k, u, outcome))
            if not x.get("archive") or not x.get("coef_sha"):
                raise ValueError(("no archive", path, k, u))
        if k == order:
            ret[u] = x
    for k, tasks in groups.items():
        if (
            tasks != reference.keys()
            or len(endpoints[k]) != invalid
            or endpoints[k] != endpoints[order]
        ):
            raise ValueError(("incomplete experiment", path, k, len(tasks)))
    if ret.keys() != reference.keys():
        raise ValueError(("primary pairing", path, order))
    return ret, sum(len(v) + invalid for v in groups.values())


def load(src, name):
    config = S["cohorts"][name]
    rel, field, left, a, right, b, nw, nr = config
    fields = [rel, left + ".csv", right + ".csv"]
    records = defaultdict(dict)
    if name == "original":
        fields.append(field)
        for part, file, flag in [
            ("window", rel, "outcome"),
            ("route", field, "certificate"),
        ]:
            for r in lines(src / file):
                register(records, r, part, r[flag])
    else:
        for r in lines(src / rel):
            register(records, r, r.get("part") or r["kind"], r[field])
    windows = records["window"]
    routes = records["route"]
    repair = {u for u, r in routes.items() if r["front"] == "repair"}
    if len(windows) != nw or len(routes) != nr or repair != windows.keys():
        raise ValueError((name, "query count", len(windows), len(routes), len(repair)))
    w, m = trial(src / fields[1], windows, a)
    raw = S["raw"][name]
    y, l = trial(src / fields[2], routes, b, raw - nr)
    rows = []
    counts = dict(
        cohort=name,
        raw=raw,
        endpoint=raw - nr,
        total_rows=m + l,
        window_rows=m,
        route_rows=l,
        window=nw,
        valid=nr,
        direct=nr - nw,
        window_method=a,
        route_method=b,
    )
    for u, r in routes.items():
        can = r["state"] in POS
        if u not in windows:
            if r["front"] != "direct" or not can:
                raise ValueError(("direct mismatch", u))
            continue
        e = windows[u]
        ds = e.get("dataset") or r.get("dataset") or name
        tag = e["state"]
        feasible = int(tag in POS)
        fixed = int(tag in {"fixed", "fixed_endpoint"})
        if (
            e["map"] != r["map"]
            or e.get("name")
            and e["name"] != r["name"]
            or e.get("dataset")
            and r.get("dataset")
            and e["dataset"] != r["dataset"]
        ):
            raise ValueError(("key collision", u))
        if int(w[u]["success"]) == 1:
            state = "pass"
        elif feasible:
            state = "budget_or_search"
        elif fixed:
            state = "fixed"
        elif tag == "duration":
            state = "duration"
        else:
            state = "separation"
        rows.append(
            dict(
                cohort=name,
                dataset=ds,
                uid=u,
                map=r["map"],
                body=r.get("name", ""),
                cluster=(r.get("layout") or ds + "/" + r["map"]),
                view=r.get("view", ""),
                window=tag,
                route=r["state"],
                possible=feasible,
                route_possible=int(can),
                achieved=int(w[u]["success"]),
                route_achieved=int(y[u]["success"]),
                window_reason=w[u]["reason"],
                route_reason=y[u]["reason"],
                category=state,
                window_ms=w[u]["ms"],
                route_ms=y[u]["ms"],
            )
        )
    counts["route_success"] = sum(int(x["success"]) for x in y.values())
    counts["route_constructed"] = sum(int(x["state"] in POS) for x in routes.values())
    return rows, counts, [dict(cohort=name, rel=f, sha256=sha(src / f)) for f in fields]


def interval(batch, key, seed):
    values = np.array(
        [[len(t), sum(u[key] for u in t)] for t in group(batch, "cluster").values()]
    )
    rng = np.random.default_rng(seed)
    n = len(values)
    chunks = []
    for i in range(0, S["resamples"], 500):
        r = rng.integers(0, n, size=(min(500, S["resamples"] - i), n))
        blocks = values[r].sum(axis=1)
        chunks.append(blocks[:, 1] / blocks[:, 0])
    q = np.quantile(np.concatenate(chunks), [0.025, 0.975])
    return dict(zip((key + "_low", key + "_high"), q))


def summarize(name, batch):
    out = []
    seed = S["seed"] + int.from_bytes(
        hashlib.sha256(name.encode()).digest()[:4], "little"
    )
    groups = [
        ("all", batch),
        ("negative", [x for x in batch if not x["possible"]]),
        ("failures", [x for x in batch if not x["achieved"]]),
    ]
    groups += sorted(
        (label, items) for (label,), items in group(batch, "category").items()
    )
    for tag, rows in groups:
        if not rows:
            continue
        r = dict(
            cohort=name, category=tag, n=len(rows), maps=len(group(rows, "cluster"))
        )
        for k in ("possible", "achieved", "route_possible", "route_achieved"):
            r[k] = sum(x[k] for x in rows)
        r.update(
            route_rate=r["route_achieved"] / r["n"],
            can_rate=r["route_possible"] / r["n"],
        )
        for k in ("route_possible", "route_achieved"):
            r.update(interval(rows, k, seed))
        if tag == "negative":
            print(
                name,
                "local blocked",
                r["n"],
                "whole constructive",
                r["route_possible"],
                "whole online",
                r["route_achieved"],
                flush=True,
            )
        out.append(r)
    return out


def run(src, out, names):
    rows = []
    status = []
    reports = []
    inventory = []
    for c in names:
        item, sources, hashes = load(src, c)
        rows += item
        status.append(sources)
        inventory += hashes
        reports += summarize(c, item)
    if len({x["uid"] for x in rows}) != len(rows):
        raise ValueError("UID collision")
    bygroup = []
    for (cohort, ds, m, body, view), sel in group(
        rows, "cohort", "dataset", "map", "body", "view"
    ).items():
        bygroup.append(
            dict(
                cohort=cohort,
                dataset=ds,
                map=m,
                body=body,
                view=view,
                n=len(sel),
                local=sum(x["achieved"] for x in sel),
                whole=sum(x["route_achieved"] for x in sel),
                impossible=sum(not x["possible"] for x in sel),
                coexist=sum(x["route_possible"] and not x["possible"] for x in sel),
                retrieved=sum(x["route_achieved"] and not x["possible"] for x in sel),
                blocked=sum(not x["route_possible"] for x in sel),
            )
        )
    for label, d in [
        ("summary", reports),
        ("tasks", rows),
        ("checked", status),
        ("layers", bygroup),
        ("files", inventory),
    ]:
        write(out / (label + ".csv"), d)
    summary = dict(
        cohorts=names,
        n=len(rows),
        inputs=len(inventory),
        algorithm_task_pairs=sum(x["total_rows"] for x in status),
        source=sha(CONFIG),
        observations=sha(out / "tasks.csv"),
    )
    dump(out / "pairing.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUT)
    parser.add_argument("--output", type=Path, default=OUT / "tables/linkbook")
    parser.add_argument("--cohort", choices=S["cohorts"], action="append")
    args = parser.parse_args()
    run(args.input, args.output, args.cohort or list(S["cohorts"]))
