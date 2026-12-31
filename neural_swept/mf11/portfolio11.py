"""Shared budget recovery. Back-end first unless the experiment explicitly says otherwise."""

from trial11 import *
from front11 import replan, full_audit
from route11 import prepare, multiroute
from solid_data11 import collection, arena


def solve(g, task, name, method, cap=500.0, record=None):
    def attempt(label, remaining):
        candidate = {}
        result = (multiroute if label in ("locked", "expand", "patch") else replan)(
            g, task, name, label, remaining, candidate
        )
        return result, candidate

    stages = {
        "adaptive": ["expand", "turn"],
        "reverse": ["turn", "expand"],
        "smooth": ["shortcut", "expand"],
    }.get(method, [method])
    start = now()
    out = collections.Counter()
    first = {}
    verified = False
    retries = 0
    for i, stage in enumerate(stages):
        remaining = cap - ms(start)
        if remaining <= 0:
            break
        chosen = stage
        retries = i
        r, candidate = attempt(stage, remaining)
        for k in [
            "front_ms",
            "fit_ms",
            "locate_ms",
            "steps",
            "queries",
            "area_ms",
            "area_checks",
            "windows",
            "solved",
            "attempts",
            "constraints",
            "active",
            "expanded",
            "verify_ms",
            "qp_ms",
            "audit_ms",
            "wrong",
            "events_ms",
            "edges_saved",
            "shortcut_ms",
        ]:
            out[k] += r.get(k, 0)
        if not i:
            first = dict(first_reason=r["reason"], first_ms=r["ms"], first=stage)
        if r["success"] or r["reason"].startswith("audit_"):
            break
        if r["reason"] == "timeout":
            break
    if not first:
        return dict(ms=ms(start), success=0, reason="timeout", wrong=0, audit_ms=0)
    # A failed first attempt with an independent veto cannot silently restart.
    # Audit is permitted solely on terminal candidates. Subtract exactly that interval.
    elapsed = max(ms(start) - out["audit_ms"], 0.0)
    why = r["reason"]
    if elapsed > cap:
        why = "timeout"
    if why == "ok":
        verified = True
        if record is not None:
            record.update(candidate)
    for k, v in r.items():
        if k not in out:
            out[k] = v
    # Use the last attempted stage even if a later check has no budget.
    return dict(
        dict(out),
        **first,
        ms=elapsed,
        reason=why,
        success=int(verified),
        selected=chosen,
        second_try=int(retries > 0),
        over=max(0.0, elapsed - cap),
    )


def pilot():
    pin()
    shapes()
    rows = []
    for m, sc in collection("pilot", 300, False):
        g, task, n, d = arena("pilot", m["map"])
        for method in ["adaptive", "reverse"]:
            r = dict(
                uid=m["uid"],
                method=method,
                name=n,
                dataset=d,
                map=m["map"],
                front=m["front"],
            )
            if m["front"] == "endpoint":
                r.update(success=0, reason="endpoint")
            else:
                r.update(solve(g, task, n, method))
            rows.append(r)
    write(OUT / "pilot_recovery.csv", rows)
    for (k,), a in group(
        [x for x in rows if x["front"] != "endpoint"], "method"
    ).items():
        print(
            k,
            len(a),
            sum(r["success"] for r in a),
            np.mean([r["ms"] for r in a]),
            sum(r["second_try"] for r in a),
            sum(r["second_try"] and r["success"] for r in a),
            sum(r["wrong"] for r in a),
        )


def iterator(split):
    if split in ("original", "dev"):
        for idx, job in enumerate(old.spec()):
            if split == "dev" and job[0] == "barn" and job[1] % 5 != 2:
                continue
            g, tasks = prepare(job)
            v = []
            for i, ((m, sc), task) in enumerate(zip(original(job), tasks)):
                if (
                    split == "dev"
                    and job[0] != "barn"
                    and i % (5 if job[0] == "nav" else 10) != 2
                ):
                    continue
                assert task[0] == m["id"]
                v.append((dict(m, uid=key(m)), task))
            yield idx, g, v
        return
    if split not in PLAN["public_manifest"]:
        raise ValueError(split)
    shapes()
    for idx, job in enumerate(real_jobs() if split == "ros2" else jobs(split)):
        d, f, n, r = job
        g, tasks = real_map(f) if d == "ros2" else setup(job)
        data = prepare_real(job) if d == "ros2" else generate(job)
        assert len(tasks) == len(data)
        yield idx, g, [(m, u) for (m, _), u in zip(data, tasks)]


def run(tag, split, methods, cap=500):
    cpu = pin()
    folder = OUT / tag
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "settings.json"
    config = dict(cpu=cpu, split=split, methods=methods, cap=cap, audit="hull")
    assert os.getenv("FULL_AUDIT", "hull") == "hull"
    if path.exists():
        assert json.loads(path.read_text()) == config
    dump(path, config)
    rows = []
    for idx, g, data in iterator(split):
        dest = folder / f"map_{idx}.csv"
        if not dest.exists():
            a = []
            for i, (m, task) in enumerate(data):
                assert m["id"] == task[0]
                for method in np.random.default_rng(i + 100 * idx + 1217).permutation(
                    methods
                ):
                    r = {k: m[k] for k in ("uid", "dataset", "map", "name", "front")}
                    r["method"] = method
                    if m["front"] == "endpoint":
                        r.update(success=0, reason="endpoint")
                    else:
                        record = {}
                        x = solve(g, task, m["name"], method, cap, record)
                        assert bool(record) == bool(x["success"])
                        if record:
                            x["coef_sha"] = hashlib.sha256(
                                record["c"].tobytes() + record["t"].tobytes()
                            ).hexdigest()
                        r.update(x)
                    a.append(r)
            write(dest, a)
        rows.extend(read(dest))
        if idx % 5 == 0:
            print(idx, len(rows), flush=True)
    assert len(set((r["uid"], r["method"]) for r in rows)) == len(rows)
    write(OUT / (tag + ".csv"), rows)
    summary([r for r in rows if r["front"] != "endpoint"])


if __name__ == "__main__":
    if sys.argv[1] == "pilot":
        pilot()
    else:
        run(sys.argv[1], sys.argv[2], sys.argv[3:])
