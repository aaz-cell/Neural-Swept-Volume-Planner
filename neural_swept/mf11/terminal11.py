"""Forecast which local heading lattice can help after real optimizer failure.

No input uses a future result, a map identity, a footprint ID, or a task index.
"""

from local11 import *
from terminal_data11 import ROOT, PREF, MODEL, set_seeds, ds, scene_hash
import shapely as sh

CAND = PREF["candidates"]
FLAGS = [
    "extent",
    "area_ratio",
    "width",
    "breadth",
    "n",
    "time",
    "cell",
    "packed",
    "distance",
    "detour",
    "yawspan",
    "turn",
    "speed",
    "near",
    "nsteps",
    "low",
    "flags",
    "inserted",
    "constraints",
    "collisions",
    "reserve",
]
EV = [
    "hits",
    "organisms",
    "support",
    "spread",
    "deep",
    "mean",
    "rate",
    "neg",
    "closing",
    "arm",
    "stiff",
    "lower",
    "gap",
    "normal",
    "mass",
    "active",
    "saturation",
    "prediction",
]
FIELDS = (
    FLAGS
    + [k + "_" + s for k in ("early", "late") for s in EV]
    + ["new", "old", "drift", "score", "change"]
)


def encode(sc, g, rows, result):
    n, q, t, o = sc
    b = partition(n)[0]
    R = np.max(np.linalg.norm(b, axis=1))
    w = np.ptp(b, 0)
    a = abs(b[:, 0] @ np.roll(b[:, 1], 1) - b[:, 1] @ np.roll(b[:, 0], 1)) * 0.5
    path = np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1)
    angle = np.diff(q[:, 2])
    dist = np.linalg.norm(q[0, :2] - q[-1, :2])
    x = [
        R,
        a / (R * R),
        w.min() / R,
        w.max() / R,
        len(t),
        t.sum(),
        g.r / R,
        float(g.discs),
        dist / R,
        path.sum() / max(0.1, dist),
        np.ptp(q[:, 2]),
        np.abs(angle).sum(),
        np.max(path / t),
        len(o) / max(1, len(t)),
        result["steps"],
        float(result["reason"] == "stalled"),
        float(result["reason"] == "dynamics"),
        result["inserted"],
        result["constraints"],
        result["active"],
        result["new_witness"],
    ]
    ids = []
    m = []
    pos = []
    for row in (rows[:1], rows[-1:]):
        if not row:
            x.extend(np.zeros(len(EV)))
            m.append(0.0)
            ids.append(set())
            pos.append(np.zeros(2))
            continue
        witness, h, l = row[0]
        d = h[:, 0]
        z = np.maximum(0.0, SAFE - d)
        N = h[:, 2:4]
        cos = N @ N.T
        maxgap = z.max()
        i = int(d.argmin())
        j = np.argmin(cos[i])
        ids.append(set(h[:, 1]))
        m.append(maxgap)
        pos.append(h[i, 4:6])
        x.extend(
            [
                len(h),
                len(ids[-1]),
                len(np.unique(h[:, SEG])),
                np.ptp(h[:, SEG]),
                maxgap / R,
                z.mean() / R,
                np.mean(d < SAFE),
                np.mean(d < 0.0),
                max(0.0, -cos[i, j]),
                np.mean(abs(h[:, 8])) / R,
                np.mean(cos < -0.6),
                d.min() / R,
                (d[i] + d[j]) / R,
                np.linalg.norm(N.mean(0)),
                np.linalg.norm(N.T @ z) / max(1.0e-7, z.sum()),
                l["active"],
                l["step_norm"] / R,
                l["pred"] / R,
            ]
        )
    x.extend(
        [
            len(ids[1] - ids[0]),
            len(ids[0] - ids[1]),
            np.linalg.norm(pos[0] - pos[1]) / R,
            m[1] / max(0.01, m[0]),
            (m[1] - m[0]) / R,
        ]
    )
    a = np.asarray(x, dtype=np.float64)
    assert a.shape == (len(FIELDS),) and np.isfinite(a).all()
    return a


def forward(z, m):
    x = (z - m["mean"]) * m["inv"]
    for i in range(2):
        x = np.maximum(x @ m[f"w{i}"] + m[f"b{i}"], 0)
    y = x @ m["w2"] + m["b2"]
    return y


@functools.lru_cache(None)
def params(seed):
    with np.load(MODEL / f"sel{seed}.npz", allow_pickle=False) as a:
        return {k: a[k].copy() for k in a}


@functools.lru_cache(None)
def tuning():
    return json.loads((MODEL / "terminal.json").read_text())


def neural_decide(raw, input_c):
    logit = raw[:, :3]
    prob = 1.0 / (1 + np.exp(-np.clip(logit, -30.0, 30.0)))
    score = prob - input_c["tradeoff"] * np.minimum(
        1.0, np.exp(np.clip(raw[:, 3:], 0.0, 14.0)) / 15000.0
    )
    choice = score.argmax(1)
    return score.max(1), choice


class Selector:
    def __init__(self, method):
        self.method = method
        self.rows = []
        self.record = dict(
            choice="none", decision=0, decision_ms=0.0, nn_ms=0.0, feature_ms=0.0
        )

    def consider(self, j, w, evidence, st, start, s):
        self.rows = evidence
        return False

    def __call__(self, r, g, sc):
        a = now()
        k = self.method
        x = None
        inference = 0.0
        score = 0.0
        feature = 0.0
        if k in ("none", *CAND):
            choice = k
        else:
            if k != "random":
                x = encode(sc, g, self.rows, r)
                self.vector = x
                feature = ms(a)
            if k == "sample":
                choice = "none"
            elif k == "random":
                u = hashlib.sha256(sc[1].tobytes() + b"rescue11_37").digest()
                choice = (
                    CAND[u[0] % 3]
                    if int.from_bytes(u[1:5], "little") / (1 << 32) < tuning()["rate"]
                    else "none"
                )
            elif k == "heuristic":
                p = tuning()[k]
                score = float(p["sign"] * x[p["index"]])
                choice = p["mode"] if score >= p["threshold"] else "none"
            elif k.startswith("sel"):
                p = tuning()[k]
                tic = now()
                score, idx = neural_decide(forward(x, params(int(k[3:])))[None], p)
                score = float(score[0])
                choice = (
                    CAND[int(idx[0])]
                    if score >= p["threshold"] and np.isfinite(score)
                    else tuning()["fixed"]
                )
                if np.isfinite(score) and score < p["threshold"]:
                    choice = "none"
                inference = ms(tic)
            else:
                raise KeyError(k)
        self.record.update(
            choice=choice,
            decision=1,
            decision_ms=ms(a),
            feature_ms=feature,
            nn_ms=inference,
            score=score,
        )
        return choice if choice != "none" else "walls"


def execute(g, sc, method, cap=35.0):
    start = now()
    choice = Selector(method)
    r, c = pipeline(g, sc, choice, cap)
    elapsed = ms(start) - r["audit_ms"]
    r.update(choice.record)
    r.update(ms=elapsed, over=max(0.0, elapsed - cap))
    # Explicit veto even when only the last timing check exceeded the limit.
    if elapsed > cap:
        r.update(reason="timeout", success=0)
        return r, None
    return r, c


def teacher(entry):
    m, sc = entry
    if sc is None:
        return None
    part = m["split"]
    g, _, _, _ = ds.arena(part, m["map"])
    # Symmetric branch budgets during offline data generation. No reward for
    # an unobserved convergence after the finite expansion horizon.
    a = Selector("sample")
    r, _ = pipeline(g, sc, a, cap=500.0)
    r0 = dict(
        uid=m["uid"],
        success=r["success"],
        queries=r["queries"],
        why=r["reason"],
        decision=a.record["decision"],
    )
    if not r0["decision"]:
        return r0
    r0.update(dict(zip(FIELDS, a.vector)))
    for variant in CAND:
        s, _ = execute(g, sc, variant, cap=500.0)
        assert s["decision"] == 1 and s["reason"] != "timeout"
        r0.update(
            {
                variant + "_ok": s["success"],
                variant + "_pairs": max(0, s["queries"] - r["queries"]),
                variant + "_why": s["reason"],
            }
        )
    return r0


def labels(k):
    assert k in ("train", "validation")
    set_seeds()
    path = ROOT / ("labels_" + k)
    check = {m["uid"]: m for m in read(ROOT / (k + ".csv"))}
    rows = []
    for split, i, n in PREF[k]:
        a = ds.collection(split, n, False)
        for start in range(0, n, 100):
            f = path / f"{split}_{start}.csv"
            if not f.exists():
                batch = a[start : start + 100]
                assert all(
                    sc is None or scene_hash(sc) == check[m["uid"]]["input_sha"]
                    for m, sc in batch
                )
                raw = parallel(teacher, batch)
                write(f, [r for r in raw if r])
            rows += read(f)
            if start % 1000 == 0:
                print(k, split, start, len(rows), flush=True)
    assert len(rows) == sum(m["front"] == "repair" for m in check.values())
    write(ROOT / f"labels_{k}.csv", rows)
    print(k, len(rows), sum(int(r["decision"]) for r in rows), flush=True)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        labels(k)
