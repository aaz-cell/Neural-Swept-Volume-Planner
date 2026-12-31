"""One optional handoff after two genuine, still unverified corrections.

No observation is used to authorize a trajectory. Every handoff is charged as a
failed repair. Low confidence or invalid predictions default to continuing.
"""

from exchange11 import *
from predict11 import MODEL
import math

CONTROL = json.loads(Path(__file__).with_name("cost_controls11.json").read_text())
LABELS = [
    "contacts",
    "binding",
    "penetrating",
    "squared_gap",
    "gap",
    "second_gap",
    "unique",
    "segment_span",
    "ray_dispersion",
    "yaw",
    "current_witness",
    "prediction",
    "norm",
    "obstacles",
    "planes",
    "entity_persistence",
]
FEATURES = [
    "radius",
    "res_ratio",
    "disc",
    "duration",
    "count",
    "min_dt",
    "max_arm",
    "size",
    "spin",
    "width",
    "breadth",
]
FEATURES += [str(i) + "_" + v for i in [1, 2] for v in LABELS]
FEATURES += [
    "violation",
    "bracket",
    "matched",
    "shift",
    "descent",
    "norm_ratio",
    "pred_gap",
    "moved",
    "stable",
    "nearly_still",
]


def vector(t, s, w, history):
    # A witness is a violating or unresolved test at *one* time, not the
    # full minimum, so retain extrema of the actual contact set separately.
    v = s.body
    R = s.radius
    x = [R, s.r / R, float(bool(s.discs)), float(t.sum()), len(t), float(t.min())]
    source = history[0][1]
    x.extend(
        (
            float(np.max(abs(source[:, YAW])) / R),
            max(len(s.body), 3),
            float(abs(w[YAW]) / R),
            *(np.ptp(v, axis=0) / R),
        )
    )
    for w0, h, a in history:
        gap = np.maximum(0.09 - h[:, 0], 0)
        lin = gap @ h[:, 2:4]
        val = float(gap.sum())
        x.extend(
            (
                len(h),
                a["active"],
                int((h[:, 0] < 0).sum()),
                float(gap @ gap),
                float(gap.max()),
                float(np.partition(gap, -2)[-2]) if len(gap) > 1 else 0.0,
                len(set(h[:, 1])),
                np.ptp(h[:, SEG]),
                1 - math.sqrt(lin @ lin) / max(1e-8, val),
                np.mean(abs(h[:, YAW])) / R,
                max(0.09 - w0[0], 0),
                float(a["pred"]),
                float(a["step_norm"]),
                int((h[:, 1] >= 0).sum()),
                int((h[:, 1] < 0).sum()),
                int(w[1] == w0[1]),
            )
        )
    _, h0, a0 = history[0]
    w1, h1, a1 = history[1]
    v0 = max(0.0, 0.09 - h0[:, 0].min())
    v1 = max(0.0, 0.09 - h1[:, 0].min())
    x.extend(
        (
            max(0.09 - w[0], 0),
            float(w[H] - w[L]),
            float(w1[1] == w[1]),
            float(abs(w1[SEG] - w[SEG])),
            (v0 - v1) / max(0.01, v0),
            a1["step_norm"] / max(0.02, a0["step_norm"]),
            a0["pred"] - h1[:, 0].min(),
            (abs(w[BX] - w1[BX]) + abs(w[BY] - w1[BY])) / R,
            abs(v0 - v1),
            float(w[0] >= SAFE),
        )
    )
    assert len(x) == len(FEATURES)
    return np.array(x, dtype=float)


def rule_inputs(h, w):
    _, a, q = h[0]
    _, b, r = h[1]
    u = max(0.0, 0.09 - a[:, 0].min())
    v = max(0.0, 0.09 - b[:, 0].min())
    e = max(0.0, 0.09 - w[0])
    return np.array(
        [
            v,
            e,
            0.09 - r["pred"],
            v / (u + 0.01),
            v - 0.6 * u,
            v + 0.35 * (0.09 - r["pred"]) + 0.35 * e,
            r["step_norm"],
            r["active"],
            float(len(b)),
        ]
    )


def fwd(x, z):
    x = (x - z["mean"]) * z["inv"]
    for k in ("0", "2", "4"):
        x = x @ z[k + "w"] + z[k + "b"]
        if k != "4":
            np.maximum(x, 0, out=x)
    return float(x.item())


@functools.lru_cache(None)
def policy(kind):
    if kind in ("collect", "full", "four"):
        return None, None
    c = json.loads((MODEL / "decision.json").read_text())[kind]
    if kind.startswith("net"):
        with np.load(MODEL / f"{kind}_risk.npz") as data:
            return c, {k: data[k] for k in data.files}
    return c, None


class Decision:
    def __init__(self, kind, t):
        self.kind = kind
        self.t = t
        self.record = {}
        self.conf, self.model = policy(kind)
        self.vector = self.scores = None

    def consider(self, j, w, evidence, st, start, s):
        if j != 2:
            return False
        toc = now()
        kind = self.kind
        score = 0.0
        inference = 0.0
        reject = False
        if kind == "collect":
            self.vector = vector(self.t, s, w, evidence)
            self.scores = rule_inputs(evidence, w)
        elif kind.startswith("net"):
            x = vector(self.t, s, w, evidence)
            t0 = now()
            score = fwd(x, self.model)
            inference = ms(t0)
            reject = bool(math.isfinite(score) and score > self.conf["threshold"])
        elif kind == "random":
            # Deterministic pseudo-random choice. Input contains no identity labels.
            score = int.from_bytes(
                hashlib.sha256(w.tobytes() + b"1126").digest()[:4], "little"
            ) / (1 << 32)
            reject = bool(score > self.conf["threshold"])
        elif kind in ("rule", "depth"):
            score = float(rule_inputs(evidence, w)[self.conf["idx"]])
            reject = bool(math.isfinite(score) and score > self.conf["threshold"])
        else:
            raise ValueError(kind)
        self.record.update(
            decision=1,
            decision_ms=ms(toc),
            score=score,
            nn_ms=inference,
            handoff=int(reject),
        )
        return reject


def execute(g, sc, k, cap=35.0, solution=None, trace=None):
    if k in ("full", "four"):
        return plan(
            g,
            sc,
            cfg("fast_bridge", steps=4 if k == "four" else 8, cap=cap),
            trace=trace,
            solution=solution,
        )
    start = now()
    pol = Decision(k, sc[2])
    r, c = plan(
        g, sc, cfg("fast_bridge", cap=cap), decide=pol, trace=trace, solution=solution
    )
    # Include creation of the per-attempt observer. Independent audit remains separate.
    r["ms"] = ms(start) - r["audit_ms"]
    if r["ms"] > cap:
        r.update(success=0, reason="timeout", over=r["ms"] - cap)
        if solution is not None:
            solution.clear()
        c = None
    return r, c


def example(inp):
    m, sc = inp
    if sc is None:
        return None
    from solid_data11 import arena
    from confirm11 import shapes

    shapes()
    g, *_ = arena(m["split"], m["map"])
    d = Decision("collect", sc[2])
    r, c = plan(g, sc, cfg("fast_bridge", cap=np.inf), decide=d)
    sample = dict(
        uid=m["uid"],
        dataset=m["dataset"],
        name=m["name"],
        seed=m["seed"],
        map=m["map"],
        sha=m["sha"],
        success=r["success"],
        reason=r["reason"],
        steps=r["steps"],
        queries=r["queries"],
        eligible=int(d.vector is not None),
    )
    if d.vector is not None:
        sample.update(
            {k: v for k, v in zip(FEATURES, d.vector)}
            | {f"h{i}": v for i, v in enumerate(d.scores)}
        )
    return sample


def examples(k):
    from solid_data11 import collection

    cases = collection(k, CONTROL[k][1], False)
    out = []
    for j in range(0, len(cases), 100):
        path = OUT / "risk_data" / k / f"{j}.csv"
        if not path.exists():
            raw = parallel(example, cases[j : j + 100], int(os.getenv("WORKERS", 4)))
            write(path, [v for v in raw if v])
        out += read(path)
        if j % 500 == 0:
            print(k, j, len(out), flush=True)
    write(OUT / "risk_data" / (k + ".csv"), out)
    print(k, len(out), collections.Counter((v["eligible"], v["success"]) for v in out))


if __name__ == "__main__":
    for split in sys.argv[1:]:
        if split not in ("train", "val"):
            raise ValueError("Only procedural development data")
        examples(split)
