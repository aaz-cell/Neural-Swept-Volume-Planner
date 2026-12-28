"""MINCO local-block evaluator. Each invocation re-enumerates all input obstacles."""

import ctypes as ct, hashlib, json, os
from functools import lru_cache
from types import SimpleNamespace
from regions2 import ROOT, WEIGHTS, partition, np

HERE = ROOT / "neural_swept/mf2"
CFG = json.loads((HERE / "profile.json").read_text())
policy = json.loads((HERE / "calibration.json").read_text())
if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != policy["sha256"]:
    raise ValueError("wrong checkpoint")
LIB = ct.CDLL(
    str(ROOT / os.environ.get("MF2_BUILD", "results/mf2-build") / "kernel.so")
)
arr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
LIB.makeShape.argtypes = [arr, ct.c_char_p]
LIB.makeShape.restype = ct.c_void_p
LIB.evaluate.argtypes = [ct.c_void_p, ct.c_int, arr, arr, ct.c_int] + [arr] * 7
LIB.evaluate.restype = ct.c_double
FIELDS = "selected lower raw cal time gx gy valid fallback spread d t x y winner factor duplicate ambiguous best err".split()
METERS = "bound_ms routing_ms net_ms rows batches exact_ms exact_count fallback_ms fallback_count backward_ms cancel groups bias soft_bound duplicates jerk dynamic obstacle minco_ms opposing active maxv maxa maxw maxalpha".split()
F = SimpleNamespace(**{k: i for i, k in enumerate(FIELDS)})
MODES = dict(top1=1, top2=2, top4=4, all=8, adaptive=0)


@lru_cache(None)
def shape(name):
    p, b, parts, w = partition(name)
    data = [len(p), *p.ravel()]
    for i, part in enumerate(parts):
        data.extend([*b[i], w[i], len(part)])
        for ring in part:
            data.extend([len(ring), *ring.ravel()])
    return LIB.makeShape(np.array(data, float), bytes(WEIGHTS))


def evaluate(name, q, dt, obs, mode=None, agg=None, source="local", **kw):
    cfg = CFG | kw
    mode = mode or cfg["region_selection"]
    agg = agg or cfg["constraint_aggregation"]
    if source == "network" and agg != "hard_min":
        raise ValueError("branches predict the same full body")
    if source == "local" and agg == "soft_min" and cfg["beta"] <= 0:
        raise ValueError("invalid beta")
    sub = cfg["sub"]
    if cfg["weight"] not in ["coverage", "fixed"] or not (
        1 <= sub <= 64
        and 0 <= cfg["depth"] <= 12
        and 1 <= cfg["steps"] <= 100000
        and cfg["margin"] >= 0
        and cfg["beta"] > 0
    ):
        raise ValueError("invalid profile")
    q, dt, obs = [np.ascontiguousarray(v, dtype=float) for v in (q, dt, obs)]
    obs = obs.reshape(-1, 2)
    n = len(dt)
    if (
        n < 2
        or q.shape != (n + 1, 3)
        or dt.shape != (n,)
        or dt.min() <= 0
        or not all(np.isfinite(v).all() for v in [q, dt, obs])
    ):
        raise ValueError("invalid local block")
    a = np.array(
        [
            MODES[mode],
            ["hard_min", "soft_min", "multi_active"].index(agg),
            ["global", "network", "local", "audit", "verify"].index(source),
            sub,
            cfg["depth"],
            cfg["steps"],
            cfg["safe"],
            cfg["margin"],
            cfg["beta"],
            cfg["jerk"],
            cfg["dynamic"],
            cfg["lambda"],
            cfg["tol"],
            cfg["weight"] == "coverage",
            *policy["margin"],
        ],
        float,
    )
    if not np.isfinite(a).all():
        raise ValueError("non-finite profile")
    rows = np.zeros((n * sub, len(obs), 9, len(FIELDS)))
    meters = np.zeros(len(METERS))
    c = np.empty((n, 6, 3))
    g = np.empty((n - 1, 3))
    t = np.empty(n)
    cost = LIB.evaluate(shape(name), n, q, dt, len(obs), obs, a, rows, meters, c, g, t)
    if not np.isfinite(cost) or not np.isfinite(g).all():
        raise FloatingPointError("nonfinite MINCO result")
    return SimpleNamespace(
        cost=cost, g=g, gt=t, c=c, r=rows, m=dict(zip(METERS, meters))
    )
