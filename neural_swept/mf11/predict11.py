"""Predict *which lattice states to price*. Never predict feasibility."""

from strip11 import *

native_obs = define("observe11", None, P, P, P, P, I, P)
MODEL = Path(os.getenv("MF11_MODEL", "models/mf11"))


def observe(s, q, t, v):
    q = arr(q)
    t = arr(t)
    v = arr(v)
    assert q.shape == (len(t) + 1, 3) and v.shape == (len(q), 2)
    x = np.empty((2 * len(t) + 1, 14))
    native_obs(s.handle, ptr(q), ptr(v), ptr(t), len(t), ptr(x))
    return x


def flatten(x):
    # 4 half-steps on either side. No padding leakage between examples.
    p = np.zeros((len(x) + 8, 14), np.float32)
    p[4:-4] = x
    return np.ascontiguousarray(
        np.lib.stride_tricks.sliding_window_view(p, 9, axis=0)[::2]
        .transpose(0, 2, 1)
        .reshape(-1, 126)
    )


@functools.lru_cache(None)
def params(seed):
    with np.load(MODEL / f"band_{seed}.npz") as z:
        return {k: z[k] for k in z.files}


def forecast(feat, seed):
    w = params(seed)
    x = (feat - w["mean"]) * w["inv"]
    for k in ["0", "2", "4"]:
        x = x @ w[k + "w"] + w[k + "b"]
        if k != "4":
            np.maximum(x, 0, out=x)
    return x


def predict(s, q, t, method, stat, trace=None):
    kind, seed = method.split("-")
    start = time.perf_counter()
    v = normals(q)
    f = flatten(observe(s, q, t, v))
    stat["feature_ms"] += 1000 * (time.perf_counter() - start)
    start = time.perf_counter()
    logits = forecast(f, int(seed))
    center = np.argmax(logits, axis=1).astype(np.int32) - 9
    center[[0, -1]] = 0
    stat["network_calls"] += 1
    stat["inference"] += 1000 * (time.perf_counter() - start)
    tic = time.perf_counter()
    width = {"policy1": 1, "policy2": 2, "policy3": 3}[kind]
    a, info = project(s, q, v, np.ones(2 * len(t), np.uint8), 0, width, center=center)
    stat["decoder_ms"] += 1000 * (time.perf_counter() - tic)
    stat["passes"] += info[1]
    stat["touched"] += info[2]
    if trace is not None:
        trace[-1].update(logits=logits, center=center)
    return a
