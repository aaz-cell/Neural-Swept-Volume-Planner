"""Retrospective counterfactual for optimization-only contact row selection.

Full geometry and its verifier are identical under every mask. The hindsight mask
uses the solved dual; it may be expensive to construct and is never deployable.
"""

from solid11 import *


def subsets(h, G, b, r, choice, z, dual, seed):
    m = len(h)
    if choice == "all":
        return np.arange(m)
    if choice == "viol":
        return np.flatnonzero(b > 0)
    if choice == "first":
        idx = np.lexsort((h[:, 0], h[:, SEG]))
        return np.sort(idx[np.r_[True, np.diff(h[idx, SEG]) != 0]])
    if choice == "binding":
        # dual > 0 or within 1mm of becoming active at the solved step
        return np.flatnonzero((dual > 1e-6) | (G @ z < b + 0.001))
    k = max(1, (m + 2) // 3)
    if choice == "random":
        return np.sort(np.random.default_rng(seed).choice(m, k, replace=False))
    if choice == "depth":
        return np.sort(np.argsort(-b, kind="stable")[:k])
    if choice == "dual":
        return np.sort(np.argsort(-dual, kind="stable")[:k])
    raise KeyError(choice)
