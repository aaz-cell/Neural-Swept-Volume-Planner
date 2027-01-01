"""MF13 proposals. The acceptance pipeline and the legacy process globals stay intact."""

import ctypes as ct
import hashlib
import json
import math
import os
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from functools import lru_cache, partial
from pathlib import Path
from types import FunctionType

import numpy as np

HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[1] / "results/mf13/build"
FREEZE = "602e6b693749c4eb253996a768fe1fb641fd1ed6"
STOMP = "stomp-b1a87c80f7338caae25a5c689b876da15492aa75"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    """Derive a private L-BFGS build from the pinned read-only source.

    The unchanged, unused STOMP branch stays linked for identical compilation
    conditions. Reuse the otherwise inactive 'noise' slot only in -1/-2 modes.
    """
    frozen = Path(os.environ["MF13_BASE"]) / "results/mf12/frozen" / FREEZE
    tree = frozen / "tree"
    src = tree / "neural_swept/mf11"
    dep = tree / "results/mf11/dependencies" / STOMP
    inc = tree / "isweep_planner/include/isweep_planner/optimization/svsdf_backend/utils"
    ref = src / "reference11.cpp"
    if _sha(ref) != "3c9f67c0bc0c5875c33f184e5b4662622792a09f861706dbec4ec891acf9034f":
        raise ValueError("unmatched reference11.cpp")
    edits = [
        ('  Three result;', '  Three result;\n#include "jerk13.hpp"'),
        ('    if (mode >= 0) {', '    if (mode < 0) prepare13(stddev);\n    if (mode >= 0) {'),
        ('      *derivative = rq;', '      *derivative = rq + linear13;'),
        ('    object = sum + norm;', '''    object = sum + norm;
    if (variant < 0)
      object += constant13 + (linear13.array() * x.transpose().array()).sum();'''),
        ('optref11(Scene *s', 'optref13(Scene *s'),
    ]
    cpp = ref.read_text()
    for before, after in edits:
        if cpp.count(before) != 1:
            raise ValueError("unmatched anchor: " + before)
        cpp = cpp.replace(before, after)
    objects = [dep / f"{name}.o" for name in ("stomp", "utils")]
    files = [ref, src / "solid11.cpp", HERE / "jerk13.hpp", inc / "lbfgs.hpp",
             *objects, *sorted((dep / "include/stomp").glob("*.h"))]
    compiler = os.environ.get("CXX", "g++")
    flags = ["-std=c++17", "-O3", "-DNDEBUG", "-fvisibility=hidden", "-fPIC",
             "-DEIGEN_DONT_PARALLELIZE", *["-I" + str(i) for i in
             (dep / "include", frozen / "eigen", inc, src, HERE)]]
    provenance = dict(files={str(f): _sha(f) for f in files}, flags=flags,
                      compiler=subprocess.check_output([compiler, "--version"], text=True),
                      generated=hashlib.sha256(cpp.encode()).hexdigest())
    tag = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()[:16]
    BUILD.mkdir(parents=True, exist_ok=True)
    source = BUILD / f"wide-{tag}.cpp"
    target = source.with_suffix(".so")
    log = source.with_suffix(".json")
    if target.exists():
        if _sha(target) != json.loads(log.read_text())["binary_sha256"]:
            raise ValueError(f"corrupt local build {target}")
    else:
        source.write_text(cpp)
        temp = target.with_suffix(".tmp.so")
        command = [compiler, *flags, str(source), *map(str, objects), "-shared",
                   "-Wl,-z,defs", "-lconsole_bridge", "-o", str(temp)]
        subprocess.run(command, check=True)
        log.write_text(json.dumps(dict(**provenance, command=command,
                                       binary_sha256=_sha(temp)), indent=2))
        temp.replace(target)
    (BUILD / "wide.path").write_text(target.name + "\n")
    return target


@lru_cache(maxsize=1)
def _native():
    import reference11 as ref
    path = BUILD / (BUILD / "wide.path").read_text().strip()
    if _sha(path) != json.loads(path.with_suffix(".json").read_text())["binary_sha256"]:
        raise ValueError("run smooth13.py build again")
    fn = ct.CDLL(str(path)).optref13
    fn.argtypes = ref.fn.argtypes
    fn.restype = ref.fn.restype
    return fn


def _copy(func, **changes):
    """Reuse the exact frozen validation/error paths without global rebinding."""
    out = FunctionType(func.__code__, {**func.__globals__, **changes},
                       func.__name__, func.__defaults__)
    out.__kwdefaults__ = func.__kwdefaults__
    return out


@lru_cache(maxsize=32)
def _invoke(target, jerk):
    import reference11 as ref
    if not (.09 <= target <= .145 and math.isfinite(jerk) and jerk >= 0):
        raise ValueError("invalid target or weight")
    if target == .138 and not jerk:
        return ref.invoke
    arm = list(ref.SPEC["arms"]["wide"])
    if arm[0] != -1 or arm[3] != 0:
        raise ValueError("unexpected L-BFGS proposal")
    arm[2], arm[3] = float(target), float(jerk)
    return _copy(ref.invoke, SPEC={"arms": {"wide": arm}},
                 fn=_native() if jerk else ref.fn)


def b3(target=.138, jerk=0., deadline=None):
    """Return a fixed_backend. Only the native search sees the soft deadline."""
    import reference11 as ref
    native = _invoke(target, jerk)
    if deadline is not None:
        def invoke(s, c, t, j, method, seed, remaining):
            cap = min(remaining, 1e3 * (deadline - ref.now()))
            if cap <= 0:
                info = np.zeros(8)
                info[6] = -10
                return None, info
            return native(s, c, t, j, method, seed, cap)
    else:
        invoke = native
    search = ref.search if invoke is ref.invoke else _copy(ref.search, invoke=invoke)
    return partial(search, method="wide", seed=ref.SPEC["draw_seeds"][0])


def gram(t):
    """Monomial integral matrices of jerk in the [c3,c4,c5] subspace."""
    k = np.array([6., 24., 60.])
    power = 1 + np.add.outer(np.arange(3), np.arange(3))
    return np.asarray(t)[:, None, None] ** power * (np.outer(k, k) / power)


def jerk_pair(c, t):
    """Separate physical units. Yaw polynomial coefficients are unwrapped."""
    high = c[:, 3:, :]
    j = np.einsum("nka,nkj,nja->a", high, gram(t), high)
    return j[0] + j[1], j[2]


def _operator(t, J):
    A = J[:, 3:, :].reshape(3 * len(t), -1)
    D = (gram(t) @ J[:, 3:, :]).reshape(A.shape).T
    K = D @ A
    return D, float(np.abs(K).sum(axis=1).max())


def _majorant(op, c, radius, reg, jerk):
    D, lipschitz = op
    grad = D @ c[:, 3:, :].reshape(-1, 3)
    grad[:, 2] *= radius
    rho = reg + jerk * lipschitz
    return rho, (-jerk / rho) * grad.ravel()


def adaptive(t, h):
    """Bounded per-contact surplus relaxation based on wall normal closure."""
    from solid11 import NX, NY, SEG, TIME
    normals = h[:, NX:NY+1]
    a = h[:, SEG] + h[:, TIME] / t[h[:, SEG].astype(int)]
    overlap = np.clip(2. - np.abs(a[:, None] - a[None, :]), 0., 1.)
    oppose = np.clip((-normals @ normals.T - .50) / .40, 0., 1.)
    return .138 - .044 * (overlap * oppose).max(axis=1)


def b4(mode="default", jerk=0.):
    """Instantiate once per task (reserve_correction in lift11.rescue)."""
    import margin11
    import reserve_qp11 as reserve
    import repair11 as repair
    if mode not in ("default", "high", "allow", "adaptive") or not (math.isfinite(jerk) and jerk >= 0):
        raise ValueError("invalid B4 proposal")
    walls = margin11.model("walls", Counter())
    if not jerk and mode != "adaptive":
        return {"default": walls, "high": reserve.high, "allow": reserve.allowance}[mode]

    # The affine response is immutable during a support stage. Recompute after
    # any insertion, reseed with a different J or change to segment durations.
    state = [None, None, None]

    def proposal(c, t, J, s, h, local, j):
        if not jerk:
            return repair.step(c, t, J, s, h, local, j=j)
        if local.yaw != 1 or local.mask != "all" or local.smooth:
            raise ValueError("unsupported scaling or additional prior")
        if state[0] is not J or not np.array_equal(state[1], t):
            state[:] = [J, t.copy(), _operator(t, J)]
        rho, prior = _majorant(state[2], c, s.radius, local.reg, jerk)
        adjusted = replace(local, reg=rho)
        if mode != "allow":
            return repair.step(c, t, J, s, h, adjusted, prior=prior, j=j)
        # Preserve the original regularizer of the common slack variable while
        # changing the coefficient of the normalized support variables.
        def solve(a, rhs, box, reg, sweeps):
            ratio = math.sqrt(rho / reg)
            a[:, -1] *= ratio
            box[-1] /= ratio
            z, dual, n = repair.solve_qp(a, rhs, box, rho, sweeps, np.append(prior, 0.))
            z[-1] *= ratio
            return z, dual, n
        return _copy(reserve.allowance, solve_qp=solve)(c, t, J, s, h, local, j)

    if mode == "default":
        return _copy(margin11.model, step=proposal)("walls", Counter())
    if mode == "high":
        return _copy(reserve.high, step=proposal)
    if mode == "allow":
        return proposal

    def corrected(c, t, J, s, h, conf, j):
        return proposal(c, t, J, s, h, replace(conf, target=adaptive(t, h)), j)
    return corrected


if __name__ == "__main__":
    if sys.argv[1:] != ["build"]:
        raise SystemExit("usage: smooth13.py build")
    print(build())
