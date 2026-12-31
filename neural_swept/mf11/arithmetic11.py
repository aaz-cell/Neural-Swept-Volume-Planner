"""Intervals vs exact rationals for polynomial data, 60-place trig comparisons.
The cross-check is a test, not part of the arithmetic proof.
"""

from test_dyadic import machin, simple, F
import dyadic11 as cert
from dyadic11 import *
import mpmath
import math


def compare():
    machin()
    trial = ct.CDLL(str(OUT / "arith11.so"))
    trig = trial.trig_test11
    trig.argtypes = [L, P]
    trig.restype = I
    basis = trial.basis_test11
    basis.argtypes = [P, D, I, P]
    basis.restype = I
    check = trial.dyadic11
    check.argtypes = native.argtypes
    check.restype = I
    cert.native = check
    simple()
    rng = np.random.default_rng(115402)
    mp = mpmath.mp
    mp.dps = 60
    scale = 2**40
    raw = list(rng.integers(-(2**55), 2**55, 1500))
    for k in [-5000, -5, -3, -2, -1, 0, 1, 2, 3, 4, 5000]:
        for i in range(-4, 5):
            raw.append(int(k * mp.pi / 4 * scale) + i)
    out = np.zeros(4, np.int64)
    max_width = 0
    for a in raw:
        z = int(a)
        assert trig(z, out.ctypes.data)
        x = mp.mpf(z) / scale
        for r, l, h in [(mp.sin(x), out[0], out[1]), (mp.cos(x), out[2], out[3])]:
            assert int(l) <= r * scale <= int(h), (z, out, r)
            max_width = max(max_width, (h - l) / scale)
    result = np.zeros((6, 3, 2), np.int64)
    checks = 0
    for i in range(112):
        T = float(np.exp(rng.uniform(-4, 3)))
        c = rng.normal(size=(6, 3)) / max(1, T) ** np.arange(6)[:, None]
        if i % 8 == 0:
            c[i % 6, 0] = np.nextafter(0.0, 1.0)
        if i % 6 == 0:
            c[:, 2] = 0.0
        for der in range(3):
            assert basis(c.ctypes.data, T, der, result.ctypes.data)
            for j in range(3):
                for k in range(6):
                    v = sum(
                        F(float(c[h + der, j]))
                        * F(T) ** h
                        * F(math.factorial(h + der), math.factorial(h))
                        * F(math.comb(k, h), math.comb(5, h))
                        for h in range(min(k + 1, 6 - der))
                    )
                    l, h = map(int, result[k, j])
                    assert l <= v * scale <= h
                    checks += 1
    payload = dict(
        trigonometric_values=2 * len(raw), max_width=max_width, rational_bounds=checks
    )
    print(payload)
    dump(OUT / "arithmetic.json", payload)


if __name__ == "__main__":
    compare()
