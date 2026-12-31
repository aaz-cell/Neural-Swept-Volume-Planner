"""Optional dynamic tangent constraints and smoothing for contact exchange."""

from solid11 import *


@functools.lru_cache(maxsize=64)
def derivative_maps(ts):
    t = np.asarray(ts)
    sample = t[:, None] * np.linspace(0.0, 1.0, 17)
    return tuple(basis(sample, j) for j in [1, 2])


def dynamics(c, t, J, s):
    # Linearize the norm at the most loaded point per segment and direction.
    # Final test always recomputes MF10's 65-node quantities.
    A = []
    b = []
    for M, vmax, wmax in zip(derivative_maps(tuple(t)), [1.25, 1.55], [2.1, 4.5]):
        u = M @ c
        for angular, limit in [(False, vmax), (True, wmax)]:
            v = (
                abs(u[:, :, 2])
                if angular
                else np.sqrt(u[:, :, 0] ** 2 + u[:, :, 1] ** 2)
            )
            ids = np.flatnonzero(v.max(1) > 0.82 * limit)
            if not len(ids):
                continue
            k = v[ids].argmax(1)
            value = v[ids, k]
            f = np.zeros((len(ids), 3))
            if angular:
                f[:, 2] = -np.sign(u[ids, k, 2]) / s.radius
            else:
                f[:, :2] = -u[ids, k, :2] / value[:, None]
            W = (M[ids, k, None, :] @ J[ids])[:, 0]
            A.append((W[:, :, None] * f[:, None]).reshape(len(ids), -1))
            b.append(value - 0.97 * limit)
    return A, b


def smoothing(c, t, J, s, scale=0.5):
    # One damped discrete diffusion step, acting on knot coordinates, not coefficients.
    knot = np.vstack((c[:, 0], basis(t[-1]) @ c[-1]))
    z = 0.5 * (knot[:-2] + knot[2:]) - knot[1:-1]
    return (z * [scale, scale, 0.7 * s.radius * scale]).ravel()
