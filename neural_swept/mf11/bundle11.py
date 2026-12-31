"""Supporting face exchange near non-unique rigid-body contacts."""

from solid11 import *


def faces(s, c, h, near=0.063):
    if not len(h):
        return h
    t = basis(h[:, TIME])
    p = (t[:, None] @ c[h[:, SEG].astype(int)])[:, 0]
    x = np.cos(p[:, 2])
    y = np.sin(p[:, 2])
    u, v = s.body.T
    X = x[:, None] * u - y[:, None] * v
    Y = y[:, None] * u + x[:, None] * v
    nx, ny = h[:, NX, None], h[:, NY, None]
    offset = nx * (p[:, 0, None] - h[:, OX, None]) + ny * (
        p[:, 1, None] - h[:, OY, None]
    )
    gap = X * nx + Y * ny + offset
    torque = X * ny - Y * nx
    # Do not replace an actual nonconvex pocket by an invalid supporting plane.
    # Nearby vertices are additional linear rows at the same time, never new
    # distance witnesses or verification certificates.
    valid = gap.min(1) >= h[:, 0] - 1e-8
    mask = (
        (gap <= h[:, 0, None] + near)
        & (abs(torque - h[:, YAW, None]) > 1e-6)
        & valid[:, None]
    )
    i, j = np.nonzero(mask)
    if not len(i):
        return h
    # The two most different yaw moments suffice at exact ties. For near ties
    # this is a working set, not a convexification theorem.
    take = np.zeros_like(mask)
    for sign in (-1.0, 1.0):
        k = np.where(mask, sign * torque, -np.inf).argmax(1)
        take[np.arange(len(k)), k] = True
    i, j = np.nonzero(mask & take)
    a = h[i].copy()
    a[:, 0] = gap[i, j]
    a[:, YAW] = torque[i, j]
    a[:, BX] = p[i, 0] + X[i, j]
    a[:, BY] = p[i, 1] + Y[i, j]
    return np.vstack((h, a))


def test():
    g = Grid(np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]], bool), 1).setup()
    s = Solid(partition("rect")[0], g)
    q = np.array([[1.505, 1.5, 0.0]] * 3)
    t = np.ones(2)
    c = coeff(q, t)
    h = s.query(q[1], 0.12)
    h[:, SEG] = 0
    h[:, TIME] = 1.0
    assert h[0, ENTITY] == 5
    z = faces(s, c, h, near=0.001)
    assert min(z[:, YAW]) < -0.29 and max(z[:, YAW]) > 0.29
    for yaw in [-1.0, 1.0]:
        step = 1e-6 * np.array([0.1, 0.05, yaw])
        real = s.query(q[1] + step, 0.12)[0, 0]
        pred = min(z[:, 0] + z[:, [NX, NY, YAW]] @ step)
        assert abs(real - pred) < 1e-10, (real, pred)
    print("parallel support derivatives match both one-sided distances")


if __name__ == "__main__":
    test()
