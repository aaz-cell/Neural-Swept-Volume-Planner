from net10 import *


def trial(job):
    k, method = job
    reverse = k % 2
    rng = np.random.default_rng(99000 + k)
    name = names[(k // 2) % 6]
    o = rng.uniform([-0.25, -0.15], [0.25, 0.15], (3, 2))
    rows = []
    track = []
    attempts = [0, 0.7, -0.7, 1.1, -1.1, 1.5, -1.5]
    for offset in attempts:
        a = np.arctan2(offset, 1.8)
        q = np.array(
            [
                [-1.8, 0, 0],
                [-1.8, 0, a],
                [0, offset, a],
                [0, offset, -a],
                [1.8, 0, -a],
                [1.8, 0, 0],
            ]
        )
        q[:, 2] += reverse * np.pi
        t = np.full(5, 5.0)
        c = np.zeros((5, 6, 3))
        c[:, 0] = q[:-1]
        c[:, 3:] = (
            np.diff(q, axis=0)[:, None]
            * np.array([10 / 125, -15 / 625, 6 / 3125])[None, :, None]
        )
        sc = name, q, t, o
        if not offset and method == "C5":
            st = State(sc, c, events(name, c, t, o, 10))
            if vio(st.a):
                y = forecast(st, "C5", 1001, Counter())[0][1::3].sum()
                if y < 0:
                    attempts[1:] = [-v for v in attempts[1:]]
        m = evaluate5(sc, c, Counter())
        rows.append(
            dict(id=k, name=name, reverse=reverse, offset=offset, ref=reason(m), **m)
        )
        if reason(m) != "ok":
            continue
        replay(sc, State(sc, c, events(name, c, t, o, 10)))
        x = q[0].copy()
        x += rng.normal(0, [0.008, 0.008, 0.012])
        dt = 0.025
        wheels = np.zeros(2)
        times = np.arange(0, 25, dt)
        idx = (times / 5).astype(int)
        u = times % 5
        ref = (basis(u)[:, None] @ c[idx])[:, 0]
        vel = (basis(u, 1)[:, None] @ c[idx])[:, 0]
        real = []
        for j, (r, v) in enumerate(zip(ref, vel)):
            real.append(x.copy())
            e = rot(-x[2]) @ (r[:2] - x[:2])
            speed = v[:2] @ rot(r[2])[:, 0]
            yaw = r[2] - x[2]
            omega = v[2] + 3 * yaw + 3 * speed * e[1]
            req = speed + 2 * e[0] + np.array([-0.22, 0.22]) * omega
            nxt = np.clip(wheels + np.clip(req - wheels, -0.9 * dt, 0.9 * dt), -1, 1)
            speed = nxt.mean()
            omega = (nxt[1] - nxt[0]) / 0.44
            track.append(
                dict(
                    id=k,
                    t=times[j],
                    x=x[0],
                    y=x[1],
                    yaw=x[2],
                    rx=r[0],
                    ry=r[1],
                    ryaw=r[2],
                    error=np.linalg.norm(e),
                    heading=abs(yaw),
                    omega=omega,
                    acc=(speed - wheels.mean()) / dt,
                    left=nxt[0],
                    right=nxt[1],
                    saturated=int(np.any(abs(req) > 1)),
                )
            )
            x[:2] += (
                dt
                * speed
                * np.sinc(omega * dt / (2 * np.pi))
                * rot(x[2] + omega * dt / 2)[:, 0]
            )
            x[2] += omega * dt
            wheels = nxt
        real = np.array(real + [x])
        pts = sh.points((o[None] - real[:, None, :2]) @ rot(real[:, 2]))
        poly = sh.Polygon(partition(name)[0])
        distance = sh.distance(poly.boundary, pts) * np.where(
            sh.contains(poly, pts), -1, 1
        )
        R = np.linalg.norm(partition(name)[0], axis=1).max()
        lb = distance.min() - (1 + R * 2 / 0.44) * dt / 2 - 1e-8
        err = np.linalg.norm(x[:2] - q[-1, :2])
        rows[-1].update(
            executed_min=distance.min(),
            executed_lower=lb,
            endpoint=err,
            heading_error=abs(x[2] - q[-1, 2]),
            status=(
                "witness"
                if distance.min() < 0.09
                else (
                    "unresolved"
                    if lb < 0.09
                    else (
                        "tracking"
                        if err > 0.05 or abs(x[2] - q[-1, 2]) > 0.05
                        else "pass"
                    )
                )
            ),
        )
        break
    for data in [rows, track]:
        for r in data:
            r["method"] = method
    return rows, track


if __name__ == "__main__":
    a = runbatch(
        "drive", [(i, m) for i in range(200, 248) for m in ["geo", "C5"]], trial
    )
    write("drive", [r for v, _ in a for r in v])
    write("tracking", [r for _, v in a for r in v])
