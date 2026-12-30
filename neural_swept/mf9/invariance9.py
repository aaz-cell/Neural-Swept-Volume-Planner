from core9 import *
from branch7 import fixed


def run():
    rows = []
    for k in range(20):
        sc, _, _ = scene7("hard", k)
        name, q, t, o = sc
        body = partition(name)[0]
        if not sh.Polygon(body).exterior.is_ccw:
            body = body[::-1].copy()
        st = begin(sc, Counter())
        x = encode(*compact(st))
        w = weights8(801)
        base = gate5(name, st.c, t, o)
        for mode in ["roll", "dense", "scale"]:
            fac = 1.25 if mode == "scale" else 1.0
            p = body * fac
            if mode == "roll":
                p = np.roll(p, 1, 0)
            if mode == "dense":
                p = np.stack([p, (p + np.roll(p, -1, 0)) / 2], axis=1).reshape(-1, 2)
            n = mode + name
            SHAPES[n] = (p, SHAPES[name][1] * fac)
            partition(n)
            new = n, q * [fac, fac, 1], t * fac, o * fac
            other = begin(new, Counter())
            distances = gate5(n, other.c, new[2], new[3], delta=0.09 * fac)
            assert (
                np.max(
                    abs(
                        other.c * fac ** np.arange(6)[None, :, None] / [fac, fac, 1]
                        - st.c
                    )
                )
                < 1e-7
            )
            # Under time dilation by fac, linear speed is unchanged, acceleration and
            # angular velocity divide by fac, angular acceleration divides by fac².
            dv = abs(
                fixed(
                    new,
                    other.c,
                    np.column_stack([st.a[:, :7], st.a[:, 7] * fac, st.a[:, 8:]]),
                )
                / fac
                - fixed(sc, st.c, st.a)
            ).max()
            assert dv < 1e-7
            err = (
                np.max(abs(infer(w, x) - infer(w, encode(*compact(other)))))
                if mode != "scale" and len(other.a)
                else None
            )
            rows.append(
                dict(
                    k=k,
                    mode=mode,
                    distance=dv,
                    network=err,
                    geometry_agree=int(
                        (base[:, 1].min() >= 0.09)
                        == (distances[:, 1].min() >= 0.09 * fac)
                    ),
                )
            )
    write("invariance", rows)


if __name__ == "__main__":
    run()
