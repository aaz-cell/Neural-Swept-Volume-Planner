"""Global lower bounds on path length by a deliberately oversized travel region.

11.64. A portal distance estimate in a time-restricted ellipse only applies
inside that ellipse. Certify a global distance lower bound by capping the
potential at the cost of leaving the ellipse.
"""

from outer_length11 import *


def test():
    # Call the same integer checker with 80, 120 metres of travel.
    pin()
    focus = {
        r["uid"]: r for r in read(OUT / "exclusion_times.csv") if int(r["excluded"])
    }
    rows = []
    for j in old.spec():
        if not any(k.startswith(f"{j[0]}.{j[1]}.") for k in focus):
            continue
        g, items = load(j)
        covers = [IntegerCover(j[2], 24, 128)]
        if j[2] == "U":
            covers.append(IntegerCover(j[2], 24, 128, [0.0, -0.0101]))
        for m, sc in items:
            uid = key(m)
            if uid not in focus:
                continue
            limit = int(focus[uid]["cap"])
            for A in covers:
                for L in (80, 120):
                    # Replace only the length of the analysis region. No input
                    # trajectory, timing or label for the original task changes.
                    T = Fraction(L * 100000, 125001)
                    work = (sc[0], sc[1], [T], sc[3])
                    r, z = prove(g, work, A, 6)
                    assert z["cap"] >= L * S
                    y = np.minimum(z["potential"], L * S)
                    assert y[0] == 0 and (y[z["v"]] <= y[z["u"]] + z["w"]).all()
                    lower = int(y[3])
                    mode = "material" if A is covers[0] else "near"
                    row = dict(
                        uid=uid,
                        extent=L,
                        cap=limit,
                        unit=S,
                        length_ticks=lower,
                        mode=mode,
                        excluded=int(lower > limit),
                        lower_m=lower / S,
                        online_allowance=limit / S,
                        connected=r["connected"],
                        vertices=r["nodes"],
                        edges=r["edges"],
                    )
                    print(row, flush=True)
                    rows.append(row)
                    z.update(potential=y, cap=L * S)
                    buf = io.BytesIO()
                    np.savez_compressed(buf, **z)
                    atomic(OUT / "detours" / (uid + f"_{mode}_{L}.npz"), buf.getvalue())
    assert len(rows) == 12
    write(OUT / "detours.csv", rows)


if __name__ == "__main__":
    test()
