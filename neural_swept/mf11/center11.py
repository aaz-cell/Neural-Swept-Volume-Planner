"""Use an interior-excluded reference point to tighten translation bounds for U."""

from kin_bound11 import *


def study(f=48, k=256, degree=12):
    pin()
    selected = {
        r["uid"]
        for r in read(OUT / "within_summary.csv")
        if r["original"] == "0" and r["name"] == "U"
    }
    a = Atlas("U", f, k, origin_marker=True)
    print(f, k, a.self_upper, flush=True)
    candidates = []
    bank = {}
    for j in old.spec():
        if not any(u.startswith(f"{j[0]}.{j[1]}.") for u in selected):
            continue
        g, t = load(j)
        for m, sc in t:
            uid = key(m)
            if uid not in selected:
                continue
            ep = sc[1][[0, -1]]
            T = sc[2].sum()
            tic = time.perf_counter()
            v, n, e = relaxed(a, g, ep, T, degree, bank)
            high = T * 1.250003
            d = dict(
                uid=uid,
                f=f,
                k=k,
                parts=degree,
                lower=v,
                upper=high,
                incompatible=int(v > high + 0.001),
                central=a.self_upper,
                nodes=n,
                arcs=e,
                elapsed=time.perf_counter() - tic,
            )
            print(d, flush=True)
            candidates.append(d)
    assert len(candidates) == len(selected)
    ok = {r["uid"] for r in read(OUT / "overlap.csv") if r["status"] == "proved"}
    assert not {r["uid"] for r in candidates if r["incompatible"]} & ok
    write(OUT / f"origin_{f}_{k}_{degree}.csv", candidates)


if __name__ == "__main__":
    study(*map(int, sys.argv[1:]))
