"""Tighten optimistic angular connectivity without refining a whole SE(2) atlas.
A cut requires a complete spatial cover of an exact angular section. It
removes orientation-transition edges only; no centre sample can delete a pose.
"""

from kin_bound11 import *
from atlas11 import NEAR
from scipy.ndimage import label
from solid11 import Solid


def section(g, b, angle, s=None, tolerance=1.0e-6, layers=17):
    # The whole closed unit square [3,4]^2 on a 7x7 chart.
    p = np.full((1, 2), 3.5)
    nodes = 0
    max_upper = 0.0
    err = 0.0
    for level in range(layers):
        pose = np.c_[p, np.full(len(p), angle)]
        exact = g.distances(b, pose)
        if s is not None:
            sample = np.maximum(s.query(pose, 0.5)[:, 0], 0.0)
            err = max(err, np.max(abs(sample - np.minimum(0.5, exact))))
            assert err < 1.0e-8
        nodes += len(p)
        h = 0.5 ** (level + 1)
        upper = exact + np.sqrt(2.0) * h + tolerance
        max_upper = max(max_upper, upper[upper < SAFE].max(initial=0.0))
        if upper.max() < SAFE:
            return dict(
                status="forbidden", level=level, nodes=nodes, bound=max_upper, error=err
            )
        if exact.max() >= SAFE:
            return dict(
                status="open", level=level, nodes=nodes, point=exact.max(), error=err
            )
        p = (
            p[upper >= SAFE, None, :]
            + np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]) * (h * 0.5)
        ).reshape(-1, 2)
    return dict(status="unknown", nodes=nodes, error=err)


def angular_planes(name, k):
    b = partition(name)[0]
    rows = []
    cuts = {}
    for turn in range(4):
        # Rotate only the canonical orthogonal elbow and inner corner.
        loc = np.array([[0, -1], [1, 0], [-1, 1]], int)
        for i in range(turn):
            loc = np.stack((loc[:, 1], -loc[:, 0]), axis=1)
        mask = sum(1 << NEAR.index(tuple(p)) for p in loc)
        occ = np.zeros((7, 7), bool)
        occ[3 + loc[:, 0], 3 + loc[:, 1]] = True
        g = Grid(occ, 1.0).setup()
        s = Solid(b, g, gate=1)
        for offset in (35.0, 55.0):
            for j in range(4):
                i = int(np.floor(k * (offset + 90 * j) / 360))
                a = (i + 0.5) * 2 * np.pi / k
                r = section(g, b, a, s)
                if r["status"] == "forbidden":
                    cuts.setdefault(mask, set()).add(i)
                rows.append(
                    dict(
                        shape=name,
                        turn=turn,
                        pattern=mask,
                        k=k,
                        bin=i,
                        degrees=np.rad2deg(a),
                        **r,
                    )
                )
    return rows, cuts


def slices(mask, breaks):
    # The yaw sectors have closed common endpoints. No continuous feasible
    # curve can cross the removed planes, even at a tile boundary.
    n = mask.shape[2]
    cuts = sorted(breaks)
    lab = np.zeros(mask.shape, np.int32)
    total = 0
    if not cuts:
        raise ValueError("requires at least one forbidden section")
    for low, high in zip(cuts, cuts[1:] + [cuts[0] + n]):
        ix = np.arange(low + 1, high + 1) % n
        l, v = label(mask[:, :, ix])
        l[l > 0] += total
        lab[:, :, ix] = l
        total += v
    return lab, total


class CutAtlas(Atlas):
    def __init__(self, name, f, k):
        super().__init__(name, f, k, origin_marker=True)
        self.checks, self.blockers = angular_planes(name, k)

    def pattern(self, i):
        i = int(i)
        disjoint = set(j for m, ls in self.blockers.items() if (i & m) == m for j in ls)
        if not disjoint:
            return super().pattern(i)
        if i not in self.recent:
            lab, n = slices((self.masks & i) == 0, disjoint)
            self.recent[i] = lab
            if len(self.recent) > min(40, max(2, 15_000_000 // lab.size)):
                self.recent.popitem(last=False)
            if i not in self.ports:
                self.ports[i] = (
                    n,
                    lab[0].copy(),
                    lab[-1].copy(),
                    lab[:, 0].copy(),
                    lab[:, -1].copy(),
                )
        return self.recent[i]


def run(f=48, k=256, parts=12):
    a = CutAtlas("U", f, k)
    print(a.blockers, flush=True)
    write(OUT / f"sections_{k}.csv", a.checks)
    ids = {
        r["uid"]
        for r in read(OUT / "within_summary.csv")
        if r["original"] == "0" and r["name"] == "U"
    }
    rows = []
    bank = {}
    for job in old.spec():
        if not any(u.startswith(f"{job[0]}.{job[1]}.") for u in ids):
            continue
        g, ts = load(job)
        for m, sc in ts:
            uid = key(m)
            if uid not in ids:
                continue
            trace = []
            ep = sc[1][[0, -1]]
            T = sc[2].sum()
            tic = time.perf_counter()
            lower, n, e = relaxed(a, g, ep, T, parts, bank, trace=trace)
            upper = T * 1.250003
            r = dict(
                uid=uid,
                f=f,
                k=k,
                parts=parts,
                lower=lower,
                upper=upper,
                negative=int(lower > upper + 0.001),
                elapsed=time.perf_counter() - tic,
                nodes=n,
                arcs=e,
            )
            print(uid, lower, upper, flush=True)
            rows.append(r)
            if trace:
                write(
                    OUT / "fiber" / f"{uid}_{f}_{parts}.csv",
                    [dict(x=a0, y=b, xhi=c, yhi=d) for a0, b, c, d in trace],
                )
    assert len(rows) == len(ids)
    hit = {r["uid"] for r in read(OUT / "overlap.csv") if r["status"] == "proved"}
    assert not hit & {r["uid"] for r in rows if r["negative"]}
    write(OUT / f"fiber_{f}_{k}_{parts}.csv", rows)


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
