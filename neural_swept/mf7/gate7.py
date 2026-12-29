from branch7 import *

lib7 = ct.CDLL(str(OUT / "bounds7.so"))
lib7.gate7.argtypes = [ptr, ct.c_int, arr, arr, ct.c_int, arr, ct.c_int, arr]
lib7.gate7.restype = None


class Gate:
    def __init__(self, st, s, mode):
        self.sc = st.sc
        self.s = s
        self.mode = mode
        self.base = Cache(self.sc, st.c, s, "coarse" if mode == 1 else "")
        self.last = None
        self.a = st.a

    def verify(self, c):
        s = self.s
        mode = self.mode
        n, q, t, o = self.sc
        if mode <= 1:
            return self.base.verify(c)
        assert (
            c.shape == (len(t), 6, 3)
            and c.dtype == float
            and c.flags.c_contiguous
            and np.isfinite(c).all()
        )
        s["checks"] += 1
        s["segments"] += len(t)
        if mode >= 5 and len(self.a):
            x = self.a[self.a[:, 8].argmin()]
            j = int(x[22])
            s["extra"] += 1
            d = native.witness6(world(n), c[j], t[j], x[7], o[int(x[0])])
            if d < 0.09:
                s["early"] += 1
                return np.tile([d, -1e6, 0, -1, 0], (len(t), 1))
        idx = np.ones(len(t), bool)
        v = np.zeros((len(t), 7))
        if self.last is not None and mode >= 6:
            old, p = self.last
            delta = (
                motion(c - old, t, self.base.R)
                if mode == 7
                else np.where((old == c).all((1, 2)), 0, np.inf)
            )
            re = p[:, 1] - delta - 1e-9 >= 0.09
            v[re, 1] = p[re, 1] - delta[re] - 1e-9
            v[re, 0] = p[re, 0] + delta[re] + 1e-9
            s["reuse"] += sum(re)
            idx = ~re
        if idx.any():
            part = np.empty((sum(idx), 7))
            lib7.gate7(world(n), len(part), c[idx], t[idx], len(o), o, mode, part)
            v[idx] = part
        s["depth"] = max(s["depth"], v[:, 2].max())
        s["early"] += int(v[:, 3].any())
        pending = (v[:, 1] < 0.09) & (v[:, 0] >= 0.09)
        s["pending"] += sum(pending)
        if pending.any() and not v[:, 3].any():
            s["extra"] += v[pending, 4].sum()
            v[pending, :5] = gate5(n, c[pending], t[pending], o)
        if mode >= 6:
            self.last = c.copy(), v[:, :2].copy()
        return v[:, :5]


def gates(job):
    split, i = job
    sc, m, _ = scene7(split, i)
    st = begin(sc, Counter())
    c = [st.c]
    for k in [0, 3, 8]:
        c.append(rollout(st, [k], Gate(st, Counter(), 1), Counter())[0].c)
    data = []
    n, q, t, o = sc
    audits = [gate5(n, z, t, o) for z in c]
    for mode in np.random.default_rng(i).permutation(8):
        s = Counter()
        gate = Gate(st, s, mode)
        for j, z in enumerate(c):
            before = s.copy()
            start = now()
            v = gate.verify(z)
            ms = elapsed(start)
            ref = audits[j]
            safe = v[:, 1].min() >= 0.09
            wrong = int(safe and ref[:, 1].min() < 0.09)
            # Only completed, certified rows may be used to compare tightness.
            mask = v[:, 1] >= 0.09
            assert (v[mask, 1] <= ref[mask, 0] + 1e-7).all()
            data.append(
                dict(
                    **m,
                    candidate=j,
                    gate=mode,
                    ms=ms,
                    queries=v[:, 4].sum() + s["extra"] - before["extra"],
                    wrong=wrong,
                    safe=int(safe),
                    ref=int(ref[:, 1].min() >= 0.09),
                    slack=(ref[mask, 0] - v[mask, 1]).mean() if mask.any() else "",
                    depth=s["depth"],
                    **{
                        k: s[k] - before[k]
                        for k in ["pending", "early", "reuse", "segments"]
                    }
                )
            )
    return data


if __name__ == "__main__":
    rows = [
        r
        for a in batch(
            "validation",
            [
                (s, i)
                for s in ["ID", "hard", "Combined"]
                for i in range(int(sys.argv[1]))
            ],
            gates,
        )
        for r in a
    ]
    save("validation", rows)
    for j in range(8):
        a = [x for x in rows if x["gate"] == j]
        print(
            j, *[np.mean([r[k] for r in a]) for k in ("ms", "queries", "wrong", "safe")]
        )
