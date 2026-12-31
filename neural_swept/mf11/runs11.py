"""11.72. Exact, pose-local row-run reduction, compared on identical paths."""

from cell11 import *
from fused11 import fn
from data7 import coeff
from maps10 import rot

lib = ct.CDLL(str(OUT / "runs11.so"))
runs = lib.runs11
runs.argtypes = fn.argtypes
runs.restype = I
direct = lib.rows11
direct.argtypes = [P, I, I, D, P, I, P, I, P]
direct.restype = I


class Runs(Fused):
    binding = staticmethod(runs)


class Light(Corners):
    binding = staticmethod(runs)


class Retry(Hybrid):
    binding = staticmethod(runs)


def test_rows():
    pin()
    shapes()
    rng = np.random.default_rng(117201)
    result = []
    for i in range(150):
        shape = ["rect", "long", "chisel11", "recess11", "circle", "L", "U", "hook"][
            i % 8
        ]
        b = arr(partition(shape)[0])
        pitch = float(rng.choice([0.01, 0.025, 0.05, 0.15, 0.30, 0.75]))
        a = rng.random((68, 103)) < rng.choice([0.0, 0.02, 0.25, 0.7])
        if i % 3 == 0:
            a *= False
            a[34, 10:90] = True
            a[34, 47:53] = False
            a[3:33, 53:72] = True
        g = Grid(a, pitch).setup()
        p = arr(
            rng.uniform(
                [-0.1, -0.1, -7.0],
                [g.size[0] + 0.1, g.size[1] + 0.1, 7.0],
                size=(200, 3),
            )
        )
        occ = np.ascontiguousarray(a, dtype=np.uint8)
        d = np.empty(len(p))
        assert (
            direct(ptr(occ), *a.shape, g.r, ptr(b), len(b), ptr(p), len(p), ptr(d)) == 1
        )
        truth = g.distances(b, p)
        err = abs(d - truth).max()
        assert err < 1.0e-10, (i, shape, err)
        result.append(
            dict(
                i=i,
                shape=shape,
                pitch=pitch,
                n=len(p),
                max_error=err,
                clear=int((truth >= SAFE).sum()),
            )
        )
    write(OUT / "runs_tests.csv", result)
    print("row poses", sum(v["n"] for v in result), max(v["max_error"] for v in result))


def same():
    pin()
    shapes()
    records = []
    for split, tag in [("ros2", "cell_ros2"), ("fine", "cell_fine")]:
        accepted = group(
            [r for r in read(OUT / (tag + ".csv")) if int(r["success"])], "archive"
        )
        for i, g, items in dataset(split):
            group_name = f"accepted_{i}.npz"
            samples = [
                (m["uid"], "input", coeff(sc[1], sc[2]), sc[2], sc[0])
                for m, sc in items
                if sc is not None
            ]
            with np.load(OUT / tag / group_name, allow_pickle=False) as data:
                for r in accepted.get((group_name,), []):
                    key = r["record"]
                    samples.append(
                        (
                            r["uid"],
                            r["method"],
                            data[key + "_c"],
                            data[key + "_t"],
                            r["name"],
                        )
                    )
            for uid, m, c, t, name in samples:
                b = partition(name)[0]
                rec = dict(uid=uid, method=m, name=name, split=split)
                for label, cls in [("one", Fused), ("row", Runs)][
                    :: 1 if len(records) % 2 else -1
                ]:
                    start = now()
                    h = cls(g)
                    status, low, high, n = h.review_trajectory(b, c, t)
                    rec.update(
                        {
                            label + "_" + k: v
                            for k, v in dict(
                                ms=ms(start),
                                code=status,
                                lo=low,
                                hi=high,
                                n=n,
                                poses=h.n,
                                pairs=h.pairs,
                                cells=h.cells,
                            ).items()
                        }
                    )
                for k in ["lo", "hi", "code", "n", "poses"]:
                    a, d = rec["one_" + k], rec["row_" + k]
                    assert a == d or (k in ["lo", "hi"] and abs(a - d) < 1.0e-10), rec
                records.append(rec)
    write(OUT / "runs_checks.csv", records)
    for key, x in group(records, "split", "one_code").items():
        print(
            key,
            len(x),
            *[
                np.mean([r[k] for r in x])
                for k in ("one_ms", "row_ms", "one_pairs", "row_pairs")
            ],
        )


def run(g, sc, name, key, cap):
    methods = {
        "regular": Fused,
        "row": Runs,
        "corners": Corners,
        "light": Light,
        "retry": Retry,
    }
    return window(g, sc, name, "axial", cap, review=methods[key])


def study_runs(split):
    ext = {"source": fine, "population": 72} if split == "fine" else {}
    paired11.compare(
        "runs_" + split,
        split,
        False,
        ["regular", "row", "corners", "light", "retry"],
        35.0,
        117202,
        run,
        more,
        stamp=dict(physical_grid=True, tolerance=1.0e-10),
        **ext,
    )


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if k == "test":
            test_rows()
        elif k == "same":
            same()
        else:
            study_runs(k)
