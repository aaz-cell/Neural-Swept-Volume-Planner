"""11.82. Isolate a shared time tree in the all-gates timing protocol."""

from oneclock11 import *
from nest11 import shared
from protocol import *
from unittest.mock import patch


def call(g, sc, name, method, cap):
    return execute(g, sc, name, "gate", cap, verification=method)


def integration():
    from entry11 import footprint, World

    name = footprint([[-0.28, -0.22], [0.28, -0.22], [0.28, 0.22], [-0.28, 0.22]])
    a = np.zeros((14, 18), bool)
    a[7, 8] = True
    world = World(a, 1.0)
    q = np.linspace([4.5, 7.24, 0.0], [12.5, 7.24, 0.0], 9)
    t = np.full(8, 2.6)

    def run():
        return world.repair(name, q, t, cap_ms=500.0, review="nested")

    with patch("nest11.shared", return_value=("unresolved", {})):
        ref = run()
        assert ref.plan is None and ref.stats["reason"] == "veto_unresolved"
    passed = run()
    assert (
        passed.plan is not None
        and passed.stats["veto_code"] == "ok"
        and passed.stats["veto_polygons"] > 0
    )
    print("Nested refusal and positive controls passed.")


def study(split):
    names = ["checked", "shared"]
    paired11.compare(
        "together_" + split,
        split,
        False,
        names,
        35.0,
        118203,
        call,
        control,
        stamp=dict(
            subject="gate",
            inside=["continuous", "dense", "integer", "GEOS", "hybrid"],
            legacy_replayed=True,
        ),
        **({"population": SPEC["counts"][split]} if split in SPEC["counts"] else {}),
    )


def regression():
    from fused11 import problems

    pin()
    known = group(
        [r for r in read(OUT / "dual_full.csv") if int(r["success"])], "archive"
    )
    out = []
    for i, job in enumerate(old.spec()):
        fn = OUT / "shared_replay" / f"replay_{i}.csv"
        if not fn.exists():
            g, tasks = problems(job)
            b = partition(job[2])[0]
            plans = [
                (key(m), "initial", coeff(sc[1], sc[2]), sc[2])
                for m, sc in tasks
                if sc is not None
            ]
            label = f"accepted_{i}.npz"
            with np.load(OUT / "dual_full" / label, allow_pickle=False) as data:
                for r in known[label,]:
                    k = r["record"]
                    c, t = data[k + "_c"], data[k + "_t"]
                    assert (
                        hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
                        == r["coef_sha"]
                    )
                    plans.append((r["uid"], r["method"], c, t))
            part = []
            for u, method, c, t in plans:
                status, rec = shared(g, b, c, t)
                if method == "initial" and status == "ok":
                    assert certify(g, b, c, t)[0] == "ok"
                    old.audit_grid(g, b, c, t)
                part.append(dict(uid=u, method=method, code=status, **rec))
            if part:
                write(fn, part)
        if fn.exists():
            out += read(fn)
    refs = {
        (r["uid"], r["method"]): r["code"] for r in read(OUT / "veto_regression.csv")
    }
    d = collections.Counter()
    assert len(refs) == len(out)
    for r in out:
        k = refs.pop((r["uid"], r["method"]))
        d[k, r["code"]] += 1
        if k != "ok":
            assert r["code"] != "ok"
    assert not refs
    print("Shared verification", d, sum(int(x.get("fallback") or 0) for x in out))
    write(OUT / "shared_replay.csv", out)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if k == "test":
            integration()
        elif k == "regression":
            regression()
        else:
            study(k)
