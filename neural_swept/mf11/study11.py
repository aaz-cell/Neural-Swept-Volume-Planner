"""Serial, pinned protocol runner. Inputs frozen before reading any confirm outcome."""

from trial11 import *
import synthetic11, routes, run11
import contextlib


def point_set(split):
    methods = PLAN["synthetic"]
    manifest = read(OUT / (split + "_manifest.csv"))
    for r in manifest:
        sc, _ = synth(split, int(r["index"]))
        assert scene_hash(sc) == r["sha256"]
    startup(methods)
    results = synthetic11.run(
        "eval_" + split, methods, split, PLAN["split_counts"][split]
    )
    assert {x["uid"] for x in results} == {x["uid"] for x in manifest}


def budgets(dataset):
    if dataset == "points":
        methods = [
            "B2",
            "B5",
            "C6",
            "fast_base",
            "fast_bandcoarse-2",
            "fast_policy1-1101",
        ]

        # First 240, not selected by any planner's success.
        def trial(tag, **kw):
            synthetic11.run(tag, methods, "independent", 240, **kw)

    elif dataset == "grid":
        # Query units for an MF10 point and a full grid stencil are not equal.
        # Use the same distance primitive for the constrained comparison.
        methods = ["fast_base", "fast_bandcoarse-2", "fast_policy1-1101"]

        def trial(tag, **kw):
            run11.public(tag, methods, "dev", **kw)

    else:
        raise KeyError(dataset)
    startup(methods)
    for v in PLAN["controls"]["steps"]:
        trial(f"{dataset}_k{v}", cap=np.inf, steps=v)
    for v in PLAN["controls"]["queries"]:
        trial(f"{dataset}_q{v}", cap=np.inf, steps=8, quota=v)
    for v in PLAN["controls"]["deadline_ms"]:
        trial(f"{dataset}_t{v}", cap=v, steps=8)


def execute(k):
    start = now()
    print("stage", k, time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)
    with (OUT / "logs" / (k + ".log")).open("a", buffering=1) as log:
        with contextlib.redirect_stdout(log):
            print("resume", time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)
            if k == "regression":
                run11.public(k, PLAN["local_public"], "all")
            elif k.startswith("extra_"):
                methods = json.loads((D / "support11.json").read_text())["methods"]
                if k == "extra_original":
                    run11.public(k, methods, "all")
                else:
                    external(k[6:], methods, k)
            elif k == "route_front":
                routes.run(k, ["halt", "still", "turn"], "all", 500)
            elif k.startswith("budget_"):
                budgets(k[7:])
            elif k.startswith("eval_"):
                if k[5:] in PLAN["split_counts"]:
                    point_set(k[5:])
                else:
                    external(k[5:])
            else:
                raise KeyError(k)
    print("done", k, "seconds", round(now() - start, 1), flush=True)


if __name__ == "__main__":
    assert pin() == int(os.getenv("MF11_CPU", "8")), os.sched_getaffinity(0)
    check_lock()
    for name in sys.argv[1:]:
        execute(name)
