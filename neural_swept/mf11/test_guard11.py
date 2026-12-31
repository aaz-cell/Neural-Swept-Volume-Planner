"""The L-BFGS line search once exceeded the numeric range on this input.

The guard remains unconditional. On a different compiler it need not be
reached. There is no expectation that this specific instance must fail.
"""

from clock11 import dataset
from exchange11 import cfg
import reference11
from reserve_qp11 import control, attempt
from protocol import OUT, dump


def guard():
    case = "e5.warehouse-20-40-10-2-1.map.740.rect.80"
    for _, g, tasks in dataset("even5"):
        for meta, sc in tasks:
            if sc is None or meta["uid"] != case:
                continue
            args = dict(method="wide", seed=reference11.SPEC["draw_seeds"][0])
            r, p = reference11.search(g, sc, cfg("fast_bridge", cap=1000.0), **args)
            if r.get("exit_code") == -1111:
                assert r["reason"] == "invalid_trial" and p is None and not r["success"]
            name = sc[0]
            arm = "refine_wide_joint"
            x, sol = attempt(g, sc, name, arm, 1000.0)
            if sol is not None:
                assert x["veto_code"] == "ok" and x["integer_code"] == 1
                control(g, sc, name, arm, x, sol)
                assert x["success"] and not x["wrong"]
            else:
                assert not x["success"]
            data = dict(
                uid=case,
                diagnostic_only=True,
                solver=r["reason"],
                calls=r["inner"],
                status=r.get("exit_code"),
                intermediate=x.get("initial"),
                whole=x["reason"],
            )
            dump(OUT / "numeric_guard.json", data)
            print(data)
            return
    raise ValueError("fixture not found in the frozen fifth-query inputs")


if __name__ == "__main__":
    guard()
