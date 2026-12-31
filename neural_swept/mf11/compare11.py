from protocol import *
from stats11 import paired


def common(tag, base):
    data = read(OUT / (tag + ".csv"))
    by = {k[0]: v for k, v in group(data, "method").items()}
    rows = []
    for m, v in sorted(by.items()):
        stat = paired(v, by[base], reps=2000)
        rows.append(stat)
        print(
            m,
            stat["ok"],
            stat["win"],
            stat["loss"],
            *[
                round(stat["common_" + k] / max(1.0e-10, stat["common_ref_" + k]), 3)
                for k in ("length", "jerk", "lateral", "queries", "ms")
            ]
        )
    write(OUT / "progress" / (tag + "_quality.csv"), rows)


if __name__ == "__main__":
    common(*sys.argv[1:])
