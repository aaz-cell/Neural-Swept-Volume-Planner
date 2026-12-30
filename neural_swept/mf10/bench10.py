from net10 import *


def measure(mode, n):
    pin()
    warm()
    for seed in [1002, 1003]:
        for key in configs:
            model(key, seed)
    methods = ["B" + str(i) for i in range(7)] + ["C" + str(i) for i in range(7)]
    for name in methods:
        repair(sample("pilot", 1)[0], name)
    out = []
    for i in range(n):
        sc, m = sample("test", i)
        jobs = [(a, 35, 8, np.inf, 1001) for a in methods]
        if mode == "extra":
            jobs = [
                (a, 35, 8, np.inf, 1001)
                for a in "P1 P2 xy yaw noGeo noJac world Initial Final Four C5".split()
            ]
            jobs += [(a, 35, 8, np.inf, seed) for a in configs for seed in [1002, 1003]]
            for a in ["B2", "B3", "B5", "C0", "C5"]:
                jobs += (
                    [(a, t, 8, np.inf, 1001) for t in [5, 10, 20, 35, 50, 100]]
                    + [(a, np.inf, k, np.inf, 1001) for k in [1, 2, 4, 8, 12, 16]]
                    + [(a, np.inf, 8, 2000, 1001)]
                )
        np.random.default_rng(11000 + i).shuffle(jobs)
        for method, cap, k, limit, seed in jobs:
            r, _ = repair(sc, method, cap, k, limit, seed)
            out.append(
                {
                    **m,
                    **r,
                    "idx": i,
                    "method": method,
                    "budget": cap,
                    "K": 4 if method == "B0" else k,
                    "limit": limit,
                    "network": seed,
                }
            )
        if i % 50 == 0:
            print(mode, i, flush=True)
            write(mode, out)
    write(mode, out)


if __name__ == "__main__":
    measure(sys.argv[1], int(sys.argv[2]))
