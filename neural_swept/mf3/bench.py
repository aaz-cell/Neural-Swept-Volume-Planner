from train import *
import time

sizes = [1, 4, 8, 16, 32, 64, 128, 256, 512, 1024]


def run(gpu):
    data = load(OUT / "data", 3)
    rng = np.random.default_rng(723)
    idx = np.flatnonzero((data["info"][:, 1] == 2) & (data["y"][:, 21] == 1))
    rows = []
    if gpu:
        assert torch.cuda.is_available()
        print(torch.cuda.get_device_name())
        net = Net(9, "E")
        net.load_state_dict(
            torch.load(OUT / "data/E/best.pt", weights_only=True, map_location="cpu")
        )
        net.cuda().eval()
    else:
        lib = ct.CDLL(str(OUT / "infer.so"))
        lib.loadNet.argtypes = [ct.c_char_p]
        lib.loadNet.restype = ptr
        model = lib.loadNet(bytes(OUT / "data/E/weights.txt"))
        assert model
        lib.batch.argtypes = [ptr, ptr, ct.c_int, arr, arr, arr]
        lib.batch.restype = None
        geometry = geo("L")
    for n in rng.permutation(sizes):
        ii = rng.choice(idx, n)
        x = data["x"][ii]
        s = torch.tensor(data["f"][ii, :9], dtype=torch.float32)
        for rep in range(-5, 51):
            if gpu:
                torch.cuda.synchronize()
                t = time.perf_counter_ns()
                v = s.cuda().requires_grad_()
                d, h, u = net(v)
                g = torch.autograd.grad(d.sum(), v)[0]
                result = (
                    torch.cat([d[:, None], h[:, None], u[:, None], g], 1).detach().cpu()
                )
                torch.cuda.synchronize()
                rec = dict(gpu_us=(time.perf_counter_ns() - t) / 1e3)
            else:
                t = time.perf_counter_ns()
                y = np.empty((n, 24))
                tm = np.zeros(5)
                lib.batch(geometry, model, n, x, y, tm)
                elapsed = (time.perf_counter_ns() - t) / 1e3
                rec = dict(
                    feature=tm[0] * 1000,
                    forward=tm[1] * 1000,
                    backward=tm[2] * 1000,
                    net=tm[:3].sum() * 1000,
                    geometry=tm[3] * 1000,
                    bridge=elapsed - tm[:4].sum() * 1000,
                )
            if rep >= 0:
                rows.append(dict(batch=n, rep=rep, **rec))
        if not gpu:
            net = Net(9, "E")
            net.load_state_dict(
                torch.load(
                    OUT / "data/E/best.pt", weights_only=True, map_location="cpu"
                )
            )
            d, t, e, g = infer(net, encode({k: v[ii] for k, v in data.items()}, "E"))
            np.testing.assert_allclose(
                y[:, :3],
                torch.stack([d, t.clamp(0, 1), e], 1).detach().numpy(),
                atol=3e-6,
            )
            np.testing.assert_allclose(y[:, 4:6], g[:, :2].numpy(), atol=2e-5)
    write(OUT / ("gpu.csv" if gpu else "cpu.csv"), rows)


if __name__ == "__main__":
    run("gpu" in sys.argv)
