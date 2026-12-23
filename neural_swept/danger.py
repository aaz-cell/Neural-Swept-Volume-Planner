"""原仓库障碍场景中，直接展示初始危险窗和最终被采纳的轨迹。"""

from report import read, poses, np, plt, Path, sys, json

d = Path(sys.argv[1])
run = next((d / "original").glob("*/runs/*"))
row = json.loads((run / "result.json").read_text())
if not row["executable"]:
    sys.exit("original benchmark has no validated trajectory")
paths, items = read(run / "swept.trace")
c = next(i for i in items if i["idx"] == row["selected_candidate_index"])
tr = np.loadtxt(run / "trajectory.csv", delimiter=",", skiprows=1)
pieces = {i: v[2:] for k, i, *v in c["piece"] if k == 0}
free = {j for k, j in c["free"] if k == 0}
hits = [h for h in c["hit"] if h[0] == 0]
active = {h[1] for h in hits if h[-1]}
_, _, i, edge, oid, x, y, bx, by, gx, gy, dist, u, t, _ = min(hits, key=lambda v: v[11])
q = poses(np.array([[*pieces[i], 0, 1, x, y]]), [u])[0, 0]
co, si = np.cos(q[2]), np.sin(q[2])
body = (
    np.array(c["vertex"] + [c["vertex"][0]]) @ np.array([[co, si], [-si, co]]) + q[:2]
)
fig, axs = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
for ax in axs:
    for k, j, i, l, h, *v in c["window"]:
        if k:
            continue
        z = poses(np.array([[*pieces[i], l, h, 0, 0]]), np.linspace(0, 1, 17))[0]
        color = (
            ("crimson" if v[2] <= 0 else "#f2b600")
            if j in active
            else "royalblue" if i in free or i + 1 in free else "seagreen"
        )
        ax.plot(*z[:, :2].T, color=color, lw=5)
    ax.plot(*np.array(paths[c["idx"]]).T, "k:", label="Topology")
    ax.plot(*tr[:, 1:3].T, color="purple", label="Validated")
    ax.scatter(
        *np.array(hits)[:, 5:7].T, c=".5", s=12, marker="s", label="Candidate cells"
    )
    ax.plot(*body.T, "k-")
    ax.scatter(x, y, c="red", zorder=4)
    ax.plot([x, bx], [y, by], c="orange", lw=4)
    ax.arrow(x, y, 0.2 * gx, 0.2 * gy, color="teal", width=0.012)
    ax.axis("equal")
axs[0].legend()
axs[0].set_title("Initial and validated motion | random obstacles")
axs[1].set_aspect("equal", adjustable="box")
axs[1].set(
    xlim=(q[0] - 1, q[0] + 1),
    ylim=(q[1] - 1, q[1] + 1),
    title=f'Critical t={t:.3f} s | cell bound {dist-c["cell"]:.4f} m',
)
fig.savefig(d / "report/danger.png", dpi=155)
