# 重跑 MF11 冻结首窗和完整路线

在仓库根目录执行 `bash neural_swept/mf12/replay/reproduce.sh original`。开发集可用 `dev`，是原集合的子集，不能用来增加样本数。程序依赖本机冻结的 MF11 动态库、各代运行环境和原始缓存，默认沿用 `$HOME/anaconda3/envs/lingbot-map/bin/python`。可设 `MF12_REPLAY_PYTHON` 选择等价环境。不会原位编译或补写任何 MF11 文件。独立的 `results/mf12/replay/` 保留分片，可从上一张完整的地图续跑。重新执行命令会复核归档，已经写好的测量不会再次计时。

## 口径

- 在首次加载之前复制 MF11 已有动态库及输入锁，逐个比对字节，使用 `trial11.check_lock` 检查历史记录。每一行按 `uid`、场景名和包括原始点障碍见证的 `init_sha` 核对，拒绝更换窗口。
- 输入是 3050 个修复首窗。原始起终点非法和直接安全的请求不属于首窗修复试验。载入原图与完整实体、缓存起始轨迹，算法调用从已经初始化的静态地图开始。原始点见证保留用于核对，最终依据完整占据实体放行。
- 固定 CPU 8，单进程，单线程。分别运行 MF11 原始 `joint_trial11.attempt` 的 `gate_joint` 和 `base_joint`，正式计时前做一次预热。前者允许重构和改变分段，后者固定支撑点分段。两者都保持首末 PVA、总时长与 90 mm。35 ms 从输入复制到所有在线验收结束，包含超时与所有失败，超过即拒绝，没有硬抢占。原始对照表包含多臂交错测量，因而不存在逐次墙钟完全一致的预期。
- 另用原始 `wave11.evaluate` 的 `bucket` 从起终点规划 3295 个有效请求，每条完整路线共享 500 ms。原始请求共 3850 个，555 个端点排除保留在 CSV 里。完整路线不混入首窗统计。详见[复跑报告](../../../docs/mf12_replay.md)。
- 额外 `veto11.control` 只可否决，`audit_ms` 单列。每条成功结果的系数与分段时长归档后，再独立执行拆分的 GEOS 谓词和 dyadic 整数证书回放。
- `gate_joint_original.csv` 记录当次运行。历史数据仅通过 `tables/gate_joint_original/paired_frozen.csv` 的 `gate_joint_*` 列引用。`window_evidence` 来自历史离线证据，绝不进入在线决策。汇总见该目录下 `summary.csv`、`evidence.csv`、`separate_veto.csv` 及 `tables/dyadic_axial.csv`。

## 在其他算法中使用相同验收

```bash
source neural_swept/mf12/replay/env.sh
taskset -c 8 "$MF12_REPLAY_PYTHON" - <<'PY'
import time
from replay12 import cases, coeff, partition, validate
i, grid, items = next(cases("original"))
meta, sc = items[0]
name, q, t, old_points = sc
body = partition(name)[0]
start = time.perf_counter()
c = coeff(q, t)  # 示例直接送验原始轨迹，此处应替换为真实优化器调用
stats, plan = validate(grid, sc, c, t, start, cap_ms=35.)
print(meta["uid"], stats["reason"])
PY
```

`grid.a` 按地图局部 y、x 顺序存布尔占用，`grid.origin` 为 x、y、yaw，`grid.r` 为格宽，`grid.discs` 区分圆柱与整格。初始支撑点 `q` 为世界坐标 x、y、yaw，`t` 为每段实际秒数。传入的 `c` 形状为「分段数，6，3」，逐段以物理秒的升幂表示。若分段数改变，传入实际新时长。接入程序须对所有候选共享开始时间，以最终 `plan is not None` 判成功。审计失败、未决、PVA 错误、超时都不放行。外部候选的计时须包含转换、优化和必要验收。`baseline(grid, sc)` 直接复用原始 MF11 计时及复审。

## 2027-01-01 实测

起始提交 `602e6b693749c4eb253996a768fe1fb641fd1ed6`。首轮读完 3000 个窗口后，Nav2 读取点表时发现隔离目录缺少 `compat/points.csv`。已补入 MF11 同名文件，其 SHA256 与 MF10 源文件一致。首轮日志保留，恢复时沿用前面已完成的地图及轨迹分片，补跑全部 50 个 Nav2 任务。

| 地图 | 通过 / 首窗 | 平均 ms | P95 ms | 超时 |
|---|---:|---:|---:|---:|
| BARN | 268 / 274 | 5.418 | 14.176 | 0 |
| Room | 724 / 844 | 5.181 | 10.773 | 0 |
| Maze | 747 / 860 | 5.710 | 15.049 | 3 |
| Random | 627 / 716 | 7.257 | 17.054 | 13 |
| Street | 266 / 306 | 4.289 | 6.727 | 1 |
| Nav2 | 0 / 50 | 0.535 | 0.601 | 0 |
| 合计 | 2632 / 3050 | 5.673 | 13.972 | 17 |

成功率 86.30%。统计包含失败，P50、P90、P99 和最大时延分别为 4.703、10.430、24.186、39.011 ms。额外归档否决复审按全体任务平均 37.347 ms，独立拆分 GEOS 和整数回放各通过 2632/2632。共同成功 2632 条轨迹与 MF11 归档的系数、分段时间哈希完全一致。与历史 2634 条成功相比，`maze.maze512-1-6.map.10727` 和 `random.random512-25-0.map.590` 本次分别耗时 38.339、35.739 ms 而被拒绝。

只按冻结的历史离线证据归因，418 个失败中 284 个端点固定且已违反，67 个通道断开，50 个 Nav2 存在净空阻断，4 个时长下界不满足。余下已有可行证据的 13 个首窗中，11 个本次超时、2 个未能分配时长。历史证据适用相同实体、边界和时间约束，不能直接套用到改边界、改时长或改几何的原生规划系统。
