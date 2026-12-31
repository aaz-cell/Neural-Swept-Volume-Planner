# MF11　把连续扫掠的违反见证送回局部优化器

离线研究模块。使用完整多边形轮廓、整格障碍或内切圆柱，严格净空 90 mm。输入已加载的静态二维地图和一条分段五次的自由 SE(2) 初始轨迹。返回带时长的系数，或带原因的拒绝。**放行同时需要连续几何证明、运动学上界和独立复核。** 神经网络、搜索节点、离散采样与单个投影方向均没有安全放行权。

- [中文结论](../../docs/mf11_report.md) · [数学模型与边界](../../docs/mf11_paper_contributions.md) · [实验](../../docs/mf11_experiments.md)
- [地图协议](../../docs/mf11_public_benchmarks.md) · [失败案例](../../docs/mf11_failure_analysis.md) · [研究日志](../../docs/mf11_research_log.md) · [环境与命令](../../docs/mf11_reproduction.md)

## 先验证一个例子

从仓库根目录执行。需要仓库的 MF10 历史发布索引、辅助模型、Noetic 开发头文件、Eigen、G++ 和 [Python 依赖](requirements.txt)。这个命令不下载地图，不启动 ROS。

```bash
export P="$(command -v python3)"
export MF11_CPU="$("$P" -c 'import os; print(min(os.sched_getaffinity(0)))')"
export MF11_OUT="$PWD/results/mf11-example"
bash neural_swept/mf11/reproduce11.sh api
cat "$MF11_OUT/logs/example.log"
```

[example11.py](example11.py) 的初始轨迹有一个内点位于实心障碍内部，修复和独立复核之外还测试了固定端点被堵时必须拒绝。演示冷启动预算为 500 ms。正式单窗口为 35 ms。另有全路线 500 ms 对照，重新规划全部路径时可以改变中间朝向和时间分配。

## 复用目前的几何方案

[离线入口](entry11.py) 的 `World.repair` 通过 `strategy="gate", review="joint", cap_ms=35.` 调用 `gate_joint`。`example11.py` 的第一次冷启动保留 `nested` 作为早期验证树示例，`archive` 默认模式单独计算回放。需要复现结果表请运行相应实验脚本。新方法的主时钟包含独立的几何判据，最终复查时间另记。使用 `World` 的调用者还需计入适配、返回及回放费用。

| 场景 | 选择 | 保持的限制 |
|---|---|---|
| 仅移动已有支撑点 | `strategy="base", review="joint"` | 原分段及段时长 |
| 同一个窗口允许重新拟合 | `strategy="gate", review="joint"` | 窗口首尾 PVA 及总时长 |
| 5 cm 完整栅格 | `strategy="crop", review="joint"` | 端点及局部连通只可节省工作，不能单独放行 |
| 需要更多净空 | `strategy="high"` 或 `"allow"`，配 `review="joint"` | 仍须单独验证附加裕量，轨迹平顺性可能变差 |
| 另做全局搜索 | `World.replan` 的 `bucket` 和 `compact_shell16` | 允许改变整条路线和时长，与首窗口径分开 |

输入为米、秒、弧度，`bitmap[row,col]` 的行为局部 +y，未知区域先按地图协议转换，航向输入使用连续展开的角度。返回成功时使用实际的 `result.plan.coefficients` 和 `result.plan.durations`。失败时没有可执行轨迹，请检查 `result.stats["reason"]`。示例和测试均不会发出硬件命令。

## 从哪读起

| 问题 | 文件 | 复核要点 |
|---|---|---|
| 如何接入离线问题 | [entry11.py](entry11.py)、[test_entry11.py](test_entry11.py)、[test_oneclock11.py](test_oneclock11.py) | 首尾零速度、零加速度，失败返回 `plan=None` |
| 什么是一次实体接触 | [solid11.cpp](solid11.cpp)、[solid11.py](solid11.py)、[test_solid.py](test_solid.py) | 点对、法向、分离方向、时间与支撑导数 |
| 如何校正和反馈 | [exchange11.py](exchange11.py)、[test_solver.py](test_solver.py)、[subproblem11.py](subproblem11.py) | 信赖盒和松弛只参与求解 |
| 何时增加自由度 | [knot11.py](knot11.py)、[lift11.py](lift11.py)、[fused11.py](fused11.py) | 固定段数和固定窗内可重构是两个基准 |
| 如何验证 | [dyadic11.cpp](dyadic11.cpp)、[integer11.py](integer11.py)、[veto11.py](veto11.py)、[oneclock11.py](oneclock11.py) | 数值包围、整时域、未决拒绝和总时钟 |
| 多块和整路 | [routes.py](routes.py)、[front11.py](front11.py)、[wave11.py](wave11.py)、[traverse11.py](traverse11.py) | 改前端的收益独立报告 |
| 学习是否有帮助 | [watch11.py](watch11.py)、[train11.py](train11.py)、[decision11.py](decision11.py)、[terminal11.py](terminal11.py) | 先估计后验上限，固定验证阈值，再跑新图 |
| 能否证明失败 | [closure11.py](closure11.py)、[outer_length11.py](outer_length11.py)、[scan_book11.py](scan_book11.py) | 区分无解的必要条件证书和搜索未果 |
| 如何复核统计 | [stats11.py](stats11.py)、[inference11.py](inference11.py)、[verify_book11.py](verify_book11.py) | 逐任务配对、按地图重采样、系数归档和验收一致性 |

核心实验命令为 `bash neural_swept/mf11/reproduce11.sh full`。包含外部基线、实测地图、负证据、独立重放和补救对照的扩展命令为 `bash neural_swept/mf11/reproduce11.sh complete`。继续运行时保留同一目录和源码，完成的阶段会跳过。开始新实验应换输出目录，主脚本拒绝覆盖历史研究目录。原始外部数据的获取与版本见[公开地图说明](../../docs/mf11_public_benchmarks.md)。所有对照都保留失败与超时。

## 只做独立核验

使用 [逐任务证据包](proof11.md) 可以跳过训练、编译和计时。单独解包后用标准库从原始地图核验 3,850 个任务的起终点、3,050 个窗口的输入与拒绝分类，以及有解窗口和整路的五次多项式。额外比较 2,502 条 C6 候选的连续点验和完整实体。地图、场景文件由官方来源另行获取。

|问题|实现与入口|
|---|---|
| 同一时钟下哪个验证方案最快 | [jointcover11.py](jointcover11.py)、[joint_trial11.py](joint_trial11.py) |
| 复核后还能用 C6 的系数继续吗 | [referral11.py](referral11.py)、[after11.py](after11.py) |
| 走廊宽度、朝向与完整路程的限制 | [cutset11.py](cutset11.py)、[portcheck11.py](portcheck11.py)、[wholecase11.py](wholecase11.py) |
| 什么时候只有段内违规 | [start11.py](start11.py)、[alias11.py](alias11.py)、[depthband11.py](depthband11.py) |
| 细栅格与实测地图 | [flat11.py](flat11.py)、[bonn11.py](bonn11.py)、[floorwork11.sh](floorwork11.sh) |
| 如何核对统计与恢复版本 | [reader11.py](reader11.py)、[version_chain11.py](version_chain11.py)、[reconstruct11.py](reconstruct11.py) |

## 检查结果压缩包之间的对应关系

若有 `mf11-tables.zip` 和 `mf11-plans.zip` 及对应 `.sha256` 文件，可用 [check_release11.py](check_release11.py) 从压缩包直接读出正式计时记录、验收记录和候选五次系数。独立脚本只用 Python 标准库，不导入求解器。默认检查 `results/mf11-release/`，可用 `--release` 指定其他目录。

```bash
python3 -I neural_swept/mf11/check_release11.py --test
python3 -I neural_swept/mf11/check_release11.py
```

它逐方法和任务处理失败、拒绝及放行，检查成员、非有限值、时间、系数形状和证书关联。归档哈希只提供完整性检查，来源仍需可信。若要重新判定实际扫掠净空，使用上一节的证据包和原图。

## 逐任务复查

从 `results/mf11/tables/task_index.csv` 可查 3,850 个原始输入，包括未进入修复的任务。`gate_joint` 为推荐主表。`locked` 与 `expand` 在索引中取自另含独立复核的 `allroute_original`，其余两种整路方案见 `boundroute_original` 与 `wave_original`。表中的空项表示不适用。`tables/refusals.csv` 记录检查告警，`tables/stop_limits.csv` 计算在同一执行记录上无成本跳过失败的上限。`results/mf11/mf11.html` 可在本地打开，不依赖外部服务器。

## 解读注意事项

1. 原数据有 3,850 条任务、3,295 个合法全局起终点、245 个直接安全任务、3,050 个需修复的首块。首块修好不等于整条路线成功。
2. 同一局部 PVA 和总时长下，允许增加内部结点的求解器有更大的可行集合。更换全局路径时限制进一步改变。
3. 时间表区分在线验证、额外否决性重放和离线数学核查。只有**完整组内的配对**可以用来比较运行时间。协作式截止没有硬实时抢占保证。
4. 这是自由 SE(2) 计算研究。侧向速度、平移与航向独立，模拟结果不构成差速底盘控制指令。
