# MF12 复跑 MF11 冻结基线

2027-01-01，冻结代码提交 `602e6b693749c4eb253996a768fe1fb641fd1ed6`。本页报告 MF11 的重新执行和其他输入队列的构建。所有计数均来自 [MF12 独立输出目录](../results/mf12/replay/)。官方 SVSDF 方法的比较应另在同预算、同初始状态、同验收的实验中报告。

## 首窗结论

**B4 比 B2 多通过 240 个首窗，没有丢失 B2 的成功案例。** 保持 3050 分母时，B2 为 2392/3050，B4 为 2632/3050。MF11 的冻结初始轨迹回放在 1468 条支撑点和 1576 条段内得到违反见证。另 6 条已由离线复核确认为安全，均在原始分母中保留。仅在 3044 个真实违反样本上，两者实际修复数为 2386 和 2626。不得将另外 6 条作为新增修复。

| 首个失败窗口 | 窗口数 | B2 固定支撑成功 | B4 允许重构成功 | 新增 |
|---|---:|---:|---:|---:|
| BARN | 274 | 233 | 268 | 35 |
| Room | 844 | 658 | 724 | 66 |
| Maze | 860 | 708 | 747 | 39 |
| Random | 716 | 528 | 627 | 99 |
| Street | 306 | 265 | 266 | 1 |
| Nav2 | 50 | 0 | 0 | 0 |
| 全部 | 3050 | 2392 | 2632 | 240 |

### 方法与时间边界

- 两者都走原始 `joint_trial11.attempt`、`oneclock11.execute`。从常驻静态地图及缓存轨迹开始，含输入复制、求解、所有尝试、在线否决和返回准备。每任务 35 ms，共享一个时钟，协作式检查加超时拒绝。额外归档审计只能否决成功，不发起新尝试。各臂单独运行，沿用原始种子 121120 及预热。历史表使用多臂交错顺序，故不把历史时间用于提速计算。
- B2 即 `base_joint`，`common11.common` 调用 `exchange11.plan` 的 `fast_base`，沿用 8 步、原始分段、时间和边界。碰撞约束来自完整实体。
- B4 即 `gate_joint`，走 `fused11.measure`、`integer11.window`、`quick11.stacked`。先作必要条件筛查，首阶段采用 `fast_bridge`，在从零开始计数的第 2、5 轮对未认证段及相邻段自适应插点，保留原总时长。临近对向法向的优化缓冲可从 106 mm 变为 94 mm，终验始终为 90 mm。失败后在规则允许且仍有剩余时间时，走 `lift11.rescue` 的局部位姿图和固定总时长时间律恢复，部分地图还会尝试更细的位姿图。
- B4 的 `repair_front` 为 1 表示尝试额外重构，不包含首阶段插点。只替换 `fixed_support_proposal` 的比较共享了后续位姿搜索，但不会自动继承首阶段的插点。若要共享插点条件，应保留 `fast_bridge` 并替换 `reserve_correction` 或实现等价的触发机制，明确报告改变的部分。

### 逐任务归因

共同成功 2392 条，B4 新增的 240 条均触发过插点，160 条在进入额外重构前已成功，80 条由后续重构解决。按 B2 的失败原因，209 条为几何违反见证、24 条为重叠、7 条为判定未决。按冻结初始违反位置，218 条在支撑点、22 条在段内。这是执行路径和失败类别的交叉统计，不能单独归因为插点，B4 还改变了缓冲和预筛选。

B2 的 658 条拒绝与 B4 的 418 条拒绝中，都包含 405 条有独立排除证据的首窗。其中 284 条固定端点违反、67 条通道不连通、50 条 Nav2 有禁止区域闭链、4 条路径下界超过可用时间。其余具有离线可行证据的 B2 失败有 253 条。B4 仍有 13 条，11 条为超时、2 条为未能分配出时间律。其余 6 次 B4 超时已在排除证据中计数。冻结边界的排除结论不能套用到可改变中间状态的全路线。

B4 共同成功轨迹全部与 MF11 相同 UID 的历史系数和分段时长摘要一致。历史通过、本次拒绝的两个 UID 为 `maze.maze512-1-6.map.10727` 和 `random.random512-25-0.map.590`，本次分别耗时 38.339、35.739 ms，超过 35 ms 后均未放行。

按相同 UID 配对，B4 比 B2 净增 7.87 个百分点。对 310 个有首窗的地图编号按整图有放回重抽 10000 次，每次用抽中的全部首窗重新计算差值。种子 121120，95% 百分位区间为 [3.47, 13.57] 个百分点。仅在初始存在真实违反的子组，净增 7.88 个百分点，区间 [3.47, 13.60]。未聚类的逐请求精确二项检验只作描述，不能消除同图相关性。[逐例配对](../results/mf12/replay/tables/B4_vs_B2.csv)和[分层统计](../results/mf12/replay/tables/B4_vs_B2_stats.csv)可单独复核。

![首窗重构与拒绝案例](../results/mf12/replay/figures/matched_windows.png)

三列依次为 `room.32room_007.map.0` 插点后通过、`barn.6.6` 后续重构通过、`barn.33.33` 固定端点违反。绘图对每条曲线取 1501 个时间点，下图在 380 mm 截断显示。放行依据来自连续证明。[案例原始采样](../results/mf12/replay/figures/matched_windows.csv)仅作解释，另有 [PDF](../results/mf12/replay/figures/matched_windows.pdf) 和 [SVG](../results/mf12/replay/figures/matched_windows.svg)。

## 从原始起终点重新规划

`bucket` 在 3850 个请求上运行。原始的 555 个起终点不合法请求留存记录，按 MF11 协议进入整路对照的分母为 3295 个有效请求。245 个原先直接安全的请求也重新规划。每条路线共享 500 ms，种子 115903，使用 `wave11.evaluate` 和 `angle11.measure` 的原始入口。可重选路径、分段和总时长，不能将完整路线通过率作为首窗修复率。

| 地图 | 通过 / 有效 | 搜索失败 | 超时 |
|---|---:|---:|---:|
| BARN | 300 / 300 | 0 | 0 |
| Room | 808 / 886 | 78 | 0 |
| Maze | 866 / 891 | 23 | 2 |
| Random | 707 / 728 | 21 | 0 |
| Street | 440 / 440 | 0 | 0 |
| Nav2 | 0 / 50 | 50 | 0 |
| 全部 | 3121 / 3295 | 172 | 2 |

通过率 94.72%。172 条搜索失败中，MF11 离线证据将 122 条归入构型空间分离，50 条 Nav2 归入禁止区域阻断。两条已有可行轨迹的 Maze 请求 `maze.maze512-2-6.map.13088` 和 `maze.maze512-2-6.map.14239` 分别用时 616.083 和 590.089 ms，超时拒绝。相对历史 3120 条成功，多通过 `random.random512-40-9.map.2927`，本次耗时 425.816 ms。共同成功的系数与分段时长摘要全部一致。[逐例归档](../results/mf12/replay/tables/bucket_original/paired_frozen.csv)保留历史比较列。

## 耗时和附加审计

时间单位为毫秒。在线分位数含每个方法分母内全部成功及失败。最后两列是时钟外的额外归档复核时间，分别按全体请求、通过请求取均值。若部署要求同步等待归档，就要加上这项代价。B4 加上该项后平均需要 43.02 ms，不能据此声称整套流程在 35 ms 内返回。

| 方法 | 平均 | P50 | P90 | P95 | P99 | 最大 | 超时数 | 归档全体 | 归档通过 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [B2](../results/mf12/replay/tables/base_joint_original/summary.csv) | 4.119 | 3.946 | 6.301 | 8.111 | 10.929 | 45.426 | 1 | 26.769 | 34.133 |
| [B4](../results/mf12/replay/tables/gate_joint_original/summary.csv) | 5.673 | 4.703 | 10.430 | 13.972 | 24.186 | 39.011 | 17 | 37.347 | 43.278 |
| [整路 bucket](../results/mf12/replay/tables/bucket_original/summary.csv) | 21.236 | 9.259 | 57.462 | 69.387 | 167.818 | 616.083 | 2 | 34.087 | 35.987 |

首窗经过 `veto11.control` 及分开执行的 GEOS 谓词回放，整路经过 `integer11.audit_route` 的全程检查。各方法最小认证下界均达到 90 mm，在线与额外复核未观察到错误放行。归档后再次运行 [dyadic11 整数回放](../results/mf12/replay/tables/dyadic_axial.csv)，2392、2632、3121 条分别全部通过，平均每条 0.415、0.435、4.087 ms。8145 是三表通过记录之和，存在重合，不能作为 8145 个独立测试场景。

## 外部回顾组

直接使用 MF11 冻结数据与本机已有缓存。原始文件及输入哈希在 `external/<split>/sources.json`，按地图保存输入，重新载入后核对轮廓、分段秒数、轨迹系数及唯一 UID。粗分辨率地图使用完整栅格，细分辨率地图采用逐行连续占据段矩形并检查栅格计数守恒。后端算法输入不含成功标签。原采样规则、图片来源及局限见 [MF11 公开数据](mf11_public_benchmarks.md)。

| 队列 | 原请求 | 沿用原协议排重 | 端点排除 | 直接安全 | 修复首窗 |
|---|---:|---:|---:|---:|---:|
| MovingAI maps2 | 3168 | 288 | 700 | 563 | 1617 |
| ROS2 | 360 | 0 | 21 | 170 | 169 |
| Bonn | 720 | 0 | 251 | 54 | 415 |
| IPA | 5760 | 0 | 3701 | 284 | 1775 |

共 3976 个首窗均已构建并验证重新加载。maps2 含 33 个文件，其中三个位图重复，剩余 30 张中有一张没有修复窗。ROS2 只有两份地图，Bonn 只有三份，IPA 有 20 个布局。沿用 MF11 分组，office_a、office_b 合为一簇，Freiburg79_scan 与 lab_c_scan 合为一簇，共 18 簇。每布局的不同视图与轮廓应同簇评估，不能当作不同建筑。若跨来源合并，还应保守处理 Bonn 的 fr079 与 IPA Freiburg79_scan 的潜在相关性。四组在 MF11 均已使用，属于回顾组。

## 新增地图确认组

从 [MovingAI WC3 512 官方基准](https://www.movingai.com/benchmarks/wc3maps512/index.html)获取地图和对应起终点包，按[文件格式](https://www.movingai.com/benchmarks/formats.html)解析，引用 [N. Sturtevant, Benchmarks for Grid-Based Pathfinding, 2012](https://www.movingai.com/benchmarks/grids.html)。[配置](../neural_swept/mf12/replay/wc3.json)固定两份压缩包 SHA256、字典序前六图、每图含首尾等距选十行、每行固定矩形、U、hook11 三种轮廓。使用 MF11 maps2 的 1 m/格实验尺度和原前端，顶部文件行转换为向上 y 轴，以格心为端点。`. G S` 为空闲地面，其他地形作为完整占据。该尺度是实验设定，不代表真实建筑尺寸。

| 地图 | 请求数 | 端点排除 | 直接安全 | 修复首窗 |
|---|---:|---:|---:|---:|
| battleground | 30 | 2 | 7 | 21 |
| blastedlands | 30 | 4 | 6 | 20 |
| bloodvenomfalls | 30 | 2 | 3 | 25 |
| bootybay | 30 | 4 | 4 | 22 |
| darkforest | 30 | 0 | 9 | 21 |
| deadwaterdrop | 30 | 2 | 7 | 21 |
| 合计 | 180 | 14 | 36 | 130 |

按六张地图分簇。对 MF10 的 260 份 MovingAI 地图、MF11 maps2 的 33 份原文件，以及本组地图两两比较，共 1773 对。逐对检查旋转与镜像、轴对齐矩形连续裁剪得到另一整图以及去除外围空白或占据边框的重复。1749 对不同，24 对旧图为全同色图，跳过无辨识度的裁剪关系。未检测到结构性重复。未排除非整数缩放、局部同源片段或改绘关系，游戏栅格没有物理楼层身份，不能外推为独立实测建筑。详见[去重记录](../results/mf12/replay/fresh/wc3/dedup.csv)、[全部请求](../results/mf12/replay/fresh/wc3/raw_tasks.csv)及[输入锁](../results/mf12/replay/fresh/wc3/lock.json)。准备脚本未调用任何候选求解器，修复首窗的数量只表示输入规模。

## 可复现入口

```bash
# 从仓库根目录进入 MF12 隔离副本
bash neural_swept/mf12/replay/reproduce.sh original

# 从已有 MF11 存档准备四组回顾集
source neural_swept/mf12/replay/env.sh
taskset -c 8 "$MF12_REPLAY_PYTHON" -u neural_swept/mf12/replay/prepare_external12.py maps2 ros2 bonn ipa

# 从官方包准备新图，离线时可预置文件
bash neural_swept/mf12/replay/fresh.sh
```

- 使用冻结的本地数据、二进制和 Python 环境，运行目录为仓库根目录，默认 Python 路径为 `$HOME/anaconda3/envs/lingbot-map/bin/python`。脚本固定 CPU 8，设 BLAS、OpenMP 与 NumExpr 单线程，关闭字节码写入。原始库与锁文件只读复制后逐字节核对。每行重新计算含原始见证点的首窗 SHA256，输出仅写入 `results/mf12/replay/`。使用 `dev` 可做原集合内开发分片，不增加正式样本数。
- 首次单独重跑 B4 时，Nav2 所需的 `compat/points.csv` 未复制，完成前 3000 条后中断。核实历史点表与 MF10 源表哈希相同后，将原表补入隔离目录，继续完成全部 50 条 Nav2，不删除和替换任何已完成的测量。脚本按地图保存分片，重复调用仅复核归档。六项适配器测试涵盖合法输入、原始违规、非法数组与 PVA 变化、未决、附加审计否决和超时。
- 文件 `<solver>_original.csv` 为本次记录，`<solver>_original/accepted_*.npz` 仅收录放行轨迹。`tables/<solver>_original/paired_frozen.csv` 按 UID 配对历史表与本次运行，带策略名前缀的列引用历史结果。证据分层来自 MF11 冻结表 `tables/task_index.csv`，在运行结束后才关联。详见 [接口](../neural_swept/mf12/replay/README.md)。
- 新图脚本从官方地址下载 [wc3maps512-map.zip](https://www.movingai.com/benchmarks/wc3maps512/wc3maps512-map.zip) 和 [wc3maps512-scen.zip](https://www.movingai.com/benchmarks/wc3maps512/wc3maps512-scen.zip)。离线可按原名放在 `results/mf12/replay/fresh/raw/`。去重还需本机 MF10 的四份 MovingAI 地图包及 MF11 的 `raw/maps2/mapf-map.zip`。先运行 `dedup12.py`，后运行 `prepare_fresh12.py`。输入清单 SHA256 为 `e58370caeec68708efe8a265fb5facc588d39d7101401a401afb77a5dec6f2ef`。原始和转换后的地图均只用于本地试验，不随代码再分发。
- 回顾集使用 `external12.batches(split)` 和 `external12.load(split, rec)`，新图组使用 `fresh12.batches("wc3")` 和 `fresh12.load("wc3", rec)`。每个记录载入一个完整实体地图和该图相应的首窗任务。各任务带 UID、轮廓、支撑点、时长和旧点表，验收须使用实体地图。输入缓存与求解结果分开保存。
