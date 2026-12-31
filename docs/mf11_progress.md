# MF11 进展与版本选择

**当前结论**　基准的主要损失来自用点约束优化、用实体障碍验收的表征差异。换成整车与闭实体接触，再把未排除的违反时刻送回同一条轨迹的约束集，贡献远大于已测的学习模块。保持原始窗口与时长能解决多数任务。剩余改善要区分改变内部自由度、跨窗口联合修复和重新生成整条路径。

- 代码位于 [neural_swept/mf11](../neural_swept/mf11/)。研究起点 `63ebcda36228725306bb231262240eb5c8279f5e`。没有修改 MF1–MF10 训练标签、网络、历史原始结果或 ROS 入口。
- [实验协议](mf11_goal.md)记录性能目标和判断门槛。[研究日志](mf11_research_log.md)逐版本保留假设和负结果。[公开地图](mf11_public_benchmarks.md)说明分母、验证和复现实测来源。[数学与论文边界](mf11_paper_contributions.md)给出算法及证明。
- [实验](mf11_experiments.md)、[失败分析](mf11_failure_analysis.md)和[重现说明](mf11_reproduction.md)给出核对路径。离线证据根目录为 `results/mf11/`，下表文件均相对于此目录。权重在 `models/mf11/`。
- [中文研究报告](mf11_report.md)总结是否达到目标，按问题索引结果。方案选择应限定相同协议和预算，局部命中、整路通过、离线能力证明三者的分母和可用信息都不同。

## 路线与检查点

| 版本 | 可检验的问题 | 决定 | 证据入口 |
|---|---|---|---|
| 11.0–11.3 | 固定初始轨迹，实体几何和违反反馈是否有用 | 保留两个干预和未决拒绝 | `baseline.csv`、`regression.csv`、`tables/cross_original` |
| 11.4–11.10 | 横向自由度、候选稀疏化和学习能否加速 | 点场景保留解析五档。带中心分类只作对照 | `tables/eval_independent`、`learner_val.csv` |
| 11.11–11.17 | 是否需要额外法向和更细的时间支撑 | 细化比单纯增加法向更有用。分开报告 | `extra_original.csv`、`tables/x_confirm` |
| 11.18–11.19 | 理想后继事件信息量有多大 | 停止扩大逐接触预测网络 | `tables/lab_oracle`、`progress/` |
| 11.20–11.25 | 路径代价和末段复核是否限制全程通过 | 不按成功率隐藏停转、时长、jerk 和尾部代价 | `tables/route_total`、`tables/flow_public` |
| 11.26、11.37 | 失败预测或重启价值能否代替昂贵搜索 | 程序图出现局部成本收益，公开迁移未过门槛 | `tables/risk_*`、`tables/late_*` |
| 11.27–11.33 | 全局断连还是格图漏解 | 保存通道否定和联动构造，不把单次搜索失败判为无解 | `bracket_audit.csv`、`tables/joint_original` |
| 11.34–11.41 | 窄缝、固定时长与双核计时 | 缩小优化额外裕度、局部重构、连续导数复核 | `tables/margin_original`、`tables/cert_original` |
| 11.42–11.47 | 预算之外能否获得更好的固定时长见证 | 留存上界和最后未知例，不计在线 | `window_audit.csv`、`tables/window_bracket.csv` |
| 11.48 | 模型冻结后在未用图上是否仍有效 | 留存全部 3024 个原始任务和逐例输出 | `sealed/`、`tables/sealed_window`、`tables/sealed_route` |
| 11.49–11.52 | 把相同区域加速器和全时钟提供给旧方法 | 不把验收加速归因给学习 | `tables/clock_*`、`tables/parity_*`、`tables/allroute_*` |
| 11.53–11.55 | 附加证书能否覆盖浮点误差和长路线 | 采用分轴位移界。保留各向同性未决案例 | `tables/tube_compare.csv`、`dyadic_axial/` |
| 11.56–11.57 | 子问题精度和 Nav2 反例 | 额外对照外部数值库并独立审查阻塞 | `subproblems.csv`、`navcut.csv` |
| 11.58–11.60 | 换图与换优先队列各贡献多少 | 保留固定图的堆与桶对照，单独报告 Street 尺寸复测 | `tables/wave_*`、`tables/city_*` |
| 11.61–11.64 | 区分时间放不下与搜索不到 | 找到第 2,645 个正例。其余 405 个分别有终点、通道或可达长度限制 | `closure.csv`、`detours.csv`、`closed/` |
| 11.65–11.66 | 相同验收工作量下怎样减少语言边界成本 | 合并查询，所有方法共用。量化继续预测的成本上限 | `tables/common_*`、`tables/stopping_all.csv` |
| 11.67–11.71 | 细格地图还是简单的离散搜索吗 | 用材料点外包图检查通道，再用连续平移模板尝试构造。分开报告可达性和超时 | `tables/cell_*`、`tables/traverse_ros2` |
| 11.72–11.78 | 细格重搜能否接近外包图上界 | 保留有限绕行和独立复测。实测图中原组 169 个窗口、360 个起终点均有正证或反证 | `tables/flat_*`、`tables/scan_book.csv`、`tables/transfer_*` |
| 11.79–11.82 | 独立几何检查如何在预算内完成 | 阈值谓词与共享连续时间覆盖树，用原始逐时刻归档重放作最终否决 | `tables/veto_*`、`tables/together_*`、`tables/oneclock_*` |
| 11.83–11.84 | 能否在未使用位图上保持收益 | 固定同一时钟、同一问题和任务对。地图文件去重，重复地图另列 | `maps2/lock.json`、`tables/maps2_*`、`tables/book.json` |
| 11.85–11.86 | 同一物理场景改变坐标是否仍能获得原解 | 外部轮廓直接用完整点列注册。仅提议时归一坐标，恢复后重验 | `outlines_*.csv`、`tables/isometry*.csv` |
| 11.87 | 限制步数与查询后结论是否改变 | 3,050 个首窗上分别控步、控查询和实际计时。等后端三种子学习初值均退化 | `resource11.json`、`tables/resource.csv` |
| 11.88–11.90 | 新图剩余 39 个首窗与一条整路到底是否有解 | 加大诊断预算、改时间分配、偏移转动和外墙支撑构造全部找到正例。不得回填计时结果 | `maps2_late/adjudication.csv` |
| 11.91 | 将转向偏移放回 35 ms 是否仍有效 | 九图新端点，偏移对原方法 4 胜 1 负。先查超时 | `junction/tasks.csv`、`tables/junction_window` |
| 11.92 | 所有旧基线共享覆盖树是否改变结论 | 首窗重构 2,618，Row8 853，C6 795。保留几何改进 | `uniform_original.csv` |
| 11.93 | 原 MF9 合成全量能否复制点任务结论 | 6,100 个任务各 13 种配置，解析五档 5,966，Long 4,814。横移增大 | `historic_6100.csv` |
| 11.94 | 失败是找不到路径还是验证超时 | 保留展开上限去掉截止，41 个偏移新增解中原有 39 个超时 | `junction_capacity.csv` |
| 11.95 | 能否对整段独立判安全 | 凸组合和旋转余项。偏移组 28 胜 0 负，9 个簇不足以支持普遍优势 | `junction_boxes.csv`、`sweepbox_tests.csv` |
| 11.96 | 转弯结论换端点能否复现 | 同图新端点，共 1,728 个任务，1,046 个需要修复 | `junction3/lock.json`、`tables/junction_fresh` |
| 11.97 | 加速是否适用于初始 3,050 个窗口 | 只改变独立遍历的交叉实验，固定支撑和窗内重构分别计时 | `boxtiming11.json`、`tables/uniform_boxes` |
| 11.98–11.104 | 强数值基线是否改变结论 | 关闭计时循环内的垃圾回收并留对照。原支撑 L-BFGS 领先，统一重构后差异缩小 | `tables/reference_*`、`tables/controlled_*`、`tables/capacity_*` |
| 11.105–11.107 | 凹口和时间噪声的影响 | 实际运动不能一律用凸包。冻结后验选择再跨核回放 | `figures/17_notch`、`tables/transport` |
| 11.108–11.115 | 方向筛查与时间树如何搭配 | 推荐 `gate_joint`，主时钟 2,634 个，独立复核未见错误。Nav2 给出三条闭链 | `tables/jointcover_*`、`tables/factor_*`、`portable/full` |
| 11.116–11.125 | 真实激光图及细栅格的代价 | 保留位姿自由区间表示与细格绕行。明确固定端点和栅格分辨率造成的限制 | `tables/bonn*`、`tables/phase_*` |
| 11.126–11.137 | 换端点、轮廓和航向绕数能否解出 | 激光两批局部 156 与 250 个离线正例，另有负证据。手工与自动证据不重复 | `tables/provenance`、`figures/20_aperture`、`figures/21_moving_loop` |
| 11.138–11.147 | 节约搜图时间与存储 | 按访问需求生成，先把转角余集与端点许可区间相交。整路时间下降，失败保留 | `tables/shellgraph_*`、`shell_limits.csv` |
| 11.148–11.154 | IPA 布局迁移及全量核对 | 原始 5,760 对，1,775 首窗通过 702，1,990 个整路事后构造 | `tables/ipa`、`tables/linkbook` |
| 11.155–11.157 | BARN 差异能否解释失配 | 重新补充内部圆柱没有差异，换成整方格会改变旧轨迹的安全性 | `tables/interior`、`tables/primitive` |
| 11.158–11.163 | 原始任务的正例和排除证据能否独立重验 | 已在无求解器的独立目录运行逐例包。3,050 个局部问题与 3,295 个整路问题分开 | `portable/evidence`、`portable/routes`、`portable/portals` |
| 11.164–11.169 | 原首窗究竟有无真实违反 | 6 条初始安全，2,628 条有违反后修好。每段 128 等分也有反例 | `tables/before`、`figures/24_milan` |
| 11.170–11.174 | C6 失败后应该先回退还是继续 | 同钟接续有效。直接用实体通常更好。旧区域拒绝中 1,637/1,659 通过重新求解 | `tables/after`、`tables/referral_*` |
| 11.175–11.179 | 有没有足够额外净空 | 提高内部目标可显著改善 110 mm 覆盖，但 jerk 上升。修复一次线搜索越限异常 | `tables/reserve_*`、`diagnostics/reference` |
| 11.180–11.184 | 局部图与全图先查哪个 | 保留 `crop_joint`。新障碍层节时主要来自明确受阻端点 | `tables/order2_*`、`tables/bins_window` |
| 11.185 | 有多少时间能靠提前停止节省 | 纯停止在推荐版原任务总时长的无损上限只有 5.21%。核对所有分母与正证 | `tables/stop_limits.csv`、`tables/task_index.csv` |
| 11.186 | 从干净副本还能核对全部支持证据吗 | 172 份版本差异还原，独立判定全一致。35 ms 的超时差保留 | `replication/standard_library`、`replication/restore186` |
| 11.187 | 只收到表和轨迹包，能否检查每个放行记录 | 175 组逐行核对，22 个异常测试均按预期拒绝。不参与求解 | `check_release11.py`、`tables/book.csv` |
| 11.188 | 重新训练和跨核复跑能否改变主要结论 | 九份导出权重一致，主流程 912,017 个配对中 1,972 个成败差别均涉及截止，推荐版复测 2,631/3,050 | `replication/release`、`replication/recap.csv` |

## 当前排行榜与取舍

以下仅在原任务、同一次 `jointcover_original`、同样的完整实体和额外复核条件下比较。三项都在成功率、后端均时、P95、归档审计代价的 Pareto 前沿。总预算为每个窗口一次 35 ms。等待另一遍归档回放的部署还要增加末列，不能据此声称 35 ms 内返回。

| 保留方案 | 通过 / 3,050 | 均时 ms | P95 ms | 另计审计均时 ms | 选用理由 |
|---|---:|---:|---:|---:|---|
| `base_joint` | 2,392 | 4.31 | 8.26 | 27.45 | 保持原支撑点和各段时间 |
| `refine_wide_joint` | 2,625 | 4.96 | 12.45 | 26.32 | 宽缓冲的 L-BFGS 提议，耗时低 |
| `gate_joint` | 2,634 | 5.48 | 13.48 | 36.37 | 主推荐，允许窗内重构，共同成功时 jerk 更低 |

按包括归档审计的总时长排序，较低成功率的 Row8 也在该前沿上。因为失败任务无需保存输出，不能只看平均交付代价。三种时钟的非支配集合由 `tables/jointcover_original/frontier.json` 给出。不同地图和算法目标的独立前沿保存于各实验的同名文件。固定原前端整路、改变前端的全路线、合成点障碍和细格协议不参与本表排序。细格优先用 `crop_joint` 或 `detour_joint`，可替换前端时另看 `bucket` 与按需构造的 `compact_shell16`。

## 如何检查一项实验

1. 用 `frozen.csv` 核对原始任务的地图、轮廓、前端类别和首块摘要。扩展集合有各自的 manifest，冻结集另列在 `sealed/`。检验每个方法在同一协议下恰有一行对应同一 `uid`。
2. 以 `tables/<实验>/summary.csv` 查总量与分层，以 `paired.csv` 查挽救、退化、簇置信区间与配对检验。`by_reason.csv`、`by_map.csv`、`by_name.csv` 和 `differences.csv` 可追溯到地图或任务。`frontier.json` 同时保留速度与成功率的多种取舍。
3. 有 `archive` 的放行记录可用 `record` 后接 `_c` 与 `_t` 读取分段系数和时长。`coef_sha` 对二者的连续字节串计算 SHA256。`ledger11.py` 检查摘要和运动学，`dyadic11.py` 对给定档案重新建立独立几何与导数证书。没有存档的早期实验可用相同场景和版本重跑。
4. 同名方法在不同实验表中可能计入不同的检查，不能跨表选速度。`ms` 包括失败、搜索开销和超时。`audit_ms` 是表中说明的附加离线复核。若需要复核完成后才交付，使用 `with_audit` 和 `audit_p95` 或专门的全时钟试验。全部预算都是协作式，有不可抢占的核调用。
5. 版本快照和逐版文件差异见 `versions/` 和 `changes/`。标记相邻版本范围的快照同时包含各独立算法，按命令行开关复跑，未主张每一行实验都有独立 Git 提交。
