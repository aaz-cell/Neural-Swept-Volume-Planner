# v1 实验和参数

## 本机批次

证据目录 ~/neural_swept_ws/results/smoke-javrk0sT。closed_loop.log 含标注、训练和 PASS，inputs.sha256 核对模型、数据及参数。report/trajectory.png 是 T 形局部优化，report/danger.png 展示原地图初始危险窗和长矩形，report/benchmark.png 展示测试误差、训练和耗时。compare/20261222_145253/runs.jsonl 由原框架生成，report/metrics.jsonl 是按 run_id 关联的扩展表。保持原 results/ 忽略规则。原框架的 configuration_hash 不包含环境变量中的权重和窗口配置，变更后必须另开批次。

对比使用同一 160×120、0.05 m 栅格地图，T 形、起点 (1,3,0)、终点 (7,3,0)、随机种子 1、12 s 调度预算、相同独立验证器。每方法只有 1 个任务，全部可执行且预算内，完整性检查 0 错误和 0 警告。计时取原 runs.jsonl。首次可行是运行时 incumbent 事件， 总时间含实验层开销，新增 trace 写入也会影响时间。间距取独立验证采样位姿下多边形与闭栅格方块的最小欧氏距离，交叠计零。原 minimum_external_clearance_m 的网格估计均为 0.10 m。采样值不保证时间连续。

|方法|首次可行 ms|总 ms|间距 m|长度 m|原平滑代价|完整调用|
|---|---:|---:|---:|---:|---:|---:|
|current_full|494.2|866.1|0.0500|6.0210|8.00|2|
|full_strict|635.6|1022.7|0.0500|6.0207|1.97|5|
|geometric_selective|304.0|708.9|0.0922|6.0091|32.81|0|
|neural_selective|378.8|766.6|0.0890|6.0095|32.81|0|
|neural_hybrid|378.5|809.2|0.0890|6.0095|32.81|0|

- current_full 即原风险基线。geometric_swept 是 geometric_selective 的别名。新方法初始危险窗 12 个，复核召回 12/12。复核取消圆筛，以起点运动界筛远格，160 个粗分段复算同一瞬时距离定义。三个新模式均释放 13/22 个内部节点，支撑影响初始弧长 65.22%。比例为实际释放并集与相邻 piece 长度，未把严格回退的整条路径算作局部复用。
- 几何版 2996 次精查，22.33 ms。神经版各 406 次几何精查及 2608 次有效模型查询，496 次对自由变量产生非零障碍项，模型加载成功，未回退。神经版 C++ 推理加梯度约 79.86 ms，混合版约 79.27 ms。两者输出一致，因为本任务没有触发严格恢复。神经版比几何版慢，未证明加速。优化软目标 0.09 m 未全部达到。原实验配置 collision_clearance_m 为 0，不能把通过验证解释为保证 9 cm。
- 训练 63,136 条，55,456/3,840/3,840，含 24,736 条实测运动重标注。48 对 96 粗分段再各精化 24 次，最大差 0.00002339 m，均值约 9.84e−10 m。在此批 d≤0.05 m 样本无粗筛漏检。有效梯度比例 86.71%。最佳第 53/55 轮。测试 MAE 6.331 mm，RMSE 9.273 mm，最大绝对误差和最大高估 76.82 mm，正误差截断均值 3.28 mm，|d|<0.02 m 的 MAE 6.498 mm。碰撞漏检 4.17%，0.09 m 安全带漏检 0.94%，有效梯度余弦 0.961。PyTorch CPU 前向单条 48.76 μs，512 条一批 235.53 μs。256 条 C++/PyTorch 最大差 9.44e−8 m，两端与点的中心差分最大差 2.14e−8。另在 results/resume 副本从第 55 轮续至 56 并独立评估。
- fault/ 只把初值设计加速度改为 8，原验证限值不变，五次 gate 均拒绝加速度超限，随后真实严格调用 5 次并通过。missing/ 模型不存在，有效查询 0，几何回退 2592，输出通过。blocked/ 为 NO_PATH，channel/ 通过，模型查询 132560 次。original/ 保留第二候选端点失败与严格回退日志，未当作成功候选。release/ 为原 smoke 的 task_001，current_full、full_r2 和 full_strict 均可执行，完整性检查 0 错误和警告。
- catkin_test_results 报告 91、0 错误、0 失败、0 跳过。该版本聚合计数包含嵌套套件，实际独立用例为 13+20+6 个 C++ 及 8+5 个 Python。另 tools/test 的 22 个用例通过。新增 test_swept.cpp 覆盖直线、擦碰、中段碰撞、矩形旋转、快速车尾扫掠、多危险段、危险迁移、局部复用、连续性、不可修起点和梯度。check.py 另测模型缺失、轮廓不符和域外输入。
- 未执行正式规模训练、大矩阵、多种子统计、实车、GPU 或导航跟踪。模型单一 T 形，几何支持简单多边形，未逐一验证所有形状。初值零边界导数会频繁停车，平滑代价显著高于原方法。粗筛和几何复核仍是外层主工作，网络只替代内层距离和梯度。密集地图全格查询开销较大。原完整后端是数值迭代，存在迭代上限。调度预算不构成硬截止。

## 配置与文件索引

新实验入口 planner_experiments/config/neural_swept.yaml 继承 smoke 的验证设置并将 max_paths 设为 2。methods.yaml 追加选择性方法，关闭原尾部修正，保留候选切换。scripts/run_batch.py 为每次运行设置 NS_TRACE。NS_CONFIG 指向 isweep_planner/config/neural_swept.yaml，NS_MODEL 指向导出文本。新参数默认值如下，单位 m、s、rad。

|字段|默认值|含义|
|---|---|---|
|spacing / turn|0.40 / 0.65|支撑间距和角差上限|
|arc / translation / seconds|0.44 / 0.40 / 1.6|窗口弧长、位移、时间尺度|
|rotation / bend|0.5 / 0.9|累计转角和折线转角尺度|
|safe / activate / release / screen|0.09 / 0.12 / 0.14 / 0.16|目标、激活、滞回退出、粗筛余量|
|severe / guard|0.13 / 1|混合版提前升级穿透量和初始保护段数|
|coarse / fine / refine|8 / 32 / 14|圆粗分段、多边形粗分段、黄金分割次数|
|outer / inner / step|4 / 8 / 0.009|更新轮数、每轮步数、节点联合梯度步长|
|smooth / obstacle / dynamic / reference / time|0.0003 / 10 / 2 / 1 / 0.05|jerk、距离、超限、偏离与时间权重|
|velocity / acceleration / omega / alpha|1.35 / 1.7 / 2.2 / 5|设计线速、加速度、角速、角加速度上界|

模型版本 NS_T5_128_v1 的内置有效域为段转角 1.45 rad、平移 0.65 m、局部点半径 0.85 m、输出绝对值小于 0.8 m、点梯度范数小于 5。与外层几何锚点偏差超过 0.1 m 时改查几何。这些是启发式保护，未校准预测置信度。模型权重、网络宽度和归一化属于导出协议。

核心新增 include/isweep_planner/swept_distance 下 oracle.h、neural.h、full.h、selective.h 和 src/framework/selective.cpp。原 svsdf_runtime_plan.cpp、svsdf_runtime_evaluate.cpp 负责接入，back_end_optimizer.hpp 在原并行点查询处取适配结果，mid_end.hpp 调整 Boost 头顺序。两个包 CMakeLists 和 isweep_planner/package.xml 补充构建、测试和依赖。neural_swept 下 build.sh、labels.cpp、geometry.py 构成独立几何与推理桥，data.py、train.py、check.py 与两份 YAML 管理训练，scenes.py、run.sh、smoke.sh、accept.py、report.py、danger.py 负责场景、规划、验收和绘图。

swept.trace 按 candidate 分组。piece 存轮次、段号、起始秒、时长、两端 SE2。window 存轮次、窗号、段号、归一化区间、秒区间、最小保守值、弧长、转角，1e20 表示无筛入点。hit 存轮次、窗号、段号、边号、格号、障碍点、车体最近点、点梯度、瞬时最小值、u、关键秒、激活标志。broad / minimum 保留各候选时刻。free 记录实际支撑索引。prediction 存每轮首步的几何和预测配对。gate 记录成败、可用时的失败时刻与原因。stats 和原始 JSONL 共同提供调用、耗时和最终状态。report.py 针对 scenes.py 的 T 形地图，其他地图需匹配地图原点、分辨率、占据约定和形状。
