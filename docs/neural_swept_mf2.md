# MF2 连续下界路由与多活跃约束

本轮入口是独立的 MINCO 局部轨迹实验。原 ROS 方法、MF1 校准与默认启动不变。唯一改动原 C++ 路径的地方是给 SharedMLP 增加显式逐分支批量解码接口。没有重新训练，也没有把新算法设为 ROS 默认。参见[实验结果](neural_swept_mf2_experiments.md)。

## 代码审查结论

|实际实现|数学含义|
|---|---|
|[direct.py](../neural_swept/direct.py) 的 patches、[regions.py](../neural_swept/regions.py) 的 cover 与 Regional|轮廓等弧长采样 256 点，FPS 选八个锚点。局部点、法线等编码经池化、投影后调制共享解码器。Voronoi 单元裁切完整多边形，圆和盒负责粗筛。网络的条件码与几何实体分开使用。|
|[topk.py](../neural_swept/topk.py) 的 loss、gradient 与 select|两个分支和赢家使用相同整车标签。三输出是最小瞬时 SDF、数值扫掠并集距离、归一化关键时刻。第三项提供监督与日志。|
|[shared.h](../isweep_planner/include/isweep_planner/swept_distance/shared.h) 的 route、batch、decode|按五时刻到代表点的最小平方距离路由。原链先圆和盒预筛，再取两个码，选择整车瞬时距离较小的一支。SiLU 网络手工反传对应输出，输入缩放带来 0.4 因子。没有独立梯度头。|
|[minco_local.cpp](../isweep_planner/src/framework/minco_local.cpp) 的 Block、localMinco|MINCO_S3NU 固定段时长和块边界 P/V/A。五个姿态各自反传到系数，再经伴随解传到支撑点。预测关键时刻未代替五个输入求导。内部点在 use_volume 下使用同支并集输出梯度。局部更新为限幅梯度步。|
|[原后端](../isweep_planner/src/optimization/svsdf_backend/svsdf_midend.cpp) 与 [验证器](../isweep_planner/src/core/trajectory_footprint_validator.cpp)|原后端有 L-BFGS。MF1 外层有 Bernstein 筛查、局部极小搜索和残差保护。公共 footprint 验收按时间、位移和航向自适应离散采样。原系统没有因此获得全局连续安全证明。|

## 几何约束与路由

[regions2.py](../neural_swept/mf2/regions2.py) 按权重导出顺序读取四种已训练多边形、中心和半径。另加矩形、U 形和梳形，使用相同的八点采样策略。逐形状缓存闭实体 Bₖ = B ∩ Voronoiₖ。检查并集对称差和面积和，检查每个连通分量的每个顶点在圆内。圆是凸集，因此也包含各分量实体。梳形有一个单元含两块独立多边形，计算两分量 SDF 的最小值。单元面积权重在查询前确定。

- 全车有符号距离对内负，对外正。局部实体有自己的切分边，内部穿透深度可能被人为切边缩短。局部 SDF 的最小值不能恢复所有内部整车距离。
- 几何约束采用每个单元的最小瞬时 SDF。精确平面点到多边形查询结合数值时间搜索。各网格局部极小和端点参与比较，黄金分割精化 32 次。该距离和真实扫掠并集内部距离不同。跨越多个时段时，先按 MINCO 结点切段，分窗计算，任一段危险就保留。目标按窗口累计。
- top1、top2、top4 按五姿态相对点到锚点的最小距离排序。all 保留八个。adaptive 允许 0 至 8 个，没有截断。受控 E2 的已训练形状复用原 route 的盒圆预筛，独立选区审计对所有点比较固定 K。原版 MF1 由 ROS 基准单独复现。

[几何界](../neural_swept/mf2/bounds.h) 使用与原 Piece::bounds 相同的幂基转换。若 q(t) = Σ aⱼ tʲ，时长 T，则四次速度 Bernstein 控制点为

    vᵢ = Σ(k=0..i) (k+1) aₖ₊₁ Tᵏ C(i,k) / C(4,k)

取控制点平移范数与航向绝对值各自最大值 V 和 Ω。凸包性质给出整段上界。航向独立建模，输入在建多项式前展开角度，不从速度求航向，静止和原地自转没有除零操作。

由实体包含和圆心的 Lipschitz 位移界，任一子窗的保守下界为

    Lₖ = ‖R(θc)ᵀ(x−pc)−cₖ‖ − rₖ − (V+Ω‖cₖ‖) Δt/2 − 10⁻⁹

若 Lₖ 大于安全目标加裕量可剪枝。对子窗取下界的最小值。已可排除、圆在中点已经命中、达到深度或位移容限时停止细分。任何不确定的单元均保留。无有效速度界时返回负无穷，非有限输入轨迹直接拒绝。跨段不外推。这个证明只覆盖给定几何和障碍点的筛选步骤。

## 距离来源、目标与梯度

[kernel.cpp](../neural_swept/mf2/kernel.cpp) 每次评价重新解 MINCO，重新枚举所有输入点、分段和时间窗。只缓存静态几何和可复用的 batch 容量。每次函数调用集中解码所有选中行，空批跳过。保留候选的完整信息。模式通过 [profile.json](../neural_swept/mf2/profile.json) 的 groups 切换。

|来源|用途|
|---|---|
|global|全车几何局部对照和修复|
|network|使用已训练四形状的单支整车距离及五姿态梯度。仅允许 Hard-Min。未训练形状转局部几何 Hard-Min。|
|local|仅计算选中单元的几何最小值。用于 Soft-Min、Multi-Active 和同源 Hard-Min。|
|audit|选中分支的原始网络输出与独立全单元、全车高分辨率参考并列存储，用于评估，不计入求解耗时。|
|verify|全车全点几何验证，独立于路由与网络。|

C++ 接口 branches 解码整车距离第一输出。模型 SHA256 与 MF1 校准绑定。L 形沿用距离绝对值与分歧的六档单侧余量，其余训练形状使用 4 mm。多分支用最大值减最小值，单分支分歧为零。此迁移未重新校准。任一返回值无效、输入越域、梯度非有限或异常、全车预测违反整车包围圆下界、分歧超过 30 mm、赢家单侧区间覆盖零或安全阈值，回退到完整多边形搜索。局部单元下界不能约束网络的整车预测。所有神经决策都只能影响优化。

[loss.h](../neural_swept/mf2/loss.h) 中 m 为最小候选距离。Hard-Min 只用赢家。Soft-Min 计算 m − log Σ exp(−β(Dₖ−m))/β，梯度用同一指数的归一权重。偏差在 0 与 log(K)/β 之间。空集合代价为零，单元素退化为 Hard-Min。删去安全单元仍会改变指数和，因此存在集合切换跳变。

Multi-Active 使用 λ Σ wₖ [safe−Dₖ]₊²。固定权重为 1，默认覆盖权重为单元面积除整车面积。不会按当前 K 平均。面积权重只控制重复放大，不保证换一种划分仍然不变。对同一障碍、同一绝对时刻和重合见证点以 10⁻⁷ 容差确定首个归属，检查相邻窗共用端点。不同时间的接触继续保留。安全单元的铰链代价和导数为零，因此固定划分、相同见证和数值查询下，Adaptive 与 All 的 Multi-Active 应一致。

每个局部极小值的世界障碍梯度为 g，机器人姿态梯度为 (−gₓ,−gᵧ,gₓ(xᵧ−pᵧ)−gᵧ(xₓ−pₓ))。每支按自己的时间 t* 乘幂基，再乘 −2λwₖ[safe−Dₖ]₊。唯一可微极小值适用包络定理。穿透中轴处尝试用左右法向组合使时间次梯度为零。多解或切换打标，保留单支选择，不能假设所有点可微。抵消率统计为 1−‖Σg_pose‖/Σ‖g_pose‖，在支撑点反传之前计算。

神经分支对五个局部输入分别反传，障碍空间梯度是五个局部导数旋转回世界后的和。预测时刻只做评估。归一化时刻 u 对应 t=uT，直接时间项为 u g_pose·q̇(t)，再由原 MINCO 的 propogateGrad 加入系数随 T 的变化。实验固定 T，仍对 T 做有限差分。完整目标含 jerk、速度与加速度软约束、参考支撑点二次项和碰撞项。

## 优化、反馈及验收

[solver.py](../neural_swept/mf2/solver.py) 把一个完整局部块交给 SciPy L-BFGS-B 的无界模式。首轮用相同的整车障碍伴随梯度按平方范数累计 95% 选择支撑点，零信号保留全部。复用 MF1 的选择规则，避免不同方法因初始网络误差得到不同掩码。没有复刻 ROS 的前端路径搜索与多块扩张。曲率历史在修复时清空，常规迭代的候选切换没有强行清空历史，故仍可能出现线搜索失败。

验证每个窗口、每个点和完整多边形，令 S=V+RΩ。若时间网格间隔 Δt/N，则数值最小值减 SΔt/(2N) 是精确算术下的下界。默认 128 分段，正距离但下界存疑时加密到 1024。下界非正不予通过。动力学以每段 65 点检查速度、角速度与二阶导数，属于离散检查。点集不代表连续实墙，也未加入车辆非完整约束。成功还需总时限内完成。90 mm 是软目标，报告另列成功且达到软目标的数量。

失败后记录失败试探轨迹、窗口、段、障碍、区域、关键时间、数值距离、预测、误差与候选遗漏。没有碰撞但动力学失败时记录最近几何点作上下文。预算允许时，使用完整点集与全车几何，释放局部支撑点，最多重新求解一次。超时在目标调用边界检测，收尾验收与诊断耗时仍计入总时间。验收失败或超预算均不计成功。

## 运行和数据格式

依赖 C++17、Eigen、ROS Noetic 头文件、Python 3.10、NumPy、Shapely 2、SciPy、Matplotlib、PyYAML、PyTorch 和已提交的模型与 MINCO 数据。只需 CPU。原 ROS 对照需要现有 Catkin 工作区及本地 ROS 套接字。

```bash
bash neural_swept/compile.sh
bash neural_swept/mf2/all.sh
# 仅复跑受控实验，输出目录自动新建
ROS_BASELINES=0 SEEDS=30 WORKERS=12 bash neural_swept/mf2/all.sh
```

TORCH_PYTHON 可指定 Python。原有 MF1 按原脚本运行。新脚本使用独立输出目录，不覆盖已有基准。单独编译与单测可用以下命令。

```bash
bash neural_swept/mf2/build.sh
PYTHONPATH="$HOME/ns_catkin/deps/py:$PWD/neural_swept" "$HOME/anaconda3/envs/lingbot-map/bin/python" neural_swept/mf2/test_mf2.py
```

每个套件的 manifest.json 给出字段顺序与实际参数。raw 下同名 JSON 存输入、初始支撑点、最终支撑点、每轮接受的目标、失败反馈，NPZ 存初始轨迹分支审计。数组维度依次为窗口、障碍、区域、字段。区域 0 到 7 是单元，8 为整车参考。selected 表示选中，lower 为局部下界，raw/cal/time/gx/gy/valid/fallback/spread 属于网络，d/t/x/y/ambiguous 属于几何，best 是神经赢家，winner 是几何赢家，factor 是代价对距离的导数。时间为段内秒。无网络或未选中的神经字段以零占位，不应视为有效预测。单次调用返回全部候选，批处理未保存每次线搜索的完整张量。

runs.csv 保留每次尝试。summary.csv、cases.csv、paired.csv、selection.csv、network.csv、finite_difference.csv、initial.csv、soft.csv、step.csv、failures.csv 分别记录统计、分场景、配对差、区域、分支、梯度、端点、偏差、下降方向和失败信息。lbfgs_ms 包含多次目标评价，不能与其子计时相加。other_ms 包含缓冲区构造、Python 调用、线搜索管理等残差。formal/holdout.npz 是独立留出集审计，clear 与 formal 共用。
