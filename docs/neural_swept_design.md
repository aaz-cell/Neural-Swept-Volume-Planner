# 神经扫掠距离引导局部轨迹优化 v1

本版面向二维占据栅格和 SE(2) 刚体，入口为 planner_experiments。分支 feature/neural-swept-distance，基于 main 的 03a0643。原 RViz 默认规划和话题不变。参见[构建、训练与重放](neural_swept_training.md)、[实验与验收](neural_swept_experiments.md)。

## 原调用链与变化

1. planner_experiments/scripts/run_batch.py 展开任务、参数和种子。experiment_runner.cpp 加载方法和形状，PlannerAdapter::Plan 把 method_name 传入 RuntimeExperimentOptions，初始化时注入 TrajectoryValidator 回调。
2. isweep_planner/src/framework/svsdf_runtime_plan.cpp 中 SvsdfRuntime::Plan 用 TopologyPlanner::buildRoadmap、searchPaths、shortenPaths 产生 vector<TopoPath>。TopoPath 含带位置的 waypoints 和长度。中端 optimization/midend/se2_sequence_generator.cpp 离散 SE2、分配安全朝向、做 ESDF 推离及拐角修正。BuildContinuousRiskSegments 结合有效净空、可行角宽、集合连续性、修正代价和不确定性侵蚀，经迟滞和保护带形成 MotionSegment 列表。每段带 waypoints、risk、risk_profile 和统计。
3. 原 framework/svsdf_runtime_evaluate.cpp 的 EvaluateCandidate 按等级调用 OptimizeLowRiskCached、OptimizeMediumRiskCached、SolveStrictCached。对应 R²、SE(2)、完整 SVSDF。失败时允许升级的模式逐级升级。core/common.h 的 PolyPiece 与 YawPolyPiece 以升幂系数保存位置和朝向。原后端分段调时、optimizer_.stitch、检查边界及可行性，recovery_manager_bottleneck.cpp 和 recovery_manager_tail.cpp 处理局部恢复与尾部。实际严格点查询在 back_end_optimizer.hpp 的 addSaftyPenaOnSweptVolumeParallelTrueSDF，经 sw_manager.hpp 的 getTrueSDFofSweptVolume，内部点另作迭代，梯度传给 MINCO。
4. Plan 的 consider_incumbent 先过外部门控再更新 incumbent，保留预算、候选切换及原混合搜索兜底。framework/svsdf_runtime_reference.cpp 构造参考，ros_interface/ros_visualizer.cpp 的 MakeRiskAwareReferenceMarkers 显示原风险。实验层再次独立检查占据、动力学、边界和请求端点。以 runs.jsonl 的 executable 为准。
5. 新分支在 EvaluateCandidate 入口合并去重路标。仍支付原中端计算成本，五因素保留对朝向修正、分段和候选调度的间接影响。局部求解变量由扫掠距离决定。成功路径以单段交回原运行时，LOW 是兼容字段，不能把原风险图或分段计数当作新窗口真值。实际分配读 swept.trace。失败时几何版和混合版把原分段全部置 HIGH 后进入原求解与局部恢复。神经消融版放弃该候选并允许原调度器尝试其他路径。

```mermaid
flowchart TD
 A[占据栅格与 footprint] --> B[原拓扑候选与 SE2 修正]
 B --> C[固定端点分段五次初值]
 C --> D[按 piece 自适应分窗]
 D --> E[占据格 AABB 与局部圆多时刻粗筛]
 E --> F[多边形最小瞬时 SDF 与关键时刻]
 F --> G[全轨动力学和自适应 footprint 门控]
 G -->|已通过| H[保留已验证版本]
 H -->|有余量缺口| I[迟滞激活与保护区并集]
 G -->|失败| I
 I --> J[只释放内部支撑点]
 J --> K{模型有效且在域内}
 K -->|是| L[MLP 前向与解析反传]
 K -->|否或纯几何| M[几何梯度]
 M --> N[局部更新与调时]
 L --> N
 N --> D
 H -->|完成或耗尽轮次| P[独立 gate 和 incumbent 比较]
 I -->|严重或无有效版本且允许升级| Q[原 HIGH 与恢复]
 Q --> P
 P -->|失败| R[切换候选或明确失败]
 P -->|通过| S[输出与独立复核]
```

## 数学与代码

- swept_distance/oracle.h 的 Window、H 和 framework/selective.cpp 的 build。每段端点为 a,b，角差取最短弧，u=t/T，q=a+H(u)(b-a)，H=10u³−15u⁴+6u⁵。端点速度和加速度均为零，释放节点 i 仅影响 i−1 和 i 两段。固定端点保持 C²，未释放片段使用相同系数和时长，后续绝对时间可平移。代价是每个支撑点停车。段内中心线是弦，弧长等于平移距离，曲率以相邻弦转角代理。按各尺度所需分段数最大值向上取整。窗口共享端点、无正长度重叠。
- screen 的局部圆中心为边中点，半径为边长一半，边上任意点都被覆盖。闭多边形内部另检查窗口起点。每个占据单元只取一次中心 o，并加半对角线 ρ=resolution/√2。主筛使用轨迹端点 AABB 外扩外接半径、ρ 和 screen。对圆心 p 的 g=‖Rᵀ(o−b)−p‖−r，归一化速度上界 L=1.875(‖Δb‖+‖p‖|Δθ|)。以 LΔu/2 膨胀粗筛阈值。保留可疑对及多个局部极小值，避免仅靠一次迭代排除。最近区域由精细最近点所在边确定。
- Geometry::query 和 src/env/polygon_sdf.cpp。对 z=Rᵀ(o−b) 求 d=min SDF_B(z)。search 同时比较粗采样、端点和各局部极小邻域黄金分割结果。固定粗网格上界误差可用外接半径代替 ‖p‖ 后的 LΔu/2 估计。在线以 d−ρ 作为保守单元间距，近零不确定时加密八倍，再无法排除则拒绝该选择性版本。地图外、动力学、拼接和严格后端输出仍依赖独立的自适应离散复核。不能由此推出全系统连续无碰撞。
- 圆距离、最小瞬时距离和扫掠并集 SDF 分开。例子见 Swept.InteriorAndGrazing，T 形从 x=−1 到 1，原点的瞬时最深约 −0.1635 m，扫掠并集在此的有符号距离为 −0.25 m。full.h 的 FullSVSDF 适配已绑定 MINCO 的三维查询，使用原管理器迭代结果和原生梯度，另返回统一 Answer 的世界点梯度和归一化时间。它不能直接接受未绑定的 Window。labels.cpp 只产生瞬时最小值标签。
- pullback 中设 g=R∇z d，v=o−b，则 ∂d/∂q=(−gₓ,−gᵧ,gₓvᵧ−gᵧvₓ)。几何采用最优时刻包络梯度，非唯一时选择搜索命中分支。乘 1−H 和 H 得到两端梯度。神经版对五个采样点分别反传再相加。网络不估计时刻，使用外层几何锚点。Answer.u 为 piece 归一化时间，trace 另存秒数。
- selective.cpp 的优化循环使用 J=ws·720‖b−a‖²/T⁵ + wo·Σ[max(0,safe+ρ−d)]² + wd·Σ超限² + wr·Σ‖q−q₀‖² + wt·ΣT，逐段累加。碰撞项乘 −2wo·max(0,safe+ρ−d) 再乘上述梯度。每窗每格计一次，窗口共用端点时两侧仍可能同时受罚。平滑项混合米和弧度，属于工程权重。正则项中心差分，内层固定本轮时长估算 jerk 和超限，用设计时长估算时间项，外层按最大速度和加速度重算 T。H' 最大 1.875，|H''| 最大约 5.774。逐节点限幅梯度下降，无全局最优保证。
- 激活判定以 d−ρ 为准。前一轮已激活的 piece 使用 release，否则用 activate。失败时纳入失败时间所属段，重复失败每轮扩大一段。支撑点集合求并集，首尾排除。内层冻结候选对，外层重新检测全轨，保留上次已通过的版本。safe 是软目标，独立验证的 collision_clearance_m 是输出门槛。

## 参考方法

[NeuralSVCD](https://arxiv.org/pdf/2509.00499) 提供局部球和危险时刻筛选思路。[Implicit SVSDF](https://arxiv.org/html/2405.00362v1) 和 [Any-shape Replanning](https://bigdoubi.github.io/data/paper/iros2025_wang.pdf) 讨论隐式扫掠查询和内部点迭代。[NeuPAN](https://arxiv.org/html/2403.06828v1) 启发点级距离与模型优化的交替。本版未复现其专用编码器或展开求解器。
