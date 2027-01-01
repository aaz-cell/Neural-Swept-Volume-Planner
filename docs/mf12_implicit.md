# MF12 • 官方 Implicit-SVSDF-Planner 对照与调用证据

**结论**。已在隔离的 ROS Noetic 环境跑通原生地图、前端、中端和 LMBM 优化调用，另以独立共享库接入统一实验。原生 sdTunnel 的两次默认 12 线程诊断分别得到底层状态 −1022 和 2。两次运行均有轨迹输出，均未取得 MF11 的 90 mm 完整实体安全证书。原生管理器提示成功不能用作严格成功率。

## 上游与构建

上游为 [ZJU FAST Lab 官方仓库固定版本](https://github.com/ZJU-FAST-Lab/Implicit-SVSDF-Planner/tree/f18fd9104c8126adfb07878f4a719fad9d63d4c3)，对应论文 [Implicit Swept Volume SDF: Enabling Continuous Collision-Free Trajectory Generation for Arbitrary Shapes](https://arxiv.org/abs/2405.00362)。仓库根许可 MIT。源码检出在 `results/mf12/vendor/implicit`，实验构建目录下文简称 R，即 `results/mf12/implicit`。所有实验只使用离线仿真。未启动底盘、命令发布、轨迹服务器、真实设备节点或 RViz。

- `build.sh` 以固定提交的 git archive 在 R/ws 构建五个依赖包和两套原生节点。为本机 ROS 编译环境，暂存副本的五个 CMakeLists 把 C++14 改为 C++17，先构建 debug 消息，并用上游 Makefile 重编 gfortran 的 LMBM。原生求解代码无算法改动。源码、头文件和官方 launch、YAML、PCD 均可从固定提交还原。
- 单线程统一实验由 `compile_query.py` 将独立包含路径置于上游头文件之前。修改清单见 R/headless.diff。保留官方 Polygon 顶点构造、距离、梯度和时域搜索，去除依赖 ROS 路径的 OBJ 显示网格读取、无用 A* 字节核与控制台输出。供应的 libigl.a 无法直接以 PIC 链入共享库，未启用的三维网格查询在此适配器内显式抛错。空指针初始化与借用对象析构保护避免删除未分配缓存。原生节点不使用此包含路径。
- `compile_lmbm.sh` 链接上游 `lmbm.cpp`、`lmbm_{call,main,sub,math}.f` 产生的目标文件。R/libmf12_lmbm.so 仅导出 mf12_optimize，R/libmf12_implicit.so 仅导出 mf12_query。二者均用链接版本脚本隔离符号。原生程序和统一适配器的优化目标分开解释。
- R/logs 保留失败构建诊断。最初未链接 igl 和随后尝试链接非 PIC 库均失败，另有一次生成头文件语法错误，最终成功的独立查询构建为 query04。R/native0 在创建本地回环套接字前被沙箱拒绝，未产生算法测量。

## A 层原生规划

使用 `src/plan_manager/launch/run_sdTunnel.launch` 的配置和输入文件。脚本创建新临时本机 ROS master 并校验进程 PID，通过私有话题的两次触发事件代替手动点击。规划器通过 loadStartEnd 读取官方文件，sdTunnel 起点 (3.957844, 3.065140, 0)，终点 (27.914440, 61.844948, 0)。地图节点加载 map_sdTunnel.pcd，前端分辨率 1.0，kernel_size 17，kernel_yaw_num 18，safety_hor 0.7，初段时长 2.5，weight_p 60，rho 3.8，debugpause 1。保留原始规划器对目标事件的反应。脚本只发一对起终点触发，未模拟后续任务或人为安排重规划。

1. `src/map_manager/src/globalmap_gene.cpp` 和 `PCSmap_manager.cpp` 发布、接收地图并构建体素占据。上游 `src/plan_manager/src/plan_manager.cpp` 中的目标回调依次调用 generatePath 和 generateTraj。接近离散航路点的障碍由 getPointsInAABBOutOfLastOne 筛选，随后按 AABB 点表去重。sdTunnel 共 65 个点，优化时第三维设为 0。
2. 官方中端 OriTraj::getOriTraj 初始化五次轨迹。后端 `src/planner_algorithm/src/back_end_optimizer.cpp` 的 TrajOptimizer::optimize_traj_lmbm 调用上游 lmbm_optimize，在原生问题中联合优化时长与内部支撑点。
3. `src/planner_algorithm/include/planner_algorithm/back_end_optimizer.hpp` 的 costFunctionLmbmParallel 实际调用 MINCO_S3NU 能量、更新轨迹、addSaftyPenaOnSweptVolumeParallelTrueSDF、propogateGrad 与时间惩罚。并行循环逐点调用 `src/swept_volume/include/swept_volume/sw_manager.hpp` 的 getTrueSDFofSweptVolume。原生启用 debug 暂停，earlyExitLMBM 在外部退出或超过 8000 次回调时请求停机，其他终止条件由上游 LMBM 自身控制。
4. `trace.py` 在单独 R/trace 插入计数和首次内外点日志，使用原生编译数据库和链接参数，仅在显式 --trace 时切换规划器进程的库路径。两份 back_end_optimizer 补丁保存在 R/trace。计数器统计每个并行点进入上游真值查询一次，内部 GSIP 的子查询没有重复纳入该列。原生默认线程取 YAML 的 12，统一单线程单独设置 OMP_THREAD_LIMIT=1。

|R 下运行目录|线程上限|中端|后端码|停止回调|目标求值|真值查询|内点|外部/零|触发至观察输出 ms|
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
|localdemo/sdTunnel|1|通过|−1022|335|未插桩|未插桩|—|—|15717.34|
|native1/sdTunnel|1|通过|−1022|335|未插桩|未插桩|—|—|17134.34|
|mf12_counter12/sdTunnel|12|通过|−1022|808|5954|387010|153|386857|8369.54|
|observed/sdTunnel|12|通过|2|758|4916|319540|197|319343|8205.58|
|observed/sdArc|12|−1012 非有限目标|未进入|0|0|0|0|0|4682.45|

两次插桩 sdTunnel 的查询数均等于 65 × 目标求值。并行求和顺序和数值误差可能影响非光滑优化路径，这里只确认重复运行结果不同。原生耗时包含前端、调试、通信与日志轮询，不用于统一后端的 35 ms 对比。状态 2 表示 LMBM_NOMOREPROGRESS，原生后端接受。−1022 表示 LMBMERR_ROUNDINGERR。上游 plan_manager.cpp 将整数返回值赋给 bool ret，因此非零负值也会打印成功。判读必须结合 planner.log 和 invocations.csv，run.json 中 ret 只是上层布尔返回。sdArc 的中端报告 −1012，mid_ret=0，未触发 LMBM。保留所有这些失败。

`R/mf12_counter12/sdTunnel/sample.csv` 的列依次为目标评估序号、点索引、距离、返回时间、世界点 x/y、上游原始梯度 x/y。第一轮外部点 1 在 (20.5,55.508) 返回 1.304217，时间 35.909317，局部梯度 (−0.630609,−0.776100)。内部点 47 在 (10.5,41.508) 返回 −0.026186，时间 23.558588，世界梯度 (−0.861457,0.507830)。这里的时间对应当次目标评估的轨迹。

A 层保留官方地图、起终点、形状和时长自由度。MF11 公开集为给定轨迹的局部修复任务，没有逐任务配套的原生 PCD、解析形状与原生前端输入。原生 A 层公开任务直接配对 0/3050，不能将 B 层覆盖率记到 A 层。

## B、C 层适配与数值核查

B 层将官方 LMBM 作为统一目标的优化器。适配器使用输入 maxiter 限制迭代，最多取 min(20000,10×maxiter+10) 次求值。达到进度回调上限返回 7。k 从 1 开始，maxiter=1 仅读取初值。上游全局回调不支持重入，适配层拒绝并发。R/lmbm.json 的三维二次测试在 8 步上限下以 6 次评估将目标从 8 降至 4.40×10⁻¹⁰，返回 0。统一碰撞目标由主实验回调给出。

C 层输入不重复首尾顶点的多边形、按段升幂排列的 (n,6,3) 系数及真实秒时长。逆序装入官方 Trajectory<5>，updateTraj 限制总时长小于 300 秒。模式 0 调用 getSDFofSweptVolume<false,true>，模式 1 调用 getTrueSDFofSweptVolume<true>。前者以 0.15 秒初始步长逐级细化，再在局部区间进行梯度下降。后者对内部点使用上游 GSIP 采样，初始半径 10，最多 9 轮或 |max_g| < 0.1 时停止。模式名称中的真值指官方函数名，数值误差需单独测量。内部 GSIP 原始返回为世界方向，其余分支用对应时刻的 yaw 把机体方向转回世界。外包连续几何验收独立执行。

R/queries.json 使用航向 π/2、沿世界 x 匀速平移的矩形。模式 0、1 内点均为 −0.19 m，外点为 0.18、0.19、0.30 m。选取的四个查询点与中心差分的世界梯度最大绝对差 8.23×10⁻¹¹，未据此推断不可微分支的梯度精度。R/pva.json 记录 1672 个随机分段五次多项式时刻，PVA 最大绝对误差 8.88×10⁻¹³。

另用单独的 PVA 探针读取全部 3600 条冻结曲线。与 Real-Time 采用相同采样种子 120626，覆盖端点、节点及相邻浮点时刻、段中点和随机时刻。逐条核验地图包与曲线 SHA256，独立 NumPy 按单项式求值。R/curve_errors.csv 和 JSON 记录 270176 个时刻，阈值 10⁻⁷，超限曲线为零。

|分组|曲线|时刻|位置/航向最大绝对差|速度最大差|加速度最大差|总时长最大差|
|---|---:|---:|---:|---:|---:|---:|
|pilot|50|3070|3.55e−15|1.33e−15|1.55e−15|3.55e−15|
|hard|500|30700|6.22e−15|2.22e−15|1.78e−15|3.55e−15|
|original|3050|236406|1.14e−13|1.98e−14|8.88e−15|7.11e−15|

## 复现

在仓库根目录运行。原生测试需要允许本机回环套接字。重复时为每次测试使用新的 tag，避免覆盖。正式计时期间勿重建共享库。

```bash
F=neural_swept/mf12/implicit
bash "$F/build.sh"
python3 "$F/trace.py"
OPENBLAS_NUM_THREADS=1 taskset -c 6 python3 "$F/check_query.py"
python3 "$F/check_lmbm.py"
# 已准备共同任务和 replay 环境后
bash "$F/check_curves.sh"
bash "$F/native.sh" --scene sdTunnel --tag repeat_single
bash "$F/native.sh" --scene sdTunnel --tag repeat_trace --trace --official-threads
bash "$F/native.sh" --scene sdArc --tag repeat_trace --trace --official-threads
python3 "$F/check_native.py"
```

每次原生实验目录保留 master.log、map.log、planner.log 和 run.json。插桩运行在进入后端后另存 invocations.csv 和 sample.csv。应用层观测中端错误时以 planner.log 为准。

离线检查 `check_native.py` 输出 R/native_audit.json，逐条核对求值次数、上层布尔值、日志终止码以及计数恒等式。首次执行中有 3 条上层成功与底层负码不一致的记录。
