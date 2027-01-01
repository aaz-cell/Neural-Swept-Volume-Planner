# MF12 · Real-Time-SVSDF 原生运行与调用核查

已编译 [ZJU-FAST-Lab/Real-Time-SVSDF-Planner](https://github.com/ZJU-FAST-Lab/Real-Time-SVSDF-Planner/tree/1e8e901c232b638723e464ee10733dcc5a27b278) 并实际运行 ROS 仿真。两次均观测到模拟器位置进入距目标 0.1 m 以内。按 0.1 m 占据格的完整实体解释，两次均发现低于 90 mm 的区域见证，**统一严格验收应拒绝这两条仿真轨迹**。这不能推断原生规划器将发生碰撞。

## 分层与实现来源

|层次|保留的上游实现|MF12 的修改或限制|
|---|---|---|
|A 原生系统|原厂 `run_sim.launch` 的全局随机地图、模拟感知、形状核 A*、均匀三次 B 样条、L-BFGS、模拟控制器和模拟位姿回报|只移除 RViz，用脚本给独立本机仿真触发一次固定目标，接收轨迹和姿态。官方源文件 SHA256 全部一致。|
|B 统一后端|上游 `utils/lbfgs.hpp` 及 `sv_manager` 的全时域查询和内部点处理|B1/B6 等调用方定义统一目标、局部五次轨迹映射、查询点与预算。限制求解次数，由外部完整区域验收。|
|C 同轨迹几何|官方 `getTrueSDFofBsplineSweptVolume<true>` 与 `getSDFofBsplineSweptVolume<false,true>`|用精确的分段五次 P、V 访问器和指定多边形的局部 SDF 适配输入。只输出点查询，不能自行放行。|

A 级只覆盖官方固定场景一次配置、两次运行，原生系统未逐张迁移 MF11 公开地图。其 0.1 m 二维地图、固定 [-10,10]² 坐标范围、滚动局部目标、传感器视野和离散形状核与 MF11 的缓存问题不同。在直接复用上游演示的条件下，不能把 B 级求解器回调成绩当作 A 级全系统同地图结果。保留 B 和 C 两个独立对照处理共享轨迹。

### 获取和复现

固定提交 `1e8e901c232b638723e464ee10733dcc5a27b278`，上游日期 2025-05-05。第一次下载使用 `git -c http.version=HTTP/1.1 clone --depth 1`，复现脚本缺少本地检出时会下载并切换到确切提交，同时拒绝使用已修改的检出。仓库没有根目录许可证文件。本项目仅维护入口、构建兼容补丁和证据，复现时从上游取得源码。

在本仓库根目录执行。需要 Bash、Git、GNU C++ 17、gfortran、Eigen、ROS Noetic、catkin、PCL、Python 3、NumPy 和 Matplotlib。A 级依赖支持本机回环的环境。复现时停止正在使用待生成动态库的计时进程。

```bash
F=neural_swept/mf12/realtime
R=results/mf12/realtime
bash "$F/build_native.sh"
bash "$F/build_query.sh"
bash "$F/build_lbfgs.sh"
python3 "$F/test_query.py" > "$R/logs/adapter_checks.log"
bash "$F/launch_native.sh"
bash "$F/launch_native.sh"
python3 "$F/native_metrics.py"
python3 "$F/plot_native.py"
```

上游检出路径为 `results/mf12/vendor/realtime`。构建使用其 Git 归档副本，所有产物保存在 `results/mf12/realtime` 下。初次构建的失败日志为 `logs/catkin1.log`。本机 ROS 头包含的 log4cxx 需要 C++17 的 shared_mutex，且并行构建有机器人消息头生成顺序问题。仅在构建副本 CMakeLists.txt 将 C++14 切换为 C++17，再先构建 `robotstatemsgs_generate_messages`，完整构建成功。兼容差异见 `native_cxx17.patch`，完整日志见 `logs/catkin2.log` 和 `logs/catkin_reproduction.log`。脚本复检所有已跟踪的 cpp、hpp、h、launch、yaml 文件，记录见 `official_sources.sha256`、`logs/source_check.log` 和 `binaries.sha256`。未修改源仓库。四线程原生演示与单线程 B/C 层计时分开。

### 原生执行路径

下述相对路径均以官方仓库的 `src/` 为根。控制器只从三次样条生成模拟姿态，未接入底盘。

1. `plan_manager/launch/run_sim.launch` 使用默认 ArcShape、地图随机种子 53257、200 个边长 0.1 m 的障碍物、7 m 传感范围、360° 视场、地图分辨率 0.1 m、重规划周期 80 ms、四个 OpenMP 线程。规划器 max_vel、max_acc、omg_max、alpha_max 分别为 2、8、1、5。仿真起点 (-6.8,-6.1,0)，`PlanManager::goal_callback` 在 fixed 模式第一目标固定为 (-2.26,7.76,0)。
2. `plan_manager/src/plan_manager.cpp:108–149` 调用 `AstarPathSearcher::AstarPathSearch` 和 `getPathAndCollisionPoints`。姿态离散 36 份，路径先截到不超过 15 个搜索节点，长度大于 10 时还会降采样。绕碰轮廓核使用 0.08 m，收集候选点的膨胀核使用 0.7 m。对截取路径按位交集提取地图格，去重，剔除至少有 3 个四邻居的内部格，转成栅格中心点。详见 `planner_algorithm/src/front_end_astar.cpp:291–426` 和 `swept_volume/src/swept_volume_manager.cpp:76–139`。
3. `planner_algorithm/src/BSpline_optimizer.cpp:61–220` 依次执行 `InitializeBspline`、`optimize_lbfgs`、`evaluate`。时间间隔由路径和速度上界估计，仅优化中间控制点，首尾各固定三个。内部调用 `calcSweptVolumeCostParallel`（283 行），每个候选点调用 `getTrueSDFofBsplineSweptVolume<true>`（332 行），随后用 `calcYawGrad`、`calcQGrad` 回传至控制点。
4. `swept_volume/include/swept_volume/swept_volume_manager.hpp:196–330` 先通过 `choiceBsplineTInit` 从 0.1 s 开始逐层减小到 0.0001 s，再对时间在种子 ±3.4 s 范围内执行 `gradientDescentBspline`，后者位于 `swept_volume/src/swept_volume_manager.cpp:153`。外部点直接返回。内部点启用 `SampleSet2D::initSet`，按官方 GSIP 近似搜索修正半径和方向，初始角步长 π+0.1，半径步长 1.5，当 max_g 大于 -0.1 或 iter 大于 8 时退出。调用名中的 True 不提供严格精度保证。
5. `utils/lbfgs.hpp` 使用 mem_size=16、g_epsilon=0.001、max_iterations=20、max_linesearch=16、past=3、delta=0.001。退出码 0 表示梯度收敛，1 为停止准则，-1009 为线搜索触顶，-1008 为迭代次数触顶。原生 `PlanManager` 未按此返回值分支，调用空的 `Time_ReAllocate` 后将样条发布到仿真话题。发布次数、优化收敛次数和严格安全次数应独立统计。

### A 级运行证据

每轮输出在 `demos/<运行号>/`，保留 `offline.launch`、`native.log`、`map.json`、`plans.json`（控制点、节点向量及规划和起始时刻）、`poses.json`、`report.json`、`metrics.json`。两次目录为 `1798773481678531273` 和 `1798773486120091271`。两次地图 SHA256 一致，均有 1236 个占据中心。各自使用独立本机端口，运行时间重叠，以下仅为兼容性和原生行为记录，不能与单核实测比较延迟。启动期间两次均有 10 条激光器等待全局地图的信息，记录器确认收到地图和局部点云后才发送模拟目标。

|运行|发布样条数|迭代日志条数|返回码 0 / 1 / -1009 / -1008|第一条消息延迟 ms|规划日志均值 / P95 ms|记录时长 s|末位姿位置误差 mm|
|---|---:|---:|---:|---:|---:|---:|---:|
|1|115|1009|10 / 57 / 37 / 11|1241.53|82.21 / 159.64|13.560|93.98|
|2|131|1298|22 / 57 / 38 / 14|1236.97|72.88 / 139.77|13.423|86.67|

两次第一段均为 10 个控制点、1.59449 s，终点 (-4.2,-3.4) 离全程目标仍有 11.327 m。监测脚本观测到距目标小于 0.1 m 即退出，最长 25 s，未要求最终航向、停稳或连续安全。两次末航向分别为 0.349 和 6.108 rad。后台单次规划用时取日志的 all of plan time，前端均值 12.25、11.02 ms，首次规划均超过 1.22 s。

**独立拒绝证据。** 对每个记录的机器人位姿直接按 `utils/shape.hpp:59–70` 的 ArcShape 公式重算。先检查原生占据中心，再在每个 0.1 m 格子内沿两轴偏移 ±0.0499 m。只需存在一个格内点距离小于 90 mm，即可否定完整区域满足净空。逐样本没有见证时不能据此证明安全。

|运行|中心采样最小值 mm|区域违反见证 mm|代表世界坐标 m|记录时间 s|
|---|---:|---:|---|---:|
|1|123.77|57.41|(-2.2999,6.9999)|13.346|
|2|117.55|46.99|(1.5001,6.1001)|8.212|

时间为记录器相对目标触发的接收时间。距离属于记录的仿真姿态及栅格几何，不能外推至原始随机障碍物解析表面。两次验证均拒绝，没有将中心距离用作放行条件。图见 `demos/native.png`、`native.pdf`、`native.svg`。

### B/C 级接口与单测

`build_query.sh` 直接包含官方完整的 `swept_volume_manager.hpp`，从 cpp 的 `updateBsplineTraj` 开始逐字编译其后端定义。头文件里的地图和调试消息类型由 `compat/plan_env/sdf_map.h` 隔离。前端栅格方法只在原生目标使用。新 `polygon.hpp` 继承上游 BasicShape，边投影和奇偶法计算简单非凸多边形的局部 SDF，局部梯度沿用 1e-6 中心差分。`compat/utils/NURBS.hpp` 按本项目五次多项式升幂系数、分段局部秒求值，不先近似拟合三次样条。原生 manager 仅在时长小于 300 s 时会写入时长，适配器超界直接返回错误码 3。

`libmf12_realtime.so` 仅导出 `mf12_query`。mode 0 调用官方时间最小距离，mode 1 调用包括内部点处理的官方 SVSDF。外部点以及 mode 0 的导数旋转回世界系，mode 1 内部点直接使用官方返回的世界方向。对轨迹平移导数需换符号。它们可用于引导优化，接触切换或内部分支不能保证是返回值的精确导数。`libmf12_lbfgs.so` 的 `mf12_optimize` 调用上游 `lbfgs::lbfgs_optimize`，上限由统一后端显式传入，回调函数定义了与演示不同的目标。两个动态库均隐藏其他符号，防止两个算法的符号冲突。

`test_query.py` 生成只增加计数器的私有副本，差异为 `counters.patch`。两种模式共 8 个调用，插桩和正式库输出逐元素完全相等。2 s 匀速直线 x=t−1，矩形半长 0.2、半宽 0.1，y、yaw 为零。下表中次数依次为官方 true、近似搜索、时间梯度下降、GSIP 初始化。

|mode|世界查询点 m|距离 m|时间 s|世界点梯度|次数|
|---|---|---:|---:|---|---|
|0|(0.016,0.04)|−0.060000|0.9|(0,1)|0 / 1 / 1 / 0|
|1|(0.016,0.36)|0.260000|0.9|(0,1)|1 / 1 / 1 / 0|
|1|(0.016,0.04)|−0.060000|1.0|(0,1)|1 / 3 / 3 / 1|
|1|(0.016,−0.04)|−0.060300|0.9|(0.09983,−0.99500)|1 / 3 / 3 / 1|

最后一行解析距离 −0.06 m，数值微分约为 (0,−1.00500)，与官方方向有可测偏差。该例是角离散有限精度的反例。测试还核查旋转后的端点、非有限输入和超时长拒绝。种子 120625，1、2、5、10、20、50 段随机五次曲线共 6238 个时刻，包含所有拼接点，和独立 NumPy 幂基求值比较，P、V、总时长最大绝对差为 7.11e−15、2.84e−14、0。此接口不请求加速度。二次函数的 L-BFGS 适配测试调用 5 次目标，返回 0，求得 (0.12,2.34)。见 `adapter_checks.json`、`logs/query_build.log`、`logs/lbfgs_build.log`。

### 论文与公开实现

Yijin Wang、Tingrui Zhang、Mengke Zhang、Shuhang Ji、Xiaoying Li、Fei Gao，[*Any-shape Real-time Replanning via Swept Volume SDF*，IROS 2025](https://doi.org/10.1109/IROS60139.2025.11246875)。核查采用[作者公开稿 §IV-C、§V-A](https://bigdoubi.github.io/data/paper/iros2025_wang.pdf#page=5)。稿件定义三次安全惩罚、jerk 平方积分和动力学可行性项。论文单独比较 B 样条与 MINCO 时只保留权重 60 的安全项。[固定提交的 evaluate](https://github.com/ZJU-FAST-Lab/Real-Time-SVSDF-Planner/blob/1e8e901c232b638723e464ee10733dcc5a27b278/src/planner_algorithm/src/BSpline_optimizer.cpp#L182-L214) 实际采用权重 500 的平方安全惩罚，阈值 0.073 m，加控制点二阶差分平方和，`calcFeasibilityCost` 调用被注释，`Time_ReAllocate` 立即返回。故本次原生演示复现的是该公开提交的实际运行行为。文中参数、论文硬件和原始实车效果均未复现。任何需要 90 mm 的统一实验仍须单独执行连续区域验收。

### 三组真实输入的时间访问器复验

在根目录执行 `bash neural_swept/mf12/realtime/check_curves.sh`。脚本绑 CPU 5，单独编译 `check_curves.cpp` 为命令行探针，直接包含计时库使用的 `compat/utils/NURBS.hpp`，无需重建任何动态库。按组先校验每个任务包与 manifest 的 SHA256，用 MF11 的 `protocol.coeff` 还原双精度系数并核对 `curve_sha`。对每条曲线检查首尾和全部拼接时刻、内部结点两侧各一个相邻浮点数、各段中点、32 个随机时刻（种子 120626）。探针使用实际的 `getPos`、`getVel`、`getPosAndVel` 和 `getTotalDuration`，对照用 NumPy 的幂基和显式导数计算。拼接点对照取左段，适配器取右段，同时检验连续性。位置和速度分别含连续角、角速度。三个量均以最大分量绝对误差 1e−7 为阈值。适配器没有加速度入口，未验证加速度。

|输入|曲线数|时刻数|最大位置误差|最大速度误差|最大总时长误差|超限曲线|
|---|---:|---:|---:|---:|---:|---:|
|pilot|50|3,070|1.95e−14|6.33e−15|3.55e−15|0|
|hard|500|30,700|2.04e−14|7.33e−15|3.55e−15|0|
|original|3,050|236,406|1.71e−13|2.07e−14|7.11e−15|0|

全部 3,600 条初始曲线、270,176 个时刻均通过。最大位置误差出现在 `room.16room_000.map.487`。逐曲线结果、汇总、日志分别为 `results/mf12/realtime/curve_errors.csv`、`curve_errors.json`、`logs/curve_errors.log`。该检查只验证给定系数的求值一致性，未验证上游 SVSDF 方向导数或时间最小值的全局最优性。
