# V2 局部 MINCO、共享距离网络和 RViz

## 启动

本机仓库在 ~/neural_swept_ws，工作区在 ~/ns_catkin。以下命令从仓库根目录执行。launch 使用隔离的本地 ROS master，端口 19885。关闭 RViz 或在启动终端按 Ctrl+C 可结束演示。已有演示时直接操作该窗口，避免同时使用相同端口。

```bash
cd ~/neural_swept_ws
bash neural_swept/rviz.sh
# 也可关闭首条自动规划，手动指定起终点
bash neural_swept/rviz.sh auto:=false
# 换原仓库 10 m × 8 m 栅格图
bash neural_swept/rviz.sh auto:=false map_file:="$PWD/planner_experiments/maps/bench_dual_route/map.yaml"
# 同一界面运行几何消融
bash neural_swept/rviz.sh method:=geometric_selective
```

默认从 bench_random_obstacles_seed1 的 (1.5,1.5,0.65) 到 (8.5,6.5,0.65)。在白色自由区用 **2D Pose Estimate** 按下拖动设起点和方向，**2D Nav Goal** 拖动设目标及方向。已有一对位姿时改变任一端都会触发规划。紫色为通过验证的路径，青色为按仿真轨迹时间循环显示的 T 形轮廓。初始曲线的绿、黄、红、蓝分别为普通、临界、疑似碰撞、保护段。顶部显示选中的求解方式和非零网络项个数。开阔环境网络项可能为零。重新规划失败时删除旧回放。视图按默认地图配置，换尺寸时用 Move Camera 平移和缩放。

只显示规划结果，没有发布底盘控制命令。启动脚本、launch、配置和回放分别在 neural_swept/rviz.sh、isweep_planner/launch/neural.launch、config/neural.rviz 和 src/ros_interface/isweep_planner_node.cpp。订阅 /initialpose 和 /move_base_simple/goal，发布 /isweep_planner/trajectory 和 /isweep_planner/swept。交互测试会覆盖演示中的位姿，只对测试 master 执行。

```bash
source ~/ns_catkin/devel/setup.bash
ROS_MASTER_URI=http://127.0.0.1:19885 ROS_IP=127.0.0.1 python3 neural_swept/rviz_test.py
```

## 构建与重复实验

ROS 和 SDL 依赖见 [V1 环境文档](neural_swept_training.md)，另需 tf2_ros、RViz、ffmpeg、系统 OpenCV、Pillow、Noto Sans CJK。训练环境另需 PyTorch、PyYAML、NumPy 和 Shapely 2。这里 Shapely 2.0.7 单独放在 ~/ns_catkin/deps/py。训练默认路径已有实测模型，以下重训另建目录，避免覆盖。

```bash
bash neural_swept/compile.sh
bash neural_swept/compile.sh run_tests
source ~/ns_catkin/devel/setup.bash
catkin_test_results ~/ns_catkin/build/test_results
# 已有模型可以直接运行对照
bash neural_swept/compare_v2.sh
# 完整重训，CPU 机器可改 DEVICE=cpu
DEVICE=cuda WORKERS=12 bash neural_swept/train_v2.sh results/v2/retrained
NS_MODEL="$PWD/results/v2/retrained/shared.txt" bash neural_swept/compare_v2.sh
bash neural_swept/rviz.sh model:="$PWD/results/v2/retrained/shared.txt"
```

若训练中断，用设置过 PYTHONPATH 的训练 Python 执行 neural_swept/multitrain.py 数据目录 --resume --device cuda。--eval 重新评估并导出。neural_swept/heldout.py 接受旧模型目录和新模型目录，用旧 T 形测试集做配对评估。新旧网络输入不同，需要各自训练，缺失或错版模型走几何查询。原有 V1 命令和参数文件保持可用。原 report.py 的曲线重建针对 V1；新实验使用 study.py 和已支持实际系数的 playback.py。

## 实现

- NS_CONFIG 指向 isweep_planner/config/minco_swept.yaml 时启用新分支。minco_local.cpp 复用 MINCO_S3NU。初值一次全轨最小 jerk 求解，最短分段时长 min_dt，初始平移和角速度由 speed 和 omega 设定，按动力学峰值缩放时长。内部 knot 不要求停车。检测后将释放变量合并为不相交子区间，固定外边界的位置、速度、加速度和各段时长。仅重新构造这些子区间。propogateGrad 通过带状系统的伴随求解传递系数梯度。jerk、参考偏离、线角速度及加速度超限、障碍项参与更新。初值调时后局部时间固定。
- 位置和角速度使用四次 Bernstein 控制点范数上界。每窗五个真实多项式位姿的瞬时 SDF 最小值减去 (v_bound+r·ω_bound)Δt/8 和占据单元半对角线得到下界。仅排除下界足够大的查询。外层保留可疑点的多极小值精化，最终经过原几何、端点和动力学 gate。此方法不依赖网络的安全分类。精化窗口和独立验证仍是数值方法。
- shared.h 的输入为五个时刻的局部障碍坐标及多边形 SDF，再拼接四维包围盒。双层 48 宽 SiLU 编码器输出两个相对最小采样距离的残差，前向及梯度用 Eigen 按列批量计算。每个时刻的点梯度经车体变换，乘以实际秒数的多项式基底，再传给 MINCO。网络头一用于最小瞬时 SDF，预测为内部且 use_volume 开启时用头二的扫掠并集距离推动修复。margin 为神经代价的保守距离偏移，batch 为单次最大查询量。阈值和权重见 YAML 中文注释。几何下界筛选、局部 SDF 特征与安全验证仍耗时，trace 的 neural_ms 只含网络批推理与反向。
- multidata.py 使用四个仓库轮廓，按轨迹组拆分。第二标签由 Shapely 对采样实体及各边相邻姿态端点凸包求并，再算到并集边界的带符号距离。旋转由短弦逼近，属于扫掠并集数值标签，未声称连续解析真值。首批未合并中间位姿的结果存在明显伪孔，已停用 results/v2/formal。有效批次为 results/v2/shared，48 段，每 53 组取一组复算 96 段，组内最大误差的中位数 0.055 mm，最大值 4.135 mm。未用原 MINCO 规划的复杂曲线训练全部标签，当前训练是合成运动，真实地图用于规划验证。
- 模型白名单为 T、长矩形、L 和十六边形近似圆，匹配允许起始顶点不同及顺逆序变化。包围盒和局部 SDF 不是任意形状的完备编码，未见过的轮廓回退。CUDA 用于 PyTorch 训练和推理验证，在线 C++ 为 CPU。
- 原拓扑使用确定性的 Halton 序列，原 seed 仅写入记录。新 experiment 配置 neural_minco.yaml 选择 seed_roadmap，在独立进程注入 ISWEEP_HALTON_OFFSET。1、7、23 对应序列偏移 0、5982、21934，同任务两种方法完全一致。原配置仍使用偏移零。study.py 核对进程日志中的真实偏移。保留早期未改变序列的 study-vcXX3KZb，不能作为三种采样的证据。

## 本机实测与复核（2026-12-22）

结果在仓库本地 results/v2/ 下，权重和运行记录不随 Git 分发。

- shared/ 为 RTX 4090 上训练 180 轮的四轮廓模型。按 20000 条合成运动拆分为 512000、64000、64000 个训练、验证、测试查询。metrics-cuda.json 中最小瞬时距离 MAE 1.304 mm、RMSE 3.916 mm、梯度余弦 0.9734、最大高估 72.565 mm。并集距离 MAE 2.611 mm，内部 4.019 mm。碰撞漏检率 1.136%，加 4 mm 裕度后 0.504%，误报率升至 5.374%。C++ 对照 4096 个查询，4095 个有效，输出与 PyTorch 的最大差小于 1.75e-7 m，查询点梯度最大差小于 4.1e-7。域外拒绝不计入误差。
- shared/same_test.json 固定 V1 的 3840 个 T 形测试查询，MAE 从 6.331 mm 到 1.566 mm，原始碰撞漏检率从 4.17% 到 0.63%。加 4 mm 后漏检率 0.145%，误报率 5.06%。这是距离模型的误判率，规划仍需独立验证。
- study-VYrOYgMa/ 为有效的五地图、三个 Halton 偏移、两方法配对实验。metrics.jsonl 记录逐次数据，summary.json 汇总，study.png 和 report/playback.mp4 用于查看。批次检查无错误和警告。两种方法均有 15/15 可执行结果，12 s 预算内几何 14/15、神经混合 15/15。中位总耗时分别为 901.4、916.6 ms，均值 1987.6、2050.0 ms。两组各调用 13 次严格后端。神经模型加载 15/15，12/15 有非零神经代价。未观察到整体提速，样本量不足以推断预算成功率优劣。
- T 形双障碍种子 1 的 V1 到 V2 平滑代价 32.81 → 2.08，内部停车点 22 → 0，轨迹时长 21.66 → 16.37 s。V2 神经查询 280 个分为 18 批，非零项 153 个，网络部分 1.06 ms，几何精查 119 次。V1 逐点 2608 次约 79 ms，模型、轨迹和筛选均有变化，不能单独归因于批处理。
- missing/ 模型缺失走几何，神经查询零次。v1-regression/ 和 baselines/ 的 V1、full_strict、full_r2、current_full 单例均可执行。interactive.log 记录四次起终点更新、轨迹和动态标记检查，rviz.png 为本机窗口。仅在 ROS 可视化和离线规划环境验证，未做实车实验。
