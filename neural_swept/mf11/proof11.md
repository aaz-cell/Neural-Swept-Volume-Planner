# MF11 • 逐任务证据包

独立审查历史静态基准上 **3,850 个全局起终点任务** 和其中 **3,050 个固定首窗**。检查轨迹或排除理由各一份。这里给出的构造允许离线求解，不能拿来估计 35 ms 在线成绩。解包后在根目录操作。推荐 Linux 与 CPython 3.10+，无需 pip、求解器、ROS 或 GPU。

## 运行

先在压缩包所在目录执行 `sha256sum -c mf11-proof.sha256` 并解压。`CHECKSUMS-proof.json` 还提供每个成员的 SHA256。包里只有本项目的脚本、任务表、轨迹及证明输入。地图和原场景从各自服务器读取，下载前请核实使用条件。`neural_swept/mf10/sources.json` 给出 11 个原文件的 URL、长度和指纹。

```bash
python3 -I neural_swept/mf11/retrieve11.py
python3 -I neural_swept/mf11/evidence11.py check --workers 4
cat results/mf11-checks/portable/evidence/summary.json
sha256sum results/mf11-checks/portable/evidence/checks.csv
```

有历史原始文件时，可将前两行替换成以下两行，路径为含 9 个 ZIP、PGM 和 YAML 的同一目录。

```bash
python3 -I neural_swept/mf11/retrieve11.py --offline --raw /path/to/raw
python3 -I neural_swept/mf11/evidence11.py check --workers 4 --raw /path/to/raw
```

再次运行同一命令可继续。原料、程序或已完成表变化会报错，程序不会在已有目录混入另一版本。首次审稿请使用新目录，例如加上 `--out results/another-check`。不要从未知来源导入已完成标志。核查代码不使用供求解器训练的特征、标签或时间。

## 结果如何阅读

检查结果的预期 SHA256 为 `152b86717f03ca3dbb87c710c910320809624c2de33bd6a4629d6cd3b6ec4355`，对应 `portable/evidence/checks.csv`。表中每行一个 uid。`route` 表示允许重新布置内点和时长的全程任务，`window` 表示保持局部拼接与时长的原始首窗。两列不能合并为一个计数。`plan` 与 `whole` 列保存首窗和全程构造的系数指纹。

|范围|有轨迹 plan|端点 fixed|位姿阻隔 cut|环形阻隔 chain|时长 duration|
|---|---:|---:|---:|---:|---:|
|有效整路 3,295|3,123|0|122|50|0|
|固定首窗 3,050|2,645|284|67|50|4|

另有 555 个全局端点已违反安全间距，245 个有效任务无需局部修复。由于拼接条件与余下路段不同，17 个任务局部有解但整路受阻，250 个任务局部无解但重新规划整路有解。重构的任务分层及中间证据保存在 `portable/{scope,cutset,portals,full,routes}/`。任何证据冲突、缺项、地图或轮廓不符均使检查失败。验证器输出未决时不能据此宣称碰撞或不可能。

`portable/start/checks.csv` 给出未修复输入的连续复核。245 个直接通过任务全部符合。原分配到修复的 3,050 项中，1,468 个有支撑时刻的违反，1,576 个支撑时刻合格却存在段内违反，另 6 个首窗原已安全。`knot` 与 `interior` 行中的 `segment` 从 0 编号，`numerator / denominator` 是该段内时刻占比。实体编号和材料片可定位实际违反。保留全部原标签，6 个安全输入不计为消除违反。

## 范围

- 从 BARN world 圆柱、MovingAI 完整占据格、Nav2 PGM 与 YAML 重建地图。场景地址与端点逐条核对。50 对 Nav2 起终点是原研究自定义任务。用 `start11.py` 从原地图重建历史诊断点云，只为核对每个支撑数组、时长、点云拼合的 SHA256。验证初始五次曲线插值、边界与块内 C4，保留原 MF10 首窗索引。未复现历史 A* 的并列路径选择或前端计时。
- `verify_capsule11.py` 与 `wholecase11.py` 复核二进制双精度多项式、边界、动力学及全程 90 mm 间距。首窗 31,115 条记录去重后 9,585 条轨迹，整路 3,123 条。弧度连续展开，整路末端允许整周。
- `scope11.py` 检查固定端点与 Nav2 包围链。`cutset11.py` 只剔除能证明整个位姿盒均违反间距的单元，在其余单元外包图上检查端点连通性。`portcheck11.py` 用必经界面的行程下界排除四个超出允许时长的窗口。负证据要求连续物理路径。不能用数值拼接容差构造跨障碍瞬移。
- 结论限于该静态地图、指定自由 SE(2) 刚体、给定起终点和验收定义。没有检验观测地图误差、差速执行、任务可见性或学习性能。
## 如何复核点验与完整区域不一致

`portable/sampling/checks.csv` 记录初始曲线首次在均匀时刻发现违反的层数。`first=0` 表示在支撑时刻发现，正整数 $k$ 表示每段 $2^k$ 等分，−1 配合 `origin` 区分原本安全的六条。初始曲线中的 `street.Milan_2_256.map.636` 在每段 128 等分的全部采样时刻至少有 90.069 mm 净空，且旧点云在整个时间连续满足要求。`portable/alias_edge/summary.json` 中该案例的真实违反时长介于 18.695682 与 18.695796 毫秒。时长由整段叶区间求和得到，`uncertain` 同时计入上界，未计入下界。

`portable/mf10_public.csv.gz` 仅为旧实验统计表。`capsule_after.json.gz` 是在当前工作区用历史求解器、种子和输入重新计算的 2,502 条点验合格的候选。在 18 项历史统计相同的前提下进行对照。历史 CSV 没有完整候选系数哈希，无法独立证明原始和重建系数逐位相同。这里只核验重建轨迹在原点云和实体上的实际表现，不利用这些候选生成任何在线结果。

- `portable/after/checks.csv` 中 `point_resolved=1` 的候选有 2,502 条。历史 1,659 个真实违反见证在全实体复核中全部得到确认。旧验收成功、未决或超时标签保留。
- `portable/components/checks.csv` 给出这 1,659 条的独立净空分层。范围为 `lower_um` 含下界、`upper_um` 不含上界。`overlap` 需要有严格内部见证，六个都是越过地图外边界。单独的 `cells_` 和 `boundary_` 列仅用于归因。所有行均拒绝，诊断分界不能用于放行。
- `portable/transition/checks.csv` 将每个任务上已复核的 `jointcover_original/gate_joint` 系数哈希与初始输入及旧判定配对。3,050 个启动任务中，2,634 个有合格返回，其中 2,628 个同时有输入违反见证。旧点验合格、实体拒绝的 1,659 条中，有 1,637 条由原始输入重新求解并通过。另 21 条固定端点不满足，1 条位姿空间被阻隔。相同编号不表示两版的轨迹相同。

如需只重查代表反例，可以在完整命令成功后执行下列步骤。输出仅写入自建复核目录。脚本对归档的多项式重新计算，不信任曲线图上的采样值。

```bash
python3 -I neural_swept/mf11/alias11.py --root results/mf11-checks --table results/mf11-checks/points.csv
python3 -I neural_swept/mf11/bridge_history11.py --root results/mf11-checks
```
