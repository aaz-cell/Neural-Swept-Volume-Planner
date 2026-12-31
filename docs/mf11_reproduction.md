# MF11 从干净目录复现

代码入口为 [reproduce11.sh](../neural_swept/mf11/reproduce11.sh)，从仓库顶层调用。程序只做离线计算。先跑不需要下载地图的 `api`，再跑 `smoke` 和全流程。机器上的原研究目录 `results/mf11`、`models/mf11` 留给历史记录，复现实验应另选输出目录。

## 1　基准代码与环境

- 应用仓库基线 `63ebcda36228725306bb231262240eb5c8279f5e`，分支 `feature/neural-swept-distance`。MF11 位于其上新增的独立目录。仅取该提交会缺少 MF11，须同时保留本次新增的 `neural_swept/mf11/`。发布包可解到该基线的副本中。不要把个人工作树退回该提交。
- Linux x86-64、Bash、GNU coreutils、util-linux 的 `taskset`、GCC/G++ 11.4、binutils，Eigen 3.4 位于 `/usr/include/eigen3`。旧版几何辅助库间接包含 Boost 和 `/opt/ros/noetic/include` 下的 ros、rosconsole、xmlrpcpp 头文件。只参与编译，整个过程无需启动 ROS 节点、仿真器或硬件。保留 `isweep_planner/include` 和 `isweep_planner/src/env/polygon_sdf.cpp`。
- CPython 3.10，版本见 [requirements.txt](../neural_swept/mf11/requirements.txt)。正式运行的 PyTorch 为 2.8.0+cu128，模块使用 CPU。OSQP 和 Clarabel 只用于独立对照、固定时长反例与高精度复核。仓库里若存在额外的 Python 路径，`env.sh` 和 `execution.json` 可用于检查实际导入版本。
- 保留仓库已有 MF1–MF10 代码、索引、模型与发布包。`restore11.py` 在新目录恢复 MF10 表，逐文件核对 `index11.json`。优先读取现有表，也支持从仓库 `results/mf10_report.zip` 取出。历史模型及 `results/mf7/{train,val,hard,ID}.csv` 需随项目保留。只加载自己创建的可信本地缓存。
- 从有效 CPU 集选一个逻辑核。以下按主机原实验选 8，若系统无该核，可用 `python3 -c 'import os; print(sorted(os.sched_getaffinity(0)))'` 查看可用集合。时间比较要固定同一核，并尽可能避免其他负载。

已有满足版本的环境可直接指定 `P`。新建环境示例如下，系统头文件另按上述位置提供。

```bash
python3.10 -m venv /tmp/vanilla-mf11
source /tmp/vanilla-mf11/bin/activate
python -m pip install -r neural_swept/mf11/requirements.txt
export P="$(command -v python)"
export MF11_CPU=8 WORKERS=6
export MF11_OUT="$PWD/results/mf11-replica"
export MF11_REBUILD_INPUTS=1
unset PYTHONOPTIMIZE MF11_TUBE
bash neural_swept/mf11/reproduce11.sh api
```

`api` 编译隔离的历史辅助库和当前几何内核，执行参数错误、固定边界、局部与整路、超时、拒绝注入、细分辨率、圆柱和独立复核测试，最后运行 `example11.py`。示例只有一块完整的 1 m 正方形障碍，第四个内点在障碍物中。示例有意给冷启动 500 ms，不能当作正式 35 ms 性能。可检查 `$MF11_OUT/logs/example.log` 和 `$MF11_OUT/example/repair.npz`。此例的分段总时长 20.8 s，原始轨迹穿过实心格，复测修复后返回的保守净空下界约 90.763 mm。

## 2　公开文件与离线镜像

原始地图的使用和再分发应遵循各来源条件。当前结果包只保留说明、下载入口、摘要、任务号和派生证据，不捆绑第三方原始数据。

- 原 BARN、MovingAI 与 Nav2 由 `neural_swept/mf10/download10.py` 提供。`smoke` 及更大试验先核对原始数据包。如果仓库没有该本地缓存，脚本选择新结果目录的 `archives` 下载。所有初始任务都按 MF10 生成并与历史索引核对。
- 两份 ROS 2 来源见 [地图说明](mf11_public_benchmarks.md)。`slam_source11.py` 按 `slam_sources.json` 中版本与路径读取文件并验证 SHA256。训练数据、选择阈值与教师计算均不使用这些地图。
- 最新独立确认使用 [Moving AI 静态位图及场景包](https://movingai.com/benchmarks/mapf/index.html)。额外的 `mapf-map.zip`、`mapf-scen-even.zip` 使用 `maps2.json` 固定下载源和摘要。若上游内容变化会直接报错，不能自动换一批题。
- 需要离线运行时，应在第一次调用 `api` 或 `full` 前设定以下三个目录。`MF11_SLAM` 中保留 `glass/`、`warehouse/` 的源文件相对路径，`MF11_MAPS2` 直接放两个原始 zip。已有本项目实测目录时可使用以下命令。新机器自动下载时请跳过本段。

```bash
export MF10_DATA="$PWD/results/mf10/raw"
export MF11_SLAM="$PWD/results/mf11/raw"
export MF11_MAPS2="$PWD/results/mf11/raw/maps2"
```

## 3　一键运行和断点续跑

```bash
bash neural_swept/mf11/reproduce11.sh smoke
bash neural_swept/mf11/reproduce11.sh full
```

第二条可直接从空输出目录执行。脚本限定单线程 BLAS 和 OpenMP，主要在线评测绑核。`WORKERS` 只影响离线作业。完整运行需要多小时，磁盘需预留历史仓库以外的临时空间，建议至少 8 GB 并额外考虑安装包空间。运行中断后在相同机器、相同源码和同一 `MF11_OUT` 下再次执行 `full`。完整命令记录在 `logs/commands.txt`，每一阶段有独立 `logs/<步骤>.log`，成功后才写 `done/<步骤>`。输出目录代码标识不匹配会拒绝混跑，修改源码后选择新目录。保留中断日志和已完成地图的检查点。未完成长步骤从其最近的分片或阶段边界恢复，不能承诺每个子循环都逐指令恢复。

| 入口 | 内容 | 依赖 |
|---|---|---|
| `build`、`api` | 本地隔离编译、可调用示例 | 历史代码、模型、索引 |
| `smoke`、`tests` | 小型闭环，几何、梯度、退化、拼接和搜索测试 | 原始地图 |
| `freeze`、`data` | 原始 3,850 条索引，追加清单和独立程序图 | 地图缓存或可联网 |
| `train` | 几何与时序 Oracle、3 类网络各 3 种子、冻结验证决策 | 自动先跑 data |
| `pilots`、`formal` | 开发对照、固定正式组和封存组 | 自动先跑 data 和 train |
| `diagnose`、`report` | 反例、配对区间、基础图表 | 上游完整分组 |
| `math` | 整数证明、时间界、子问题对照、城市图和闭合账本 | 前述完备报告 |
| `late` | 加速核、同钟验证、全新位图、最终审计与追加图表 | math 的完整结果 |
| `full` | 核心协议，含原始任务、数学核对、共享树、迁移和初步独立检查 | 常规复现 |
| `complete` | 核心加外部优化器、联合验证、细格任务、C6 接续及完整归档核查 | 第 11 节附加输入，预留多小时 |

`tests` 与 `smoke` 覆盖不同项目，`api` 是无外部地图实例。`full` 跑测试、真实输入和核心阶段，后续扩展试验使用 `complete`。局部关键数据写入 `frozen.csv`、`sealed/tasks.csv`、`city/tasks.csv`、`maps2/tasks.csv`。检查重复运行时要比对排除 `front_ms` 后的逻辑清单，计时和压缩包字节不应作为任务一致性的唯一判断依据。

## 4　使用研究接口

```bash
# 在 api 或 full 通过后，保持 P、MF11_OUT、MF11_CPU 与构建时一致
source neural_swept/mf11/env.sh
export MF11_INDEX="$MF11_OUT/mf10-index"
export MF7_OUT="$MF11_OUT/compat/m7" MF5_OUT="$MF11_OUT/compat/m5"
export MF6_OUT="$MF11_OUT/compat/m6" MF2_BUILD="$MF11_OUT/compat/m2"
export MF3_OUT="$MF11_OUT/compat/m3" MF4_OUT="$MF11_OUT/compat/m4"
export MF7_MODEL="$PWD/models/mf7" MF11_MODEL="$MF11_OUT/models" MF11_TUBE=axial
taskset -c "$MF11_CPU" "$P" neural_swept/mf11/example11.py
```

[entry11.py](../neural_swept/mf11/entry11.py) 提供 `footprint(vertices)` 和 `World(occupied,resolution,origin,cylinders=False)`。用以米为单位的简单多边形，布尔占据矩阵按局部 y 递增、列沿 x 递增，未知格由调用者标为占据。默认整格为封闭矩形。圆柱模式只适用于像 BARN 那样每格中心一个内切柱的明确场景。地图变化要重新初始化。

- `world.repair(name,poses,durations,cap_ms=35.,strategy='gate',review='nested')` 输入 (n+1,3) 位置和连续展开航向、n 个分段时长。端点 PVA 条件为给定位置和姿态，零速度、零加速度。策略可能重构内部结点，必须一起读取返回的 `coefficients` 和 `durations`。`base` 保留初始分段，`detour` 限细方格。`review='nested'` 在截止内加共享的独立几何谓词，`'deadline'` 分层计算。默认 `'archive'` 的慢速重放在后端截止外单列，返回前仍可否决。
- `world.replan(name,source,target,cap_ms=500.,strategy='bucket')` 的起终点是整数行列对。普通图航向取地图坐标轴，BARN 圆柱图用世界 π/2。细方格可选 `'raster'`。返回前还经过独立完整轮廓重放。计时字段 `backend_with_adapter_ms` 和 `through_return_ms` 分开保留。
- 只有 `result.plan` 非空且 `result.stats['success']` 为真时可以读取已通过的自由 SE(2) 多项式。任何时间或节点上限、几何未决、动态不合格、审计失败均不返回该候选。接口不包含差速控制和实机执行授权。

## 5　按证据追溯

1. 先核对 `execution.json` 和源码摘要，再核对原始 manifest 和每个 `paired.json` 中固定的方法、种子和预算。
2. 以 `<实验>.csv` 的 `uid`、`method`、`reason`、`success` 与 `ms` 重算分母。对应 `tables/<实验>/summary.csv`、`paired.csv`、`by_reason.csv`、`by_map.csv`、`frontier.json` 保存分解。活跃约束、查询、步数、轨迹质量和审计计时保留在各自相关的表。空白代表没有该观测。
3. 在有系数归档的协议中按 `archive` 读 `record` 对应的 `_c` 与 `_t`，重新计算 `coef_sha`，再查 `dyadic_axial/<实验>.csv`。`verify_book11.py` 逐行校验证书、原始输入标识、归档与分母。`closure.csv` 配合 `closed/` 给出 3,050 条首个失败块的可行性账本。`scan_book.csv` 单列 ROS 2。
4. 三组导出模型在 `models/mf11` 或新输出目录的 `models/`，每个种子保留 `.last.pt` 训练检查点和 `.npz` 推理权重。基础图见 `figures11.py`、`baseplots11.py`，追加图见 `frontier11.py`、`publication11.py`，逐例回放见 `cases11.py`、`draw11.py`。原始归档须从可信目录本地生成，未经许可的地图不包含在结果分享包。
5. 不同复本的墙钟截止附近会出现真实成功差。比较方法见 `repeat11.py`。以同一批运行的配对表作为计时证据，不把不同批次通过的并集当作单次性能。

## 6　补充实验和独立复核

`full` 在 `late11.sh` 实际运行 `oneclock11.py`、`maps2.py`、`bounds_last11.py`、`resource11.py` 和 `isometry11.py`。常规复现只需第 3 节的入口。要读懂单独实验的来源，可在副本已执行到相应步骤后按下列规则检索。

- `oneclock11.json` 和 `maps2.json` 分别控制慢速逐层检查和共享覆盖树。对照任务首先读地图，再读取相同缓存初始块，首次运行全部方法预热，逐例按固定伪随机顺序执行。`trial_<序号>.csv` 加 `accepted_<序号>.npz` 完整存在才算该图已完成。改变实现、分母或排序必须新开目录，复用旧表不构成重测。
- `resource11.py check` 取每一类开发地图的第一条修复任务。检查固定 8 步重放与原始接口、入口输入不变、额度拒绝及变量支持范围。`full report` 分别写出 `resource_{k4,k8,k16,q300,q1000,timed}.csv` 及 `tables/resource.csv`。此处的大括号表示六个实验名。步骤和额度对照的 120,000 ms 仅作防止挂起之用，任何触发都会中止该组。
- `frame11.repair_aligned(world,name,poses,durations,mode="canonical")` 为可选规范化提议接口。先消除在地图坐标中的表示差异，再恢复到输入物理坐标验证，全过程不得将圆整后数据送入原世界的认证。`isometry11.py native map canonical` 分组，`tables/isometry*.csv` 归档最大误差及失败。时间对照不含这个可选变体。
- `dyadic11.py` 从归档重新加载原始地图、轮廓与双精度多项式，不读取网络输出作证书。`verify_book11.py` 的无参数模式检查每项方法的任务键，核对归档内的双精度系数与时长，不忽略失败或删除重复方法。`quick` 只读轻量索引，不足以做最终验收。
- 增量复现应以同一版源文件和相同数据重跑入口。`done/` 是成功标记，`logs/commands.txt` 是顺序和参数的依据。独立复本应重新训练、重新生成输入和计时。不要把 `results/mf11` 直接复制为全新实验。

## 7　还原指定研究版本

版本索引、补丁和逐文件摘要放在 `results/mf11/changes` 及 `results/mf11/versions/*/manifest.json`。回退无需改动 Git 工作树。下列命令可在项目根目录运行，第二条只写入新建目录。脚本只解释平面文件名和精确行差异，检查每个中间版本的 SHA256，拒绝近似套用补丁和覆盖既有目录。摘要便于检查传输错误，下载件仍应来自可信源。

```bash
python3 neural_swept/mf11/reconstruct11.py --out results/mf11
python3 neural_swept/mf11/reconstruct11.py --out results/mf11 --to 11.83-84 --dest /tmp/mf11-before-transfer
```

还原的文件夹只包含该版 `neural_swept/mf11` 的源码与配置。依赖对应的 MF1–MF10 基线、版本时已存在的实验上下文以及第 2 节原图。它不携带二进制、未授权的地图、运行中间缓存或 Git 配置。建议把还原目录放进基线的独立检出，按该版本的配置与日志复查。早期单项研究命令不能自动执行当时还不存在的后续阶段。
**两个中间快照的已知问题。** `11.87-89` 和 `11.90` 的历史源快照有一次同名脚本冲突，`restore11.py` 曾被版本重构辅助脚本占用。对应实验当时使用已经生成的 MF10 索引。若需从空目录重跑这两项研究，先使用 `11.86` 或当前版本的 `restore11.py` 恢复这份索引，再按快照运行实验。原始快照按当时字节保存，不能单独用于一键冷启动。现已将版本还原命名为 `reconstruct11.py`，与 MF10 索引恢复分离。

## 8　如何阅读与验证交付件

离线报告 [MF11 中文报告](mf11_report.md) 使用原实验统计。工作区的 `output/pdf/mf11-report.pdf` 可直接阅读。`results/mf11/mf11.html` 是自包含查看器。断网打开后能切换实验、交换两种方法、按原始任务编号或轮廓筛选、查看胜负、查失败原因、查看案例或导出当前结果。默认分母显示全部任务。用户自行选择的子集不能替换预先固定的统计量，图内引用的配对区间只对应原统计总体。

原始测量目录中，下面的命令重建补充材料并检查数值。应先完成对应实验。`paper11.py` 内有原文引用的计数与页数检查，不能将其他机器的新数字混进原文。另一次计时直接阅读该次的 CSV 和 HTML。

```bash
F=neural_swept/mf11
export MF11_OUT="$PWD/results/mf11"
python3 "$F/reader11.py"
NODE_PATH=/usr/share/nodejs node "$F/test_reader11.cjs" "$MF11_OUT/mf11.html"
python3 "$F/paper11.py"
python3 "$F/pack11.py"
(cd results/mf11-release && sha256sum -c *.sha256)
python3 "$F/pack11.py" --check results/mf11-release/mf11-report.zip
```

HTML 生成只需 Python 3 标准库。可选页面测试依赖 Node.js 与 jsdom；PDF 排版测试使用独立 Python 环境的 ReportLab 4.4.9、pypdf 6.10，字体位置以 `paper11.fonts` 为准。Poppler 的 `pdftoppm` 和 pdfplumber 用于检查图文可读性。绘图与测试都不参与算法计时。

四个包可分别校验和使用。`mf11-proof.zip` 是无需训练的标准库复核件。`mf11-report.zip` 提供代码、模型、文档、选择依据、案例、图表、版本摘要、差异和自包含查看器。`mf11-tables.zip` 提供逐任务数据、索引、统计、训练日志、复核和复现摘要。`mf11-plans.zip` 提供已放行轨迹以及部分正证构造的数值归档。每份包内部有成员清单和逐文件摘要。重放需要第 2 节的外部来源。包中没有第三方原始地图、可执行的本机动态库或完整 Git 仓库。

## 9　补充试验顺序

`late11.sh` 在原主表之外重跑以下阶段。保持各表独立。`junction11.py freeze` 锁定 even-2，`junction_capacity11.py` 保持展开数去除截止。`test_sweepbox11.py test dev junction` 检查数值与模块时间。`boxtrial11.py run report` 在相同端点上做外框开关对照。`transferturn11.py freeze run report` 使用排重后的 even-3。`uniform11.py` 和 `boxtiming11.py` 在 MF10 原始 3,050 条首块上分别控制共享树和外框。现有 `done/` 和逐图文件只会在协议完全符合时续跑。表格中的旧版本不因复测被替换。

对原任务还进行一次跨表一致性检查，`python3 results/mf11/replication/negative_link.txt results/mf11 /tmp/mf11-link.csv`。该文件是审阅用的纯文本 Python 代码，用于把归档正证的任务键逐例与相应首窗或整路的可行性账本比对。若有一条严格放行记录与几何或固定边界的否定证据冲突，立即报错。此检查不能代替读取原始系数做连续几何验证。

## 10　外部优化器、尺度和反例

`full` 不依赖外部 STOMP。11.98 至 11.106 的补充方案在第 1–3 节的同一环境下运行。需要 Eigen、C++17 编译器、`libconsole-bridge-dev`、curl 和 tar。`build_reference.sh` 校验固定 [ROS-Industrial STOMP 源码](https://github.com/ros-industrial/stomp/tree/b1a87c80f7338caae25a5c689b876da15492aa75) 归档的 SHA256 后，仅提取头文件、源文件和许可证。它在输出目录内构建共享库，不安装 ROS 包或启动节点。首次需要联网时省略 `STOMP_TAR`，脚本会请求 GitHub 的归档接口。断网时指向事先下载好的同一份归档，哈希必须为 `c7f547db27319458c467585afcdef934d000de618e0897e6a16f4f7d8ce517ca`。`references.sha256` 记录实际链接内容。

```bash
export MF11_CPU=8 WORKERS=6
export MF11_OUT="$PWD/results/mf11-independent-controls"
export STOMP_TAR="$PWD/results/mf11/dependencies/stomp.b1a87c8.tar.gz"
bash neural_swept/mf11/reproduce11.sh capacity
```

`references` 执行冻结输入、重新训练、构造同图新端点、35 ms 的外部优化器与重构交叉试验以及逐条证明。`capacity` 包含 `references`，再做无实际截止的对照、同轨迹反事实、离线选择上限和图 17 的正反检查。两次若使用相同输出、相同源码，可以先执行前者，再将模式改为后者。已有 `full` 的同一版输出也可以接着调用，扩展后会再核总账。`capacity11.py` 的 120 秒保护只为防止失控。任何动作受它截断时整组实验报错，不能将被截断的那一例当作无时限失败。`adviser11.py rescore` 要在原研究目录下指定另一轮复测的根路径。它不会用新耗时改变原选择。

**不依赖仿真器的复核。** 如只想核查图 17，不需要先训练或编译。将 [Moving AI MAPF](https://movingai.com/benchmarks/mapf/index.html) 的 `mapf-map.zip` 放到环境变量指定位置。读入的原始压缩包 SHA256 必须是 `9da2e4c5ce03aa4e063b3a283ce874590b36cc4f31a297fe7ecb00d105abf288`。用 CPython 3.10 的隔离模式运行以下两条命令。

```bash
python3 -I neural_swept/mf11/corner_proof11.py --map "$MF11_MAPS2/mapf-map.zip"
python3 -I neural_swept/mf11/notch_cert11.py --map "$MF11_MAPS2/mapf-map.zip"
```

第一条核验锁定轨迹及地图，检查填平凹口后的单时刻反例。第二条验证真实凹口形状与地图四边、342 个占据格的全时域净空，同时检查连续动界、时间、端点及拼接。独立求解时钟可能导致该条提议未被输出，因此两条命令使用归档的双精度数据 `corner_proof11.json`，不假设复测一定在时限内找到同一解。若已持有主实验的完整依赖、输入、存档和 `reference_even4` 表，单独执行 `notch11.py` 可以重新从原始求解档案提取数值并绘制图 17。若该次计时没有通过此例，程序会拒绝生成图。

## 11　扩展复现实验

以下从基线加 MF11 源码开始。先按第 1 节准备编译器和 Python 包，并按第 2 节设定本地原始文件的绝对路径。若在一台新机器上从上游获取数据，略过三行本地文件的设置，脚本会对新下载的原始文件核验摘要。请先检查各来源的使用条件。大部分耗时来自逐例测量和独立数学复查。不要在已包含研究结果的目录中运行复现实验。

```bash
export P="$(command -v python3)"
export MF11_CPU=8 WORKERS=6 MF11_REBUILD_INPUTS=1
export MF11_OUT="$PWD/results/mf11-independent"
export STOMP_TAR="$PWD/results/mf11/dependencies/stomp.b1a87c8.tar.gz"
export MF11_BONN="$PWD/results/mf11/raw/2dslam.zip"
export MF11_IPA="$PWD/results/mf11/raw/ipa-986c1838.tar.gz"
unset PYTHONOPTIMIZE MF11_TUBE
bash neural_swept/mf11/reproduce11.sh complete
```

[波恩大学激光数据](https://www.ipb.uni-bonn.de/datasets/)的 ZIP 摘要为 `ce1971c8bb414bad95c194d161927b1f15a05ca6c488e7a0a15ec6925103765c`。[IPA 布局](https://github.com/ipa320/ipa_coverage_planning/blob/986c18384ed884dadd3bc857cd0c47c13b7d4716/ipa_room_segmentation/readme.md)锁定 `986c18384ed884dadd3bc857cd0c47c13b7d4716` 的源码归档，SHA256 为 `63280bd7534eb53eb8bc96ad80961297d31cdd33a5817e60f43c0f67f90cdab1`。地图类型和处理规则见[公开测试](mf11_public_benchmarks.md)。

独立复测可选择一个入口，将上面最后一行的 `complete` 改为该入口。单独运行会补齐该组的训练或基础输入。只有同一输出目录已有整套上游证据，才会一起构建跨表核查和拓展图。主流程共享已完成的上游步骤，单项复测的数据不得跨目录拼成一次计时。

|入口|主试验|最直接的检查点|
|---|---|---|
|`subcover`|筛去已有保守证明的角域|`tables/subcover_original` 和 `tables/subcover_even4`|
|`jointcover`|新旧方法、同一墙钟、联合连续时间验证树|`tables/jointcover_original`、`tables/jointcover_ros2`、`tables/jointcover_even4`|
|`lasers`|两批激光地图端点、角域反证、截面构造|`tables/bonn_window`、`tables/laserhold_window` 及 `tables/provenance`|
|`rooms`|IPA 原始布局、整路搜索和独立判据|`tables/ipa`、`tables/shellgraph_ipa_route`|
|`handoff`|比较 C6 第一次未通过后的接续与回退|`tables/referral_original` 和 `tables/referral_even4`|
|`reserve`|改变内部裕度目标，固定最终 90 mm|`tables/reserve_original` 和 `tables/reserve_even5`|
|`order`|端点、局部几何和整图搜索的顺序|`tables/order2_bonn`、`tables/order2_ipa`|
|`bins`|另一个未用于选择的室内障碍层|`tables/bins_window`|

报告正文使用研究时的配对测量。以同一机器上启动的一组复测估算时延，按 `uid` 和方法名配对，不能把其他机器的最好一次延迟替入原表。可复查 `logs/commands.txt`、`done`、`execution.json`、`tables/book.json` 和 `tables/task_index.csv`。全量索引仅在扩展流程的最后生成。版本补丁只对本次交付的已有研究快照有意义，不要求从头重新训练能重建历史 Git 文件或墙钟日志。

## 12　无需编译的逐任务证据

优先使用 [逐任务核查说明](../neural_swept/mf11/proof11.md)。在新的空目录解压 `mf11-proof.zip`，用绝对路径指向历史原图缓存。此模式无需 NumPy、神经网络、ROS、C++ 编译器或开源优化器。只检验原料、边界条件、几何与时域证据，不重测预算。

```bash
python3 -I neural_swept/mf11/retrieve11.py --offline --raw "$MF10_DATA"
python3 -I neural_swept/mf11/evidence11.py check --workers 4 --raw "$MF10_DATA"
sha256sum results/mf11-checks/portable/{evidence,transition}/checks.csv
```

无缓存时可改用 `retrieve11.py` 的下载入口。中断后在同一目录再次执行第二条命令。文件摘要和已完成表不匹配会中止。这里的程序按原始场景和物理规则核对初始输入、旧点验候选、首窗与整路的正负证据。没有模拟硬实时抢占或真实底盘执行，也不据此认证变化环境。

在本次 11.186 压缩包上独立复查过原料、连续几何、排除证据和断点恢复。`replication/standard_library/primary.sha256` 核对原始交付件与主表。11.186 的版本索引另存为 `index186.csv`。11.187 仅增加跨包检查，独立几何证据包未改。详见[实验第 43 节](mf11_experiments.md)。更换检查程序后须另起输出，禁止复制先前的已通过标志。`proof` 字段包含实际检查器源码与归档的绑定，修改代码排版也会改变该摘要。计时不作为重放的一致性条件。

## 13　压缩包一致性复查

使用 `mf11-tables.zip` 与 `mf11-plans.zip` 时，将同名的两个 `.sha256` 文件放在同一个目录。无需解压大型轨迹包，也无需在本机重建原 GCC 二进制。先取得可信版本的 [检查脚本](../neural_swept/mf11/check_release11.py)，从仓库根目录执行。

```bash
python3 -I neural_swept/mf11/check_release11.py --test
python3 -I neural_swept/mf11/check_release11.py --release results/mf11-release
```

检查程序从两个独立压缩包读取 `tables/book.csv` 及每个实验的求解表、区间证书表、地图分片和实际系数。不导入 ROS、NumPy 或 pickle。先核对包和成员，按 `(tag,method,uid)` 对齐。检查完整分母、放行条件、已记录的计时上限、证书编码和轨迹摘要。检查未放行行没有输出，空分片中也没有未声明的轨迹。校验 175 组主存档共 1,101,518 条记录，另有姿态与精度诊断、离线重构和早期未归档试验，不计入该分母。

此命令验证数据传输和关联。它读取归档中检查器的摘要，不重建该动态库，也不从原始地图重新积分几何净空。若需要再做几何判断，使用第 12 节。若需要重测时钟，运行第 3 或第 11 节。合法来源与版本应另行核对，不能把来源不明的散列值当作身份认证。

## 14　实跑过的版本与已修正的复现问题

主实验按版本分批执行。复测另用基准 Git 归档、单独输出、重建的依赖和核号。实际执行覆盖 11.97 主流程，以及后续的外部对照、查询限制、几何验证、激光地图、住宅楼层、反馈、余量、候选顺序和新图层。最终格式稿 11.186 由差异文件重建并冷启动 `smoke`、`tests`、`api`，再对重求解的输出重新做独立检查。11.187 新增归档检查。11.188 统一开发组名称并补充自动检查。**未声称从空目录一次无中断地执行了 11.188 的整个 `complete` 命令**。各环节的原始数值、重跑版本和重操作范围可从[实验第 43 至 45 节](mf11_experiments.md)核对。

11.97 独立副本的本机断点和修订均有日志，位于 `results/mf11/replication/release`。

1. 会话中断后按完成标记恢复，保留已有分片。由于早期两个程序名后来分别用于新地图诊断和长报告，旧版在调用 `span11.py` 和 `paper11.py` 时失败。按历史版本的实际输入分别取 11.43 的 `span11.py` 和 11.86 的 `paper11.py`，单独运行后处理。当前脚本明确调用 `span_original11.py`、`baseplots11.py`，避免覆盖。修复文件哈希在 `repairs.sha256`。
2. 旧核验程序遇到 `879.0` 形式的整数计数时抛错。使用 `verify_book11.py` 的精确十进制整数检查，不允许取整非整数、忽略计数或丢弃记录。重验发现副本把带归档的双重检查开发组记为 `dual_dev`，主表为 `dual_pilot`。核对同一组的 327 个任务、两个方法、步数、阈值、验证方法及预算后才接受这个名称映射。旧目录的无归档探索日志不作为证书。`alias.json`、`logs/verify_book*.log` 保留原始错误及复核结果。其他试验不会按模糊名称匹配。
3. `logs/job.log`、`commands.txt`、`stages.csv` 记录执行和中断。完成标记 297 个。旧版的 `compare_release11.py <独立运行结果目录> --v5` 只供 11.97 的 112 组历史对照。该脚本在原结果目录的 `replication/release` 写表，发布后的重试应在工作副本中做。无需再次下载即可在已解压表包内使用 `python3 -I results/mf11/replication/recap.txt` 核对统计。核号不同只影响复现实验，不更换主测成绩。
4. 整合分批独立结果做交叉检查时，除试验表以外还需保留原始地图缓存、按摘要冻结的轮廓及地图输入。隔离复核曾因缺少依赖、地图缓存或访问上游被拒而中断。指定实验解释器、恢复 174 份有来源摘要的缓存并重新核对固定提交的两套 ROS 2 地图后通过。`replication/restore186/cross_check/{later,extra}.json` 保留来源和摘要。这种交叉检查不重新计算在线耗时。

交付版源文件清单 `versions/11.188/manifest.json` 的 SHA256 为 `3ac9678ef1e046510789619636ab38e698dc7817dc2a42d12ee55fbedce245cf`。`execution188.json` 仅补充复现脚本环境，原测和重测元数据分别保留。版本索引含 174 个快照，覆盖 516 个当前文件。新源码需选新输出目录，不能使用不同摘要的断点。
