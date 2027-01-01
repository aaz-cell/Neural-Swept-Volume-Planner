# MF12 本机复现与独立审计

2027-01-01，仓库根目录为 `/home/zzz/neural_swept_ws`。主报告见 [mf12_report.md](mf12_report.md)。当前 Git 基点和原研究分支都为 `602e6b693749c4eb253996a768fe1fb641fd1ed6`，提交主题为 Add MF11 solid-contact trajectory repair, continuous verification and independent replay evidence。版本核对未发现更新的 MF11 提交或需另存的 MF11 工作副本修改。新增内容在本地分支 `research/mf12-svsdf`，本次不提交、不推送。用户粘贴的 MF12 正文是本轮实验依据。

## 锁和依赖

- 本地保护标签 `mf11-frozen-602e6b6`。`results/mf12/freeze` 有源码和资产清单、运行环境、系统包和 Python 包清单、初始状态和封印。`seal.json` 的 SHA-256 为 `4c6e566dae4cfb085044dd551ec7c07eeaa82f374cb7468b04b9255c02755dbe`。约 23 GiB 的独立只读目录 `results/mf12/frozen/602e6b693749c4eb253996a768fe1fb641fd1ed6/` 包括 tree、python、catkin_deps、ros_noetic、eigen，按清单记录原路径。普通文件逐字节 SHA-256，符号链接记录链接文本。首次复制 ROS 的所有者属性受限，保留失败记录 `logs/freeze.log`，用不复制属主和属组的方式恢复，结果在 `logs/resume.log`。完整校验复核源文件和副本，兼查基线树成员。
- 机器为 Intel Xeon Platinum 8336C，Linux 6.8.0-52-generic，g++ 11.4.0，ROS Noetic、catkin、Eigen、PCL、gfortran。规划器核心包 CMakeLists 设 Release，编译数据库应检查实际编译单元的 `-O3`。两套 catkin 工程均在 Git 导出副本中作 C++17 构建兼容，详细编译选项见 `implicit/ws/build/compile_commands.json`、`realtime/native/build/compile_commands.json`。统一核为两个查询和两个优化动态库，运行器将实际二进制散列写入每批协议。未重编 MF11 旧库。
- 通用实验使用 `$HOME/anaconda3/envs/lingbot-map/bin/python` 3.10.20。ROS 构建与原生离线入口使用系统 Python。`replay/env.sh` 将 MF11 输出、兼容目录与 Matplotlib 缓存全部指向 MF12，逐一复制并核对冻结动态库和点表。不要在 MF11 原目录里改代码或重新生成历史表。
- 原始地图、旧的二进制依赖和冻结环境是本地资产。**仅从 Git 拉取源代码不足以重建完整历史输入**。新机器需预先取得有权限的只读快照，保留路径前缀、动态库依赖和符号链接。MF11 的原始缓存生成说明见 [MF11 复现](mf11_reproduction.md)。完整新机安装尚未独立验证。

在有快照的机器上可向新的空目录恢复旧树。不要用恢复命令指向正在工作的目录。绝对路径变化时需在隔离环境映射原路径，或重新准备等价工作区并生成新锁，保留旧封印。

```bash
base=602e6b693749c4eb253996a768fe1fb641fd1ed6
store="$PWD/results/mf12/frozen/$base"
copy=$(mktemp -d)
rsync -a --no-owner --no-group "$store/tree/" "$copy/"
cat "$store/seal.json"
git rev-parse mf11-frozen-602e6b6
```

首次在完整的原始环境冻结时，先在上述提交创建独立本地开发分支，保留工作副本，执行 `bash neural_swept/mf12/mf12.sh freeze`。遇到同名标签仅核验。已有封印的工作区使用下面的核验命令。树内写时文件和旧数据有变化时必须先调查，不得重新盖章来消除差异。

## 一个入口

以下命令从仓库根目录运行。普通实验仅使用离线输入。已运行过的完整分片直接读取，缺失分片重新运行。`resume` 顺序恢复主流程，包括重新汇总和冻结校验，原生 ROS 演示需显式运行 `native`。不要在正式计时进程使用某个库期间重建该库。

```bash
M=neural_swept/mf12/mf12.sh
bash "$M" freeze-check
bash "$M" build
bash "$M" replay original
bash "$M" smoke
bash "$M" benchmark original,hard 35 3
bash "$M" geometry
bash "$M" hybrid original,hard 35 3
bash "$M" benchmark original,hard 10,20,50,100,0 3
bash "$M" hybrid original,hard 10,20,50,100,0 3
bash "$M" mechanism
bash "$M" external
bash "$M" confirm
bash "$M" audit
bash "$M" report
bash "$M" freeze-check
# 完整续跑
bash "$M" resume
```

`build` 在缺失时从两套官方地址检出固定提交。已有检出先检验 SHA 与干净状态。`smoke` 物化输入并验证端点、时间、坐标、导数、动态库调用与超时拒绝。`benchmark` 和 `hybrid` 参数依次是输入组、毫秒列表、轮数。首次 `hybrid` 在没有开发决策文件时先运行 `oracle12.py`，其后复用固定决策。严格复现实测批次要保留当时的 `oracle/decision.json` 和反事实记录，重测开发耗时可能产生新的决策散列。`confirm` 仅在本地缺少锁定 WC3 输入时下载官方地图及场景。`external` 沿用四套已有输入。执行条件包括主表可用 CPU 12–31、40–51，辅助实验可用 CPU 0–9，`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=NUMEXPR_NUM_THREADS=1`。在不同规模机器上换核需作为独立新批次。

### 原生和接口探针

两套上游的原生仿真使用各自的临时回环 ROS master。先验证本机允许本地套接字。`native` 依次执行两套仿真。详见[原始版](mf12_implicit.md)和[实时版](mf12_realtime.md)。上游许可、构建修复、配置、日志和几何单测均分目录保存。实时仓库本次未见根许可文件，不在交付包重新分发上游源码或二进制。

```bash
F=neural_swept/mf12
bash "$F/mf12.sh" native
python3 "$F/implicit/trace.py"
bash "$F/implicit/native.sh" --trace --tag "counter_$(date +%s)" --official-threads
bash "$F/implicit/check_curves.sh"
bash "$F/realtime/check_curves.sh"
python3 "$F/implicit/check_native.py"
```

静态矩形、匀速直移、纯旋转、往返、掠边和光滑导数探针见 `smoke/analytic.csv`、`smoke/derivative.csv`。`cost12.py` 复测调用开销，`sensitivity12.py` 用开发集已捕获状态做单侧扰动。`logs/cli-smoke.log`、`logs/cli-audit.log`、`logs/cli-report.log` 记录统一入口试跑。原生样例日志保留原始返回和异常，未将引擎返回整数直接转换为统一成功。

## 实测批次

以下相对路径均从 `results/mf12` 开始。

|内容|原始目录或文件|
|---|---|
|冻结版本、输入与环境|`freeze/`，`frozen/<完整 SHA>/`|
|MF11 同机复跑、整路及历史 UID 差异|`replay/tables/`|
|两套官方实现与运行证据|`implicit/`、`realtime/`，原始检出在 `vendor/`|
|共同初值和挑战集|`tasks/{pilot,original,hard}/manifest.json`，同目录有 map 与独立 ref 文件|
|B0–B6|`runs/benchmark/9799429d6098/`|
|H0–H4|`runs/hybrid/5166623efeea/`|
|同曲线|`runs/benchmark/9799429d6098/geometry/` 和 `geometry_summary.csv`|
|五点与内部距离补充消融|`runs/mechanism/24f8ef5a70ca-9799429d6098/`|
|开发反事实与触发概率|`oracle/`|
|四个回顾队列|`runs/external/a07138371ec6/`|
|WC3 锁和三轮确认|`replay/fresh/wc3/`，`runs/benchmark/a031c7ab56e3/`，`runs/hybrid/455bf9803623/`|
|统计、分片校验与示例|将上表 B、H 和外部批次路径的 `runs` 换成 `tables`，另见 `tables/shards.csv`、`tables/identity.csv` 和 `figures/`|

主批次的协议散列分别为 `9799429d6098c8f1077a721f02f83146ab31eee40bf22c7786d0ebc1adf88abb` 与 `5166623efeea9fffb0b7bf8fc01431bc330cc181494307784fdc1cca64cbed42`。短摘要仅作为目录名。输入映射、主程序或二进制改变后进入新批次。旧试跑和中断记录不跨批次拼表。外部回顾组的协议散列按序列化字典计算。外部集个别初始轨迹筛查未决，`summary.csv` 的 `passed` 按全部入组数计算，严格新增修复读取 `initial.csv` 的 `violation_pass / violation`，另列 `unknown` 和 `direct`。主表排除与可行证据按历史原约束解释。

逐任务原始文件为 `<split>/budget_<毫秒>/<零基轮次>/<批号>_<块起点>.json`，最多五条任务为一块，先写同名 NPZ 再原子提交 JSON。`*_round0_uid.csv` 按 UID 并排列出各方法的原因、通过、返回时刻、归档和输出 SHA。`*_round0.csv` 包含更多分项。`repeats.csv` 保留三轮逐次结果，`paired.csv` 有同成、同败、超时翻转、额外净空、分项 jerk 和统计区间。`trigger` 数组只保存在相应 H 臂原始 JSON，包含点、返回、位移和触发原因。`sv_ms` 已包含在 `opt_ms` 或 `qp_ms` 里，不能再与包容项相加。无轨迹的失败只保留判断、时钟和输入重放信息。

### 按 UID 检查归档

以下示例取首轮 B1 独赢曲线，校验 UID、曲线字节和时间，读取对应真实拒绝原因。绘制四个案例的命令包含在 `report` 中。

```bash
python3 - <<'PY'
import hashlib, json, numpy as np
from pathlib import Path
path=Path("results/mf12/runs/benchmark/9799429d6098/hard/budget_35/0/207_0")
rows=json.loads(path.with_suffix(".json").read_text())
r=next(v for v in rows if v["method"]=="B1" and v["uid"]=="hard.deep.124704")
with np.load(path.with_suffix(".npz")) as z:
    c,t=z["B1_0_c"],z["B1_0_t"]
    assert hashlib.sha256(c.tobytes()+t.tobytes()).hexdigest()==r["coef_sha"]
    print(c.shape,t.sum(),[(v["method"],v["reason"]) for v in rows])
PY
```

大体积快照、受许可限制的地图、ROS 构建目录和上游检出仅留本地。轻量证据索引与批次日志用于检查，不含可独立恢复全部地图的数据。当前分支保留未提交的独立 MF12 工作文件，不改变默认启动策略。
## 本地评审包

`bash neural_swept/mf12/mf12.sh package` 从实测目录生成 [轻量索引](mf12_evidence.json) 和 [本地评审包](../results/mf12/mf12_evidence.zip)，包括中文文档、MF12 脚本、分组统计、首轮 UID 对照表、图形和四个典型接受轨迹。打包后检查 ZIP 完整性和每个文件的 SHA-256。用于审阅，离线重算仍需快照和上游构建。最后一次全量冻结核查见 [seal-final.log](../results/mf12/logs/seal-final.log)。
