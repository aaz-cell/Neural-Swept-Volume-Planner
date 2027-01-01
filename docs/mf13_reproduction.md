# MF13 复现和审计

复现工作树 `/home/zzz/neural_swept_mf13` 位于本地分支 `research/mf13-b3-b4`。只读资产来自 `/home/zzz/neural_swept_ws`。不要切换原工作树分支，也不要在其 results 下生成新数据。MF12 的历史资料和恢复方法见[原复现文档](mf12_reproduction.md)。Git 单独检出无法恢复本地未分发的地图、冻结解释器、上游头文件和预编译库。

## 先核对

```bash
cd /home/zzz/neural_swept_mf13
export MF13_BASE=/home/zzz/neural_swept_ws
export MF13_PYTHON=/home/zzz/anaconda3/envs/lingbot-map/bin/python
git -C "$MF13_BASE" status --short --branch
git rev-parse mf12-frozen-15a3cd0 mf11-frozen-602e6b6
mf=neural_swept/mf13/mf13.sh
bash "$mf" freeze
bash "$mf" build
bash "$mf" smoke
```

`freeze` 对已有封存只核对。全新部署若缺本地引用，先验证两个完整提交与直接父子关系，分别在不存在时使用 `git tag mf11-frozen-602e6b6 602e6b693749c4eb253996a768fe1fb641fd1ed6` 和 `git tag mf12-frozen-15a3cd0 15a3cd0e488cb6f126c510dac086d829fc9f0457`，不得覆盖其他同名引用。原仓库保持 MF12 HEAD，另开工作树放置交付的 MF13 文件。脚本运行时从工作树根目录解析路径。依赖 MF12 已物化的 `results/mf12/{tasks,replay,freeze,frozen}`、历次任务清单和模型、MF10 与 MF11 地图包、`~/ns_catkin/deps`。环境是 Linux 6.8、双路 Xeon Platinum 8336C、Python 3.10.20、NumPy 2.2.6、SciPy 1.15.3、Shapely 2.0.7、GEOS 3.11.4、Matplotlib 3.10.9。MF13 本地增强版另需 g++ 11.4 和原 STOMP 依赖，构建参数及路径在 `results/mf13/build/wide-*.json`。无需加载任一官方 SVSDF 引擎。

`smoke` 包含数据包检查、真实 pilot、31 项单测和解析梯度核验。输入生成与复核分开时可用 `bash "$mf" inputs`。补充 switchback 由独立进程将输入根目录指定到 results/mf13/switchback，只在该进程中沿用 confirm 的加载接口。其 UID 以 switchback 开头，与主实验的 confirm 完全分开，禁止合并。

正式并发按 MF12 的 CPU 12–31、40–51，各进程限定一核，BLAS 等单线程。每个进程对全部算法先做同一 pilot 预热。不同 UID 可并发，同一 UID 同轮方法在同一核上按 SHA-256 前缀、130731 与轮次生成的顺序串行运行。不可将这一配置的时间写成全机空载时延。

## 实际执行顺序

```bash
bash "$mf" serial
bash "$mf" schedule
bash "$mf" quality
bash "$mf" lock
bash "$mf" confirm primary external curve
bash "$mf" clock
bash "$mf" retime
bash "$mf" switchback
bash "$mf" diagnose
bash "$mf" audit
bash "$mf" report
bash "$mf" freeze-check
```

`baseline` 和 `serial` 共用同一首批并一次交错测 B2/B3/B4/C1。开发、质量和正式运行分别调用 bench13、schedule13、decision13、develop13、formal13。批次记录在 `results/mf13/logs`。实跑时先逐项调用这些入口，随后整理为统一脚本。clock 在正式 35 ms 首轮结束后独立使用 CPU 5。补充 retime 只在主预算试验结束后运行。统计与图表可在其他核上执行。为保护同核时序，不同时启动两次在线测量。全部以首轮 repeat=0 为主，复测保留 repeat=1、2。不同预算的优化及验收均独立执行。

本机原批次整套恢复使用

```bash
bash neural_swept/mf13/mf13.sh resume
```

仅复现已经选定的参数时，可在同一冻结环境和独立 MF13 数据目录中完成 freeze、build、smoke 后运行 `bash "$mf" replay primary external curve`。该入口逐个校验分发的 protocol、源、二进制和输入哈希，不需要重新根据开发集时钟选参数。只核验注册文件用 `bash "$mf" replay lock`。重做开发集选择时，如分支选择或编译环境变化，不能混入本批，另建工作树登记新实验。全套报告还需要独立的 first、fixed、compare、quality_dev、timing、clock 证据。原始开发链预设 S=B4 的质量路径，若新机串行已过门槛会中止，避免把 B4 的质量实验错误标为串行质量实验。

## 断点与逐条复盘

各批次独立目录以本批 protocol 摘要前 16 位命名，配置同时记录输入、源码和基线摘要。完成每至多五条 UID 的全部方法后先原子保存 NPZ，再保存 JSON。恢复跳过已有成对分片，已完成分片按质量锁重新验证。一个阶段存在多份已完成摘要时拒绝自动混合。当前使用下列批次。

|批次|短摘要|方法执行条数|
|---|---|---:|
|first|b951e24b56a63101|21300|
|fixed|17efaa4141dd6aa2|3500|
|compare|247b24a2acfbb70a|2000|
|quality_dev|ef41d39fe46125e2|7500|
|primary|bf17c3d24b41237d|250692|
|external|1a2bf119fa6f66d9|27972|
|curve|182788c2203845ea|462816|
|timing|dd6a40eaba8ce76d|63900|
|switchback|304336b2dacb1dec|7500|

扩展预算执行到 50 ms 首轮时原进程收到终止信号，退出码 143。确认已退出后以 `bash "$mf" confirm curve` 继续。协议摘要相同，见 formal.log 与 formal_resume.log。早期试汇总在 curve 未完成时如期拒绝，也暴露了端点统计中 93.0 等浮点字符串解析问题，已修复统计读取。未重新选择成功时钟。试运行中一次断言以较大绝对时钟作差，误差略超过七位小数的单测容差，已把模拟起点归零，旧日志保留。一次在整理命令入口期间运行的完整核验已输出各项 unchanged，随后 Bash 因正在调整的入口行号变化报告 job 未绑定。定稿后重新执行整套 freeze-check 并确认退出码 0，见 freeze_stable.log。

在 `results/mf13/tables/per_uid.csv.gz` 按 split、uid、budget、repeat、method 定位。protocol 字段索引到对应 runs 子目录，archive 给出相对 NPZ，coef_sha 加 _c 与 _t 读取实际系数和分段秒数。未放行的记录无系数。每个批次的 `quality.lock.json` 保存所有 JSON、NPZ 内容的聚合摘要、质量表 SHA 与通过数。独立复核的命令示例为

```bash
bash neural_swept/mf13/mf13.sh audit primary external curve
bash neural_swept/mf13/mf13.sh cases
```

`audit` 可不带参数扫描所有已完成批次。它逐条查验完整性，并对既有复核缓存校验摘要、版本及结果。针对真实代表案例，cases 从轨迹文件直接重算额外证据。[索引](mf13_assets/index.json)含原始批次哈希和轻量文件 SHA。per_uid、全量质量和轨迹档案保留本机。主表设置和轻量摘要见 [protocol](mf13_assets/protocol.json)、[summary](mf13_assets/summary.csv)、[paired](mf13_assets/paired.csv) 与 [stage_times](mf13_assets/stage_times.csv)。各预算与轮次的配对全表保存在本机 tables 下。图表输出 `results/mf13/figures`、`results/mf13/cases`，每图均有 PDF、SVG、PNG。

`freeze-check` 回读 2585 项保护清单，验证正式协议、清单及源代码，随后调用 MF12 原冻结脚本 verify，对照原 MF11 工作树、独立副本、Python、catkin、ROS 和 Eigen。它不会刷新清单。MF13 的计时结论不需要接入任何机器人。
