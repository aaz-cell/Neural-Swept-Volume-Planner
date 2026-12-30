# MF10 复现

在仓库根目录运行。Linux、Bash、curl、C++17 和项目原有 MF2–7 编译依赖（含 Eigen）需可用。固定 MF7–9 历史模型、训练统计和 Nav2 PGM 随仓库读取。程序只做离线计算，禁止用 python -O 关闭验收断言。建议先用如下命令。

```bash
python3.10 -m venv /tmp/mf10-env
source /tmp/mf10-env/bin/activate
python -m pip install -r neural_swept/mf10/requirements.txt
P=python WORKERS=6 bash neural_swept/mf10/run.sh smoke
P=python WORKERS=16 bash neural_swept/mf10/run.sh full
```

本机实际使用 P=/home/zzz/anaconda3/envs/lingbot-map/bin/python，已有历史共享库。全量分阶段执行，另用新目录验证 smoke。没有在全新操作系统测试安装。运行器默认创建 results/mf10/run-时间戳，内部 MF9_OUT 隔离指向新目录，历史权重只读，新模型写到该目录 models 子目录。指定同一 MF10_OUT 可恢复离线生成及批量缓存；代码签名或模式不同应开新目录。训练和串行评测重启时从头执行。禁用不可信来源的 pickle。

## 数据

download10.py 使用 curl 断点续传并在不支持 Range 时重新下载。只从 sources.json 对应官方入口取数，验证 ZIP 和 SHA256。版本变化须重新检查物理定义。离线目录须包含 sources.json 列出的原文件名，保留 ZIP，无需手工解压。原始官方文件不纳入 Git。

```bash
MF10_DATA="$PWD/results/mf10/raw" P=python bash neural_swept/mf10/run.sh offline
```

## 当前实测文件和分段入口

以下命令使用现有编译产物和实测归档，默认模型 models/mf10。另一个运行目录应同时改 MF9_OUT 和 MF10_MODEL。脚本第一至第七行设置依赖搜索路径。单独生成训练、评估数据前先指定新的输出，避免改写现有表。

```bash
F=neural_swept/mf10
P=/home/zzz/anaconda3/envs/lingbot-map/bin/python
export MF9_OUT=results/mf10 MF10_MODEL=models/mf10
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/$F:$(printf "$PWD/neural_swept/mf%s:" {9..2})$PWD/neural_swept:$PWD/results/mf3/deps:$HOME/ns_catkin/deps/py"
"$P" "$F/case10.py" test - 20 C5
"$P" "$F/case10.py" barn 0 0 C5
"$P" "$F/slam10.py" "$F/nav.yaml" B2
```

本次实际的阶段参数如下。完整依赖构建命令见 run.sh。原始标签、验证和主结果保留在 results/mf10，本机目录被仓库原 .gitignore 忽略。需备份 CSV、JSON、日志、figures 和本地缓存才能跨机读取本次实测值；再次计时会有变化。

```bash
g++ -O3 -std=c++17 -fPIC -shared "$F/astar.cpp" -o "$MF9_OUT/astar.so"
run_mf10_stage() { local stage=$1; shift; "$P" "$F/$stage.py" "$@"; }
export WORKERS=32
run_mf10_stage base10 20
run_mf10_stage download10 --offline
run_mf10_stage maps10
run_mf10_stage public10 prep
run_mf10_stage public10 early
for split in 'pilot 8' 'dev 400' 'train 2000' 'val 240' 'test 500';do run_mf10_stage oracle10 $split;done
run_mf10_stage learn10 --smoke
run_mf10_stage learn10
run_mf10_stage net10
WORKERS=16 run_mf10_stage public10 public
run_mf10_stage bench10 paired 500
run_mf10_stage bench10 extra 56
for mode in timed confirm transfer more;do run_mf10_stage public10 "$mode";done
WORKERS=28 run_mf10_stage regression10
WORKERS=4 run_mf10_stage drive10
WORKERS=8 run_mf10_stage inspect10 500
WORKERS=12 run_mf10_stage shape10
WORKERS=16 run_mf10_stage window10
run_mf10_stage profile10
WORKERS=20 run_mf10_stage check10 --audit
run_mf10_stage stats10
run_mf10_stage fig10
run_mf10_stage record10
run_mf10_stage export10
```

## 索引

- environment.json、download.json、public_manifest.csv、front.csv、points.csv 给出环境、原始来源、正式场景行、前端状态和 Nav2 自定义任务。inputs/ 固定初始问题。
- train、val、test、dev 的 CSV 是候选结果；同名目录保存按场景划分的教师记录。训练成功标签只来自通过审计的候选，失败可用于分析。train_modes.csv、training.csv、nettest.log 提供多解性、学习曲线和推理检查。
- paired.csv、extra.csv、regression.csv、frozen_steps.csv、shape.csv、window.csv、profile.csv、canonical.csv、invariance.csv 可按场景和方法重算。public、confirm、more、pinned、transfer 的 CSV 区分负载和种子。查询数不包括额外回放。
- tracking.csv 与 drive.csv 为控制序列和验收。figures/ 下 Fig01–15 各有 PDF、SVG、PNG，case_ids.json、NPZ 和 cases.csv 保存真实反例。原始失败日志 initial_audit_failure.log 保留了开发中发现的 G5 与全量未决不一致。
- smoke 训练集 16、验证 8；完整试验按 Pilot 训练规模 2000。SciPy 会提示 threads 选项透传 HiGHS。单一全量脚本尚未从干净主机完整复跑，已有环境逐阶段运行和独立新目录 smoke 均已执行。

mf10_report.zip 汇集本阶段源码、文档、模型、CSV、日志、图表及文件哈希。未含第三方原始地图、历史仓库依赖和大型中间 pickle，需在基线仓库上使用。export10.py 会核对固定实验行数及通过记录的复核标志与下界。
