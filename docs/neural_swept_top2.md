# 真实 MINCO 窗口与双候选模型

## 数据重建

本机 results/minco-data/sources.txt 固定历史批次，windows.jsonl 保存来源、候选序号、外循环号、窗口号、分段系数和秒数。minco.npz 的 group 是这个文件从 0 起算的行号。原始 motion 来自离线规划器的初始与迭代候选，包含未通过的候选。没有实车采集。按形状与五个位姿四舍五入到小数点后六位去重。已从系数反算核对 4016 个窗口的 187565 条查询输入。

每个窗口最多随机保留 40 个邻近占据栅格中心。训练窗口另加 32 个轮廓扰动点。grid 字段区分两类来源。距离标签针对障碍点与车体，未减半格对角线，不能直接解释为栅格碰撞。minco_labels.cpp 按实际秒数计算五次多项式，用 256 区间加 24 次局部精化标注距离与关键时刻，另算 128 区间梯度作可靠性筛选。并集标签用 48 段数值近似。

|集合|地图|窗口|原图查询|增强点|
|---|---|---:|---:|---:|
|训练|随机障碍、L 弯、窄门|2299|53770|73568|
|验证|双障碍 test|113|633|0|
|测试|双通道 bench_dual_route|1604|59594|0|

训练和验证地图的实际栅格中心均无负距离样本。训练穿入标签来自增强点与合成数据。测试图为 L 形车体，214 个负距离样本。地图间按整图隔离，窗口来自同一地图的多次相关规划，不能当作独立场景。每轮使用 127338 个 MINCO 查询和随机抽取的 254676 个旧合成训练查询。以 Regional 权重为初值，在 RTX 4090 上训练 100 轮，用两套验证集的距离与并集误差选权重。第 18213 组合成回归样本未参与训练。

## 查询与实验

保留实体分区粗筛，在八区中选择与五个相对位置最近的两个不同中心。每个候选单独预测整车距离、并集距离和时刻。选最小瞬时距离对应的一整组输出和梯度，两个有效候选的距离差超过 30 mm 时回退几何。Top-2 是硬选择，切换处不可保证梯度连续。原有最终验证不变，默认 RViz 权重不变。

results/top2/metrics.json 中 original 是原 Regional，single 是新权重仅取最近中心，top2 是新权重双候选的原始预测。以下统计没有把几何回退算成模型成功。

|留出地图|漏检 / 214|误报 / 59380|MAE mm|最大高估 mm|
|---|---:|---:|---:|---:|
|原模型|10|4|11.87|185.65|
|新权重单候选|8|4|11.80|201.59|
|新权重双候选|6|8|12.61|43.38|

6 个漏检均未触发分歧回退，使用已有 4 mm 裕度仍漏 1 个。原合成测试 64000 点漏检从 1193 降至 1035，误报从 805 增至 1087。上次最严重的 L 形案例真实 −60.79 mm，新权重两候选 +206.16、−66.10 mm，第二候选选对末端时刻并触发几何回退。C++ 对照全部 123594 点的选区和胜出分支均与 Python 一致，见 results/top2/check.log。

results/direct-pair-AU4A23IH 使用旧脚本的目录命名，direct 对应旧 Regional，regional 对应新 Top-2，权重见各自 inputs.sha256。五图种子 1 两组均 5/5 可执行，4/5 在 12 秒内，完整性检查均零错误和警告。新组双通道 12.29 秒。中位规划耗时 1002.72 → 1008.63 ms，累计网络时间 41.30 → 80.97 ms。新组 10689 对共 21378 次候选解码，第二候选胜出 4381 次，分歧触发 79 次几何回退。该配对包含训练地图，只评估接入与耗时。新组实际时刻误差见 regional/critical.json，1971 对平均 102.05 ms。

## 复现

在仓库根目录，沿用 Regional 环境、已有合成数据和权重。重建与微调应选新目录。

```bash
bash neural_swept/build_minco_data.sh results/minco-rebuild results/minco-data/sources.txt
PYTHONPATH="$HOME/ns_catkin/deps/py" "$HOME/anaconda3/envs/lingbot-map/bin/python" neural_swept/topk.py results/top2-retrain --real results/minco-rebuild
bash neural_swept/check_topk.sh results/top2-retrain results/v2/shared/dual.npz results/minco-rebuild/minco.npz
bash neural_swept/compile.sh
bash neural_swept/compare_direct.sh results/regional/shared.txt results/top2/shared.txt
bash neural_swept/rviz.sh model:="$PWD/results/top2/shared.txt"
```
