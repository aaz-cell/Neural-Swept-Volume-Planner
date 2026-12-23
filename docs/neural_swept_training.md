# 构建、训练与重放

## 环境

实测 Ubuntu 22.04 x86_64、ROS Noetic、系统 Python 3.10、GCC 11、PyTorch 2.8.0+cu128 的 CPU 模式。依赖见根 README 安装段及 neural_swept/requirements.txt。需要 Eigen、yaml-cpp、PCL、OpenSSL、nlohmann/json、SDL 1.2 和 SDL_image 1.2。复用原仓库 x86_64 库。只在新工作区解包缺失依赖。构建和运行 ROS 需要允许本地 socket。ROS 和 PyTorch 分别使用系统 Python 和隔离 Python。

已克隆的仓库为 ~/neural_swept_ws，catkin 工作区为 ~/ns_catkin。以下命令可在本机重放，其他机器可将 JSON 和 SDL 换成系统开发包。默认 C++14 在本机 log4cxx 缺少 std::shared_mutex，NS_CXX17 仅切换两个 C++ 包。

```bash
export REPO="$HOME/neural_swept_ws"
export CATKIN_WS="$HOME/ns_catkin"
mkdir -p "$CATKIN_WS/src"
cd "$CATKIN_WS"
test -e src/planner || ln -s "$REPO" src/planner
# 本机已完成。系统已安装相应依赖时可跳过下载。
if [ ! -d deps ]; then
  apt download libsdl1.2debian libsdl-image1.2 nlohmann-json3-dev
  for f in *.deb; do dpkg-deb -x "$f" deps; done
fi
source /opt/ros/noetic/setup.bash
export LD_LIBRARY_PATH="$CATKIN_WS/deps/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"
# 实测使用此处的 nlohmann/json 3.11.3，另备有 Ubuntu 3.10.5 头文件
export CPLUS_INCLUDE_PATH="$HOME/anaconda3/envs/lingbot-map/lib/python3.10/site-packages/include/cudnn_frontend/thirdparty:$CATKIN_WS/deps/usr/include"
catkin_make -DCMAKE_BUILD_TYPE=Release -DPYTHON_EXECUTABLE=/usr/bin/python3 -DNS_CXX17=ON -j2
source devel/setup.bash
catkin_make run_tests -j2
catkin_test_results build/test_results
cd "$REPO"
python3 -m unittest discover -s tools/test -v
export TORCH_PYTHON="$HOME/anaconda3/envs/lingbot-map/bin/python"
# 其他机器可创建虚拟环境并将 TORCH_PYTHON 指向其中的 python
# "$TORCH_PYTHON" -m pip install -r neural_swept/requirements.txt
bash neural_swept/smoke.sh
```

一键脚本自动创建 results/smoke-XXXXXXXX，先采集自建地图和原 bench_random_obstacles_seed1 的真实窗口，随后标注、训练、导出、比较、绘图和验收。run.sh 使用独立 ROS_HOME，复用原脚本按需临时启动本地 master。不会启动实车驱动。保留输出目录，避免多个作业同时改写共享的 results/labels.so。其他目录布局需设置 CATKIN_WS。

## 分步命令

在仓库根目录执行。独立标注库只需要 C++14 和 Eigen。没有 ROS 时省略 --trace 即可训练和检查导出。数据集目录必须未存在。

```bash
bash neural_swept/build.sh
D=$(mktemp -d "$PWD/results/manual-XXXXXXXX")
python3 neural_swept/scenes.py "$D/maps"
CFG=planner_experiments/config/neural_swept.yaml
bash neural_swept/run.sh --config "$CFG" --tasks "$D/maps/collect/tasks.yaml" --methods geometric_selective --output "$D/collect"
bash neural_swept/run.sh --config "$CFG" --tasks planner_experiments/tasks/bench_random_obstacles_seed1.yaml --task-ids task_001 --methods geometric_selective --output "$D/original"
cat "$D"/{collect,original}/*/runs/*/swept.trace > "$D/source.trace"
python3 neural_swept/data.py "$D/model" --config neural_swept/smoke.yaml --trace "$D/source.trace"
"$TORCH_PYTHON" neural_swept/train.py "$D/model"
"$TORCH_PYTHON" neural_swept/train.py "$D/model" --eval
python3 neural_swept/check.py "$D/model"
export NS_MODEL="$D/model/model.txt"
export NS_CONFIG="$PWD/isweep_planner/config/neural_swept.yaml"
bash neural_swept/run.sh --config "$CFG" --tasks "$D/maps/test/tasks.yaml" --output "$D/compare"
python3 planner_experiments/scripts/check_results.py "$D"/compare/*
python3 neural_swept/report.py "$D"/compare/* "$D/model" "$D/report"
python3 neural_swept/danger.py "$D"
```

继续训练用总 epoch 上限。续训会更新当前目录的 last.pt、曲线和最佳模型，需保留旧版本时先复制目录。正式配置从头运行，默认 CPU，可用 DEVICE=cuda 切换 PyTorch，C++ 仍为 CPU。

```bash
"$TORCH_PYTHON" neural_swept/train.py "$D/model" --resume --epochs 80
TRAIN_CONFIG=neural_swept/formal.yaml DEVICE=cpu bash neural_swept/smoke.sh
```

## 数据与模型

- geometry.py、labels.cpp 和 data.py 共用线上多边形查询。data.npz 的 x 每行是两端 SE2、归一化窗口左右界及世界点坐标。y 为 d、关键 u、点梯度、起终节点梯度和粗筛标志。group、kind、split、valid、polygon、source、normalization 记录样本来源、可靠性与尺度。可从 piece 的 start 与 dt 还原实测绝对时间。合成运动以单位时长定义。
- 六类合成轨迹分别为直线、圆弧局部弦、旋转、平移加旋转、大角度转向和两侧通道点。按边、角点、法向噪声、零和安全带及全域随机点混合。第七类取实测窗口，对 T 形重新采样和标注，不沿用矩形标签。合成按轨迹组切分 80/10/10，实测源地图全部进训练，对照地图仅用于规划测试。验证与测试误差属于合成分布。check.py 检查各组交集、粗筛与导出。
- 网络输入是五个等间隔时刻的 Rᵀ(o−b) 拼成 10 维，再除 0.3 m。旋转通过三角函数进入变换。三层 128 宽 SiLU，线性标量输出米。固定几何写入 model.txt 的版本和顶点元数据，未训练多形状编码器。C++ neural.h 按 PyTorch 行主序读取、Eigen 前向、逐层 SiLU 解析反传。Python 支持批量前向和可选 GPU。在线 C++ 逐点，无跨进程调用。
- 损失为 SmoothL1(β=0.025 m)、BCEWithLogits(−d̂/0.015, d<0) 和世界点梯度平方误差的加权和。仅监督双分辨率与 ±0.1 mm 中心差分一致的梯度，差异范数门限 0.06。数据脚本记录收敛差。按验证 MAE 保存 best.pt，last.pt 存最新优化器和历史。未保存乱数流位置，断点续训不保证逐位一致。
- smoke.yaml / formal.yaml 包含 seed 随机种子、groups 轨迹组数、points 每组点数、samples 粗分段数、epochs 训练轮次、batch 批大小、lr 学习率、distance/sign/gradient 三项权重。复制配置后将单项置零即可消融。--threads 默认 2。--eval 会重新导出和计时。
