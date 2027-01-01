# MF13 首轮归档案例

四个案例用于说明机制，不用于调参或估计总体成功率。均取主批次第 1 轮、35 ms 的实测结果。历史与困难集分别选例，未使用开发、复测和新地图的结果。前三类在符合条件的 UID 字典序中取零基位置 ⌊n/2⌋，第四类按平移 jerk 平方积分的绝对增量取历史组最坏案例。

![四类实测轨迹](mf13_assets/paired_cases.png)

图中坐标为地图局部米制坐标，灰色为真实闭实体，红色虚线为原轨迹。多边形为各曲线相对输入中心线偏移最大时的轮廓快照，输入取最后一条绘制曲线的对应时刻，各输出的时刻可能不同。轨迹采样只用于绘图。失败分支没有已放行轨迹，不绘制其候选。

|案例|组别|满足条件数|UID|实测解释|
|---|---|---:|---|---|
|A|hard|12|`hard.deep.124781`|B3 单独失败。C1 内 B3 用 9.75 ms，B4 接手时余 25.25 ms，总用时 20.47 ms 后通过。|
|B|original|7|`random.random512-25-0.map.1791`|B4 单独用 31.88 ms 通过。C1 内 B3 用 5.45 ms，B4 获 29.54 ms，最终 37.07 ms 超时。单例不能排除时钟波动。|
|C|hard|354|`hard.opposing.122768`|两条曲线均通过 90 mm。额外 110 mm 检查中 B4 出现违反见证，QX 获得完整证书。|
|D|original|361|`maze.maze512-1-6.map.7608`|平移 jerk 平方积分从 0.841 升至 97.289 m²/s⁵。B4、QX 的重搜标志分别为 0 与 1，最短段时长分别为 0.950 与 0.217 s。|

## 复查

本批次目录为 `results/mf13/runs/primary/bf17c3d24b41237d`。核对 [逐例表](mf13_assets/cases.csv) 与 [复核索引](mf13_assets/case_index.json)。按表中 archive 读取 NPZ，键名为 coef_sha 加 `_c` 和 `_t`。同名 JSON 含各臂原始记录。失败记录没有系数。脚本重算输入、曲线散列、实体证书、PVA、动力学和分项积分，不再运行优化器。

```bash
source neural_swept/mf13/env.sh
taskset -c 7 "$P" neural_swept/mf13/cases13.py results/mf13/runs/primary/bf17c3d24b41237d
```
