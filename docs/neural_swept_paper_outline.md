# 论文提纲 | Where learning helps in continuous-time local trajectory repair

**工作假设** 在固定计算预算下，利用接触结构选好第一个方向，再沿同一局部参数化持续校正，比频繁重启更能利用计算。学习调度器能否承担额外开销，需要独立于首动作检验。[方法与符号](neural_swept_mf9.md) · [实测](neural_swept_mf9_experiments.md) · [限制](neural_swept_mf9_analysis.md)

## 1. 研究脉络与取舍

|阶段|研究对象|论文保留内容|
|---|---|---|
|[MF1](neural_swept_mf1.md)|扫掠距离回归与校准|整车监督的局限，校准不能证明安全|
|[MF2](neural_swept_mf2.md)|Bernstein 路由、多活跃约束|保守筛选与独立局部几何|
|[MF3](neural_swept_mf3.md)|局部教师、残差、真轮廓|真实外轮廓梯度，人工分割边的反例|
|[MF4](neural_swept_mf4.md)|危险时刻、窗口和变量|固定 PVA 子轨迹，保留几何搜索|
|[MF5](neural_swept_mf5.md)|支撑点初值、窗口选择|Row、Greedy 和阈值感知验收|
|[MF6](neural_swept_mf6.md)|乘子与原始对偶交替|线性子问题 Oracle，精确子问题解的局限|
|[MF7](neural_swept_mf7.md)|多分支与动作价值|不同修复方向、真实反事实、G5|
|[MF8](neural_swept_mf8.md)|连续策略和互补性|首动作打分、等步数 Long 和失败后状态来源|
|[MF9](neural_swept_mf9.md)|优化进度与预算分配|首动作和迭代的交叉实验、调度机会成本、等变性反例|

原有模块均保留在仓库。部署候选暂不使用神经距离放行、关键时刻网络、对偶网络、默认零空间投影、连续参数生成或逐轮重选。

## 2. 相关工作与查新边界

以下按原文或预印本版本标年。该检索覆盖有直接可比性的工作，不构成穷尽性新颖性证明。

- Andrychowicz 等，2016，[Learning to learn by gradient descent by gradient descent](https://arxiv.org/abs/1606.04474) 研究学习更新规则。Sambharya 等，2023，[Learning to Warm-Start Fixed-Point Optimization Algorithms](https://arxiv.org/abs/2309.07835) 研究求解器热启动。本文保留固定后端，将有限预算下首方向和后续调度分开归因。
- Xu 等，[SATzilla: Portfolio-based Algorithm Selection for SAT](https://arxiv.org/abs/1111.2249)，2011 arXiv 版，研究实例级算法组合。Adriaensen 等，2022，[Automated Dynamic Algorithm Configuration](https://arxiv.org/abs/2205.13881) 研究求解过程中动态配置。MF9 的窗口、信赖域、起始状态均属动态配置范畴。
- Graves，2016，[Adaptive Computation Time for Recurrent Neural Networks](https://arxiv.org/abs/1603.08983) 讨论可学习的计算步数。Guan 与 Mišić，2022，[Randomized Policy Optimization for Optimal Stopping](https://arxiv.org/abs/2203.13446) 研究最优停止。Fong、Xie 与 Wen，2026，[Learning to Restart: Differentiable Restart Policies for Optimization Dynamics](https://arxiv.org/abs/2611.08883) 直接研究重启时机。MF9 使用实际分支结果监督，尚未证明学得最优停止策略。
- Scavuzzo 等，2022，[Learning to branch with Tree MDPs](https://arxiv.org/abs/2205.11107) 建模分支决策。本文的局部试探没有覆盖搜索树的完备性保证。
- Karaman 等，2011，[Anytime Motion Planning using the RRT*](https://people.csail.mit.edu/teller/pubs/KaramanEtAl_ICRA_2011.pdf) 用树维护和剪枝分配在线规划时间。de Groot 等，2024，[Topology-Driven Parallel Trajectory Optimization in Dynamic Environments](https://arxiv.org/abs/2401.06021) 用拓扑候选并行优化。本文研究已有轨迹上的串行修复和剩余步数，不声称枚举不同同伦类。
- Wang 等，2024，[Implicit Swept Volume SDF: Enabling Continuous Collision-Free Trajectory Generation for Arbitrary Shapes](https://arxiv.org/abs/2405.00362) 研究隐式扫掠体距离。本文以瞬时整车 SDF 的真实见证与保守时间下界判定阈值，避免把穿透时的最小瞬时距离解释成扫掠并集内部距离。

## 3. 方法和理论

1. 定义固定时间自由 SE(2) 轨迹、静态点集、整车多边形、接触表和成功事件。区分 96 mm 修复目标和 90 mm 放行阈值。
2. 由线性 MINCO 对固定时长的响应推导局部增量，证明端点零 PVA 和块外不变。用轮廓半径统一平移与航向量纲。给出接触雅可比、盒约束能力下界和联合 LP。
3. 共享接触编码选首动作，真实接触反馈更新局部约束，固定块校正，预算检查与几何独立放行。讨论无事件但动力学失败的终止和返回空轨迹的语义。
4. 以同一前缀的六种分支定义有限集合可挽救率和时间机会成本。比较联合规则、学习调度和一次性首选。定义连续几何下界，列出成立假设和数值限制。改善比不是新理论，事件变更可能使其符号错误。
5. 分析保留状态与重建窗口的复杂度。m 个接触、n 个变量下单次稠密目标和梯度主要为 O(mn)。全邻近特征对 p 个障碍需 O(mp)。合并、事件搜索、细分和内迭代数另计。协作预算不是最坏执行时间证明。

## 4. 实验与可检验贡献

|候选论点|直接证据|边界|
|---|---|---|
|首方向与后续计算可以分开测量|800 例前缀、两因素交叉、6100 例配对|独立选优的 A3 对照校正后未显著|
|早期选择可能挽救后续失败|同一状态真实重放、两阶段 36 种组合|后验覆盖率不代表在线增益|
|保留局部优化状态对组合场景有用|Long 与重启、M9old 和 Row 对照，配对因素重放|单一外部地图未复现优势|
|几何证据独立于学习模块|G5、完整复核、阈值拒绝、28 号切换反例|底层共享内核，动力学仍为采样|
|学习可靠性和选择收益需要分开|高 AUROC 与很小的 Value 净增益并存|跨平台、更多真实地图仍缺|

主图使用 performance、progress、transfer 三组面板和案例 B、F、G。补充材料给出所有失败、预算超时分布、其他案例、核绑定复验和差速仿真。论文初稿可以启动。提交前冻结一个主版本，在更多地图和处理器上对照 A3 与 Row，补充真值内核交叉检验。暂不写成普适的神经加速或实车系统论文。

## MF10 补充证据与论文取舍

将 MF9 的首动作及预算研究延伸到连续支撑点建议。以 MF5 固定 PVA 响应、MF7 G5、MF9 Long 和 Row8 为共同基础，比较同后端零、解析、离散、集合、冲突及双候选建议。补充两条方法线索。

1. 离线动作覆盖与预算内求解分开度量。500 场景的候选联合只比原动作集合多覆盖 1 例，冲突编码未独立改善总体通过率。
2. 公开地图使用完整占据区域和 Bernstein 位移界，分别报告局部条件通过、有效端点整段通过与独立复核拒绝。C6 在 BARN 与其他地图间差异明显，尚不能替换 Row8 或 Long。

论文主文可采用基准协议、有限动作边界、严格拒绝与分布迁移结果。附录保留多模态、窗口、坐标一致性和差速仿真。停止将连续网络加速作为既定主张。具体数值与适用范围见 [MF10 分析](neural_swept_mf10_analysis.md)。
