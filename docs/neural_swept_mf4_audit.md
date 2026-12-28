# MF4 阶段 1 · 修改前审查

2026-12-28，本地 feature/neural-swept-distance，基线 002f0e8，工作树干净。只读 ls-remote 核对 research/main 与研究分支均为 002f0e8f0e7a173e7f262cc563d7cc503ec4e5dd。results/mf3 有四份 split、模型及逐实例记录。

- se2_sequence_generator.cpp 的 BuildContinuousRiskSegments 融合侵蚀净空、可行 yaw 宽度、相邻可行集重叠、修正量和不确定度的加权生存率。RawRiskLevel 按两个阈值分类。svsdf_runtime_plan.cpp 在地图搜索、轨迹段和参考线层使用这些结果。独立点障碍 MINCO 缺少该系统的栅格、期望路径、定位误差和执行接口，B1 单列，不能伪造等价耗时。
- MF1 共享分支输出整车值。MF2 bounds.h 的导数凸包与局部圆按整段速度上界筛查。MF2 kernel.cpp 中 E8 是局部几何面积惩罚。验证走全车 SDF 数值搜索，采样距离扣时间 Lipschitz 误差，正下界针对静态点，速度加速度只有 65 点检查。内部最小瞬时 SDF 和并集距离分开。
- MF3 local.cpp 的教师目标含人工切边，train.py 的 E 已经学习九点最小时间残差。infer.cpp 解码 (index+out1)/8。contacts.cpp 中物理模式在该时刻检查见证点，只有 Seed 额外对被拒样本开小窗搜索，原 24 等分仍完整执行。M2 接受预测时省掉部分极值查询，历史总计数未逐次记录 SDF 调用。物理模式筛选实体与实际边界分开，内部回整车。
- mf2/solver.py 的 mask 用聚合梯度能量 95% 选点，可能抵消。opt3.py 主 L-BFGS-B 沿用该集合，失败修复和弹性 QP 可动两个内部点。MINCO_S3NU::setParameters 解全段带状系统，propogateGrad 解转置系统。冻结部分点不能固定跨节点导数，未见任意区间固定端点 PVA 的局部拼接。MF3 的全车修复、重复求值和线搜索是主要成本。历史 Local/M2 主目标平均 35.27/77.01 次，单次加速没有直接转化成端到端加速。
- 复核协议为原 420 clear 及 MF3 420 留出场景，单线程、同输入，保留所有失败。B2=MF2 E8，B3=M2cap，B4=E0cap，附几何 SQP。B0 在 MF4 全变量封装实现。B1 不进入该表。
