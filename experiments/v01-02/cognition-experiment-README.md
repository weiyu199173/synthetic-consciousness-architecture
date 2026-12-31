# 红莲动态认知核心独立数值实验 2026-12-31
先运行独立版和固定权重对照，冻结实际结果，再运行参考变体。36节点，6分区，1500步，随机种子1001–1030；前100步热身，600–899步模拟目标节点0外部输入。第一轮全部饱和，失败保留。第二轮降低学习速率并增加权重回归，用前10种子选择传播增益0.70，剩余20个保留种子对照。研究启发机制是短期、长期注意力状态和传播预算，并非完整复现 OpenCog：https://wiki.opencog.org/w/OpenCogPrime%3AEconomicAttentionAllocation 。探针比较相同起始条件下学习前后权重，不含参考变体即时注意力。quiet=无节点达0.18阈值的时间占比；episode=持续有节点达阈值；uninterrupted8tickPulseSpread=脉冲后8步未被下一脉冲打断且窗口内有多个活跃节点，不保证先前背景静默；activeTaskNodeRetention=任务期间节点0>=0.20比例，不是真实任务成功率。仅数值模拟，无语义、无大模型，不是意识证据。
运行 node independent-v1.cjs 和 node controlled-v2.cjs 即可重现逐种子数据。
