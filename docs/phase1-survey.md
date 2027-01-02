# 1.1 跨学科调查与首轮取舍

2027-01-02 UTC · [立项纪要](continuous-multimodal-20270102.md) · [路线](rattle-roadmap.md)

**先测同一状态能否区分需要不同动作的两段历史。** 波动系统与循环网络的对应、向量叠加读出、在发声时接收视听信息都有先例。值得检验的问题是，在相同存储和计算预算下，空间传播能否改善对改口的选择性响应，尤其是旧请求的结果晚于新请求返回时。

## 六个方向的证据与反例

下表中间列概括文献，右列为本项目提出的检验。每个项目链接固定到实际读取 README 的提交。项目可作实现参考，部分是通用工具，与同行论文并无官方复现关系。

| 方向与项目 | 文献中已有的工作 | 对本项目的约束 |
|---|---|---|
| 波动计算 · [WaveTorch](https://github.com/fancompute/wavetorch/tree/927ad02dc9db83f72b8df1d91418a6681e60fd56) | [Hughes 等，2019](https://arxiv.org/abs/1904.12831) 映射波动力学与循环计算，设计非均匀介质完成元音分类，效果可与数字 RNN 相比。README 给出传播示例 `study/propagate.py`。 | 分类只需保留类别。两个来源产生同一波场仍可能正确分类，却无法逐路还原。先做等价循环实现校验，再测空间连接的增益。 |
| 储备池 · [ReservoirPy](https://github.com/reservoirpy/reservoirpy/tree/a34f2cee02d54f46ef6aca68bf622e428738c89e) | [Jaeger 与 Haas，2004](https://doi.org/10.1126/science.1091277) 研究回声状态网络的混沌预测和信道均衡。[From implicit learning to explicit representations](https://arxiv.org/abs/2204.02484) 在迷宫中展示动态记忆能支持交替转向，但要按指示改变选择还需引入外部线索。 | 固定循环核、只拟合相同读出。分别测能否解码旧日期和能否据此执行新请求。只有前者提高，不能算改口成功。 |
| 向量符号架构 · [TorchHD](https://github.com/hyperdimensional-computing/torchhd/tree/4c6495a5325bafc93fbc5e9146e1a3da1c760d1e) | [Frady 等](https://arxiv.org/abs/1707.01429) 分析高维叠加、串扰和容量。README 中的 `bind`、`inverse` 示例利用键值关联做近似查询。 | 以可交换的随机来源键做对照，同维度扫描叠加负载。若必须外存逐源原文才能恢复，单列其字节数。禁止读出从键本身获取正确答案。 |
| 神经振荡 · [Brian2](https://github.com/brian-team/brian2/tree/a37bee9869b4fca06f0f241dfbaa7c023761c43d) | [Fries，2015](https://doi.org/10.1016/j.neuron.2015.09.034) 提出相干性调节通信的假说。[海马节律研究，2012](https://doi.org/10.1016/j.neuron.2012.06.036) 报告慢节律中的相位偏好有助于区分位置和轨迹。Brian2 是脉冲网络模拟器。 | 相位可预测行为不等于相位决定语义。固定输入能量，比较同频、失谐与随机相位，控制注入次数。若共振只放大无关干扰，停止用峰值挑选模型。 |
| 状态空间 · [S4](https://github.com/state-spaces/s4/tree/e757cef57d89e448c413de7325ed5601aceaac13) 与 [Mamba](https://github.com/state-spaces/mamba/tree/e9594ce1c732d97440f0332fdc43170a2294dbfa) | [S4](https://arxiv.org/abs/2111.00396) 以结构化状态矩阵建模长依赖。[Mamba](https://arxiv.org/abs/2312.00752) 让参数依赖输入以选择传播或遗忘。后者 README 指向 `mamba_ssm/ops/selective_scan_interface.py`。 | 给循环与波动两组分别配上同一种门控。比较各组开关门控前后的增量，以及开门后两组差距。若循环组同样受益，不能单独归功于干涉。 |
| 全双工 · [Moshi](https://github.com/kyutai-labs/moshi/tree/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362) 与 [MiniCPM-o](https://github.com/OpenBMB/MiniCPM-o/tree/3185538d0aa4ae6d74fcc2b1ed4a4114ef8aa038) | [Moshi](https://arxiv.org/abs/2410.00037) 分轨建模用户和系统的语音。[MiniCPM-o 4.5](https://arxiv.org/abs/2604.27393) 通过 Omni-Flow 在同一时间轴上对齐多模态输入输出。项目快照还包含后续版本。 | 必须保留发声中的插话、回声和视觉结果各自的到达时间。分开测停止过时发声、首次稳定答对、拒绝旧反馈。论文的语音延迟无法直接替代这三项。 |

## 将差异落实到可证伪的计算

1. **等价性。** 对[候选线性方程](continuous-multimodal-20270102.md)取列状态 `[u; v]`，联合注入记作 `b`。同一步可写成分块循环矩阵 `[[I−κL, ρI], [−κL, ρI]]` 乘旧状态再加 `[b; b]`。两种实现应在冻结的数值容限内一致。这一对只做正确性校验。要比较归纳偏置，另设相同状态大小的普通循环核、无耦合核及打乱空间邻接的核，报告实际非零乘加数和读出成本。
2. **可辨识性。** 同时同址注入相反且等幅的脉冲，若只保存上述联合状态，空历史与双脉冲从同一初态出发，在相同后续输入下逐步完全相同。任何只读该状态的确定性解码器都无法同时答对两种历史。相反，仅一个位置的位移相同仍可能由速度或邻域区分。分别读取局部位移、完整位移、完整状态，留出未见幅度和间隔。训练解码器失败只约束该解码器，完整状态碰撞才证明此处无法区分。
3. **保留、衰减与反馈。** 将快慢两个衰减通道与同总维数的单时间尺度通道对照。延长无输入间隔，分别测整体偏移、受干扰前后可恢复的来源数和关键信息保持率。将同一返回内容配给过期与有效两个请求，交换先后次序。若请求身份对模型不可见且两种情况下输入完全相同，应先标为不可辨识样本，避免让模型猜测隐藏标签。
4. **优先级。** 首轮只需 Rattle 线性核、碰撞对及独立数值参考。通过后再加入来源编码、匹配门控与反馈，最后复用双流时间轴接语音和视频。先冻结拆分、预算、最小有效差异与延迟窗口，再解释模型差异。

## 检索记录与边界

本轮是按研究问题定向取样的国际文献初筛，覆盖物理计算、工程、认知、神经科学与多模态系统。云端通过 HTTPS 读取表中 7 个 arXiv 摘要页，另在 [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/search) 以表中 3 个 DOI 分别查询 `query=DOI:<编号>&format=json&resultType=core`，核对题名与摘要。GitHub 仓库首页提取 `currentOid`，按 `raw.githubusercontent.com/<所有者>/<项目>/<提交>/README.md` 复核 8 份说明。可从表中链接重查各版本。

初查 PubMed 页面未返回可读摘要，改用 Europe PMC。排除题名不符的 arXiv 1603.00632、1906.03105、1408.5431 及 PMID 26447576。arXiv 2501.15368 为 Baichuan-Omni-1.5，未用它作全双工证据。未逐篇复核全文、运行这些项目或审计代码与权重许可证。此表不能支持全球首创、真实部署性能或生物因果结论。
