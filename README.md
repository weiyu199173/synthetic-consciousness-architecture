# Synthetic Consciousness Architecture · 合成意识架构

## 当前研究方向 · 持续性全双工多模态模型

**研究重点**　集中研究大模型如何在持续接收多路信息时保留有效内容、修正任务并响应反馈。核心实现沿用 Rattle，停止语言和编译器专项研究。

[七阶段模型研究路线](docs/rattle-roadmap.md) · [开发与实验记录要求](AGENTS.md)

**云端编译器**　使用 [Rattle Foundation 0.1.0](https://github.com/rattle-foundation/rattle/releases/tag/v0.1.0) 社区预编译版，适用于 Linux x86-64 AVX2。[下载来源、源码版本、校验值与复现命令](experiments/phase1/foundation/README.md)

**2027-01-02 · 第一阶段启动**　[研究纪要与候选方程](docs/continuous-multimodal-20270102.md) · [六方向调查](docs/phase1-survey.md) · [Rattle 源码与调度补丁](docs/phase1-rattle.md) · [云端构建记录](experiments/phase1/toolchain/RATTLE.md)

我们想让同一个模型一边听、看和说，一边根据新信息调整正在进行的任务。用户在查询“三天后北京天气”时说“改成上海”，系统应保留三天后。若说“改查明天上海”，日期也要更新。两种情况下都应拒绝迟到的北京结果。[中文规格和两条目标轨迹](experiments/phase1/PROTOCOL.md)已用手写规则回放，尚未训练模型。

**[双脉冲预检](experiments/phase1/)**　Rattle 方言源码通过 rustc 同源预检，864 条状态记录与有理数参考一致。两端反向注入可使中心读数持续为零，全态仍可区分来源。同址同时反向注入会与空输入完全重合。无耦合对照也能区分两端输入，尚未观察到传播对全态恢复的独立收益。已构建 AnTT 并通过[独立的状态碰撞命题检查](experiments/phase1/toolchain/RATTLE.md#碰撞契约)。社区版 Rattle 0.1.0 已原生编译并运行双脉冲，输出逐字节一致。正式模型实验尚未完成。

**[1.3 信息编码 · 首轮与追加验证](experiments/p13/)**　用 Rattle 比较六种编码和三种更新。长间隔初筛没有组合达到预设的 80% 恢复门槛。对空间频率编码，在 32 条新噪声路径上，无耦合更新从全态读对两路的比例为 82.50%，波动为 20.75%。仅看一个节点，波动反而较高。结果限于固定字典、量化与噪声条件。

**[1.3 记忆保持与写入对照](experiments/p13-memory/)**　相同 32 字节状态下，快慢双通道未通过主窗口的增益判据。追加测试中，只在指定输入时刻写入能从 218/800 提高到 800/800。只改变半格舍入方式也能在同一条件下达到 800/800。测试使用已知输入时刻和固定字典，尚未学习何时更新。

**下一步 · 1.4 选择性更新与恢复**　加入部分改口、完整改口、无关干扰和迟到反馈。比较给定写入时机与自行判断，控制量化精度及舍入规则，分别测量旧信息保留和新信息采纳。

## 既有研究 · 合成意识架构 V1–V13

> Exploring computational architectures that may support the emergence of consciousness, without claiming that the architecture is conscious.

**研究状态：探索性计算实验 · Stage 01 / V1–V8（2026-12-31）已归档 · Stage 02 / V9–V10（2027-01-01）已完成 · Stage 03 / V11 用途验证已完成 · Stage 04 / V12-lite 真实模型接口试验已完成 · Stage 05 / V13 闭环验证已完成**

本项目探索一个不同于单纯提升大模型能力的问题：能否在大模型之外构建一个持续演化的内部认知状态系统，让相对稳定的记忆、可变的象意、无目的的自发随机扰动与外部信息反馈相互作用，最终形成可观测、可复现、可检验的动态认知过程？

## 一、研究假设

- **记忆（Memory）**：相对稳定的语义向量及其关联结构，保留原始记录。
- **象意（Noema）**：连续可变的内部状态，而非固定关键词或记忆节点；同一记忆可在不同象意下激活不同路径。
- **念头（Spontaneous perturbation）**：没有预设语义和意义的随机扰动，大多数扰动可以消退，少数可能触发持续或延迟活动。
- **多尺度动力学**：主动、被动和后台式计算不是简单串并联，而是相互作用的动态过程；长期活动不等于激活大量记忆。
- **外部反馈（External feedback）**：外界信息与内部随机扰动可以同时作用，改变内部状态和记忆激活路径。

```mermaid
flowchart TD
    E["外部信息反馈 / External input"] --> Z["动态象意 z(t)"]
    N["无语义随机扰动"] --> Z
    Z <--> X["记忆激活 x(t)"]
    M["稳定语义记忆向量 M"] --> X
    X <--> H["慢状态、内部反馈"]
    X --> L["可选语言模型：推理与表达"]
    H --> Z
```

这是研究性示意图；V1–V8 验证的是数值动力学与真实语义嵌入，尚未完成与语言模型整合的意识系统。

## 二、2026-12-31 第一阶段实验

| 版本 | 实验重点 | 结果与限度 |
|---|---|---|
| [V1–V2](experiments/v01-02/) | 独立记忆网络、动态路径和参照对照 | 发现全网饱和；经参数调整形成更稀疏的活动 |
| [V3](experiments/v03/) | 48 条真实语义嵌入记忆和持久化 | 动态路径的相邻语义相关性提高；未提高已较高的检索准确率 |
| [V4](experiments/v04/) | 固定记忆与可变象意解耦 | 同一锚点、不同初态可以产生不同激活路径；状态可以准确恢复 |
| [V5](experiments/v05/) | 192 条记忆、零外部输入 | 连续增益衰减消除大范围饱和，但过强抑制也使长期活动难以出现 |
| [V6](experiments/v06/) | 异质慢变量和时间长尾 | 可形成延迟再激活及局部长持续活动；发现部分吸引子不自然消退的反例 |
| [V7](experiments/v07/) | 对已有局部吸引子加入外部反馈和随机方向 | 三组选定吸引子共36个配对案例/条件，最终均恢复原吸引子 |
| [V8](experiments/v08/) | 随机扰动与外部信息同时加入 | 256组配对试验，119组共同激活了两个单独条件均未激活的节点；等能量对照也出现此现象 |

V8 的结果支持非线性阈值交互这一具体命题，并不证明出现了新知识或主观意识。连续试验也未发现同步扰动必然带来更长的活动链。失败、阴性结果和被截尾的长链试验全部保留。

## 第二阶段 · 2027-01-01

### [V9 — 自发事件发生机制](experiments/v09/)

四种独立随机发生器、32个留出种子、每轮3000时间步，共512条轨迹。严格相同75次事件预算、外部反馈同步加入时，成簇触发较原始随机触发的安静时间增加17.19个百分点（探索性配对 bootstrap 95% 区间15.01–19.25）。唯一超过200步的案例为207步，但包含25次后续事件；截断后仅11步，不能误当作独立持续的长念头。保留所有对照与阴性结果。

[完整V9报告](experiments/v09/V9-REPORT-20270101.md) · [原始资料ZIP](archives/sca-v9-20270101.zip) · [结果图](experiments/v09/v9-matched-budget.png)

![V9 equal-budget results](experiments/v09/v9-matched-budget.png)

### [V10 — 动态记忆与可变表征观测](experiments/v10/)

512条真实语义向量，34个领域，原192条记录逐位保留。固定、强度、关联、可变表征、新增记录五种嵌套条件。180条主实验轨迹，另有完整重放及控制试验。

- 可变表征组36/36在400步无输入结束时仍活跃；固定、强度、关联组分别0/36。
- 36个真实保存记忆状态×4个随机方向，单次脉冲后无外部信息，600步结束仍活跃：完整学习记忆120/144；原始记忆、仅表征、仅强度各0/144；保留表征与强度、恢复初始关联120/144。多方向跨源配对，不作为144个完全独立随机样本。
- 将6个第一种子检查点各续测5000步（两支对照），记忆主导节点切换均为0。此处仅记录数值观察，不作意识或思想定义。

[完整V10记录](experiments/v10/V10-OBSERVATIONS-20270101.md) · [数据 ZIP](archives/sca-v10-data-20270101.zip) · [完整状态检查点归档](archives/v10-checkpoints-20270101/)。

![V10 single-pulse observations](experiments/v10/v10-single-pulse.png)


## 第三阶段 · [V11 实际用途验证](experiments/v11/)（2027-01-01）

本阶段不再以活动时长作为成果指标。52道冻结答案的事实与桥接证据任务，普通拼接语义检索完整命中45/52（Top-10），固定SCA 43/52，动态混合46/52；相同10条候选预算的纯静态组合亦46/52，未证明动态机制有总体检索优势。

36个真实V10经历历史的426条已记录观察，非原文提问下原始检索Top-1 321/426，保留持续工作状态的学习SCA 8/426。这一失败结果是关键设计边界。已实际实现并验证一个独立双通道记忆模块：不可静默覆盖的原始证据档案、可校验恢复的动态状态、可独立查看的实验性候选。三份实际SQLite档案关闭重开后证据查询结果和状态数组完全一致。

[完整V11用途报告](experiments/v11/V11-UTILITY-REPORT-20270101.md) · [数据与可运行源码ZIP](archives/sca-v11-data-20270101.zip) · [真实经历状态及数据库归档](archives/v11-checkpoints-20270101/)。

![V11 evidence benchmark](experiments/v11/v11-utility-observations.png)

## 第四阶段 · [V12-lite 真实语言模型接口验证](experiments/v12-lite/)（2027-01-01）

584 条合成记忆、12 个新情境、36 份等预算证据包；本次对话中的真实语言模型实际作答，固定来源编号独立计分。原始问题检索 10/12，问题＋完整短历史联合编码 12/12，Lite 双通道 12/12。单次混排批量推理并非独立盲测，不能据此主张动态机制优于普通检索。

简化状态实际 3072 B，原始 512 条嵌入不变；保存重载精确一致。追加64个无关观察后 Lite 无扰动10/12、扰动83/96（12案×8方向，非独立96案）；仅检索诊断，一案偶发恢复，仍未证明稳定优势。完整结果、负面结果、真实模型回答、评分及数据保留。

[完整 V12-lite 报告](experiments/v12-lite/V12-LITE-REPORT-20270101.md) · [完整实验 ZIP](archives/sca-v12-lite-20270101.zip)。

## 第五阶段 · [V13 真实决策与经历闭环](experiments/v13/)（2027-01-01）

[正式研究纲领：AI 记忆与意识系统架构](experiments/v13/RESEARCH-CHARTER-20270101.md)。构建独立于具体语言模型的长期记忆、持续内部状态、自发非语义扰动、真实反馈、持续决策与适应系统；研究可验证机制，而非宣称主观意识。

采用12条虚拟经历轨迹、84次真实语言模型决策，两个镜像世界、两类历史、三组记忆路线。两种历史导致相反初选，6条初选错误路径下一步全部依据真实反馈改选；世界第5轮反转，第6轮12/12适应。三组收获均90/108。配对28次比较，静态与任一动态候选10次证据集合变化，但0次行动变化；不能证明动态象意有独立决策价值。实际从磁盘重新启动进程，84次原始记录前缀完整不改。保留同会话混排批量推理的局限。

[完整 V13 报告](experiments/v13/V13-REPORT-20270101.md) · [预先固定试验协议](experiments/v13/V13-PROTOCOL.md) · [完整可复现资料 ZIP](archives/sca-v13-20270101.zip)。

## 三、这项研究可能帮助什么？

1. **长期关联记忆**：将固定检索与动态记忆路径结合，研究回忆为什么会因当前状态而改变。
2. **自主认知状态**：在没有外部任务时，研究内部活动自然产生、消退和延迟再激活的条件。
3. **信息整合**：研究外部感知与内部状态相互作用，而非仅被动处理输入。
4. **可检验的架构基础**：以真实数据、对照试验及可恢复状态研究机制，为以后与语言模型、持续学习和多模态感知连接提供实验接口。

## 四、复现与归档

- [完整实验报告（Markdown）](docs/research-report-20261231.md) · [PDF](docs/research-report-20261231.pdf)
- `experiments/v01-02` 至 `experiments/v08`：各版本源代码、原始数据、状态快照和实验记录。
- `archives/`：第一阶段逐轮原始交付 ZIP，保留历史版本，不覆盖结果。
- `SHA256SUMS`：当前全部归档文件的完整性校验。

运行 `sha256sum -c SHA256SUMS` 检查归档。V1–V2 使用 Node.js；V3–V8 使用 Python 和 NumPy。按各实验目录内说明执行。冻结的语义向量已包含在内，无需重新调用模型即可进行动力学试验。必要时使用固定版本 MiniLM、ONNX Runtime 和 tokenizers 重新生成嵌入；模型版本和 SHA 见原始元数据。

## 五、后续研究方向 / Next steps

- 复验同步随机扰动与外部反馈的交互，扩大刺激类型、强度和时间偏差的对照。
- 检验动态联想能否带来真正有意义的组合语义，而不是仅仅更多节点越过阈值。
- 研究局部吸引子的自然消退、多时间尺度、记忆巩固及更新与路径塑性。
- 在独立机制充分验证后，研究与大模型及多模态感知相结合的方式，并引入明确的外部参照模型。

## 六、科学边界 / Scientific boundaries

这是由人类研究构想与 AI 辅助实验形成的公开探索性研究记录，未同行评审。尚未证明主观意识、真实新知识生成、全球原创性、或人类意识的生物机制；模拟时间步不等同于人类的秒或天。公开归档经研究发起人于 2027-01-01 授权；历史报告仍保留其原始日期和研究状态。

---

**English summary:** Stage 01 (31 December 2026) explores persistent pre-LLM cognitive dynamics using immutable semantic memory vectors, a mutable latent state, spontaneous nonsemantic perturbations, heterogeneous slow variables, and external information feedback. Eight reproducible experiments are retained, including negative results. The strongest paired result is localized nonlinear co-activation under joint perturbation and external input (119/256 cases), not evidence of subjective experience. Future work targets semantic composition, memory consolidation, pathway adaptation, and independent validation.
