# Rattle 源码评估与低并发自举试验

2027-01-02 UTC · [anthropics/rattle @ 3237c1496bb7566637d2bacf51c67d8c984d4e56](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56) · 云端 Linux · 第一阶段

**建议先用 Rattle 的 Rust 方言保存可移植数值核，分开记录编译器、测试结果和证明。** 上游自称研究预览，停止维护和接收贡献。以下路径相对固定提交的 `rattle/` 目录。除调度回放外均为源码审查，未在本项审查中运行编译器。

## 从源码到可执行文件

- [bootstrap.sh](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/bootstrap.sh) 用 Cargo 构建 AnTT，再由 AnTT 生成初始编译器。第 2、3 阶段生成带证明器的编译器和开发版本。第 4、5 阶段以相同配置做 O3 构建，比较两个目录后才安装。字节一致能检测部分自举差异，无法排除两次相同的错误。脚本启动即清除旧阶段目录，重试前应分开保存日志和产物摘要。
- 上游 `README.md` 给出 x86-64 Linux、AVX2、日常 16 GiB 内存和约 10 GB 磁盘的条件，自举参考配置 12 核、32 GiB、4–6 小时。当前配额 2 核、8 GiB，整个工作盘 7.9 GiB。无法由参考耗时外推本机工期。
- `compiler/cli/src/arguments.rt:37–83` 区分无证明构建、增量模式和试验性检查。Rust 编译器接受同源代码仅验证参考路径。Rattle 的 `--unproved` 也无安全保证。需保存 Bazel 规则中跳过的模块、外部依赖及公理清单。
- [后端定理](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/compiler/backend/refinement/README.md) 从 MIR 到假设的 x86-64 Linux 执行模型，依赖前端正确性、无外部代码等条件，不保证实时性。建议把状态更新写成无 IO 的纯函数，先证明索引、有限范围内的整数更新和旧请求拒绝条件，再独立测量实际输出、内存及延迟。

## R1 发现与可复现改进

[steps.sh](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/bootstrap/steps.sh#L132-L201) 的 `compile_with_antt` 按 /proc/meminfo 与 nproc 估算任务数，允许 JOBS 覆盖。后续 `compile` 为每个 crate 派发后台任务，`optimize` 按 nproc 限制优化并发。这两处均未沿用 JOBS=1。故在小内存容器里仅设置该变量仍可能同时启动多个编译进程。

[独立补丁](phase1-rattle/jobs.patch) 仅在 JOBS 恰为 1 时串行化上述两处，其他取值沿用原逻辑。未改动上游基线。用 Bash 5、GNU patch，在本仓库根目录运行以下命令，参数指向可信的上游固定版本根目录。

```sh
bash docs/phase1-rattle/replay.sh /workspace/review-rattle
```

[回放程序](phase1-rattle/replay.sh) 直接加载原版和临时打补丁版的 shell 函数，固定 4 个 crate，以 30 ms 等待替代每次编译调用。单次[原始记录](phase1-rattle/trace.txt)前 3 行为汇总，随后原版和修改版各 56 行开始与结束事件。两版均发出相同的 28 个任务（比较名称、种类和次数）。观察到的并发峰值由 3 降到 1，墙钟由 0.387279 s 升到 0.901161 s。调度时序随系统负载变化。已检查补丁能应用。该回归只测脚本调度，未测真实峰值内存、编译产物或证明，不限制 Cargo 和单个进程内线程。正式采用前应在资源充足环境对照原版与补丁版的两轮 O3 目录、样例输出、证明、峰值内存和总耗时。

## 能力与反例

| 方向 | 固定版本证据 | 针对本项目的判定与下一项检查 |
|---|---|---|
| R2 数值 | `docs/REFERENCE.md:403–413`，`tests/programs/quadratic/roots/proofs/NoNan.antt` | 普通方言对部分算术生成证明义务。泛型加法、sum、mul_add 仍可能产生 NaN。单独检查非有限值和逐步误差。另测负数除法与定点截断导致的虚假相消。 |
| R3 批量 | `tests/first_programs/matrix_product/src/main.rt`，`docs/GUIDE.md:262` | 有嵌套 Vec 三重循环示例和最多 64 道的 Simd。整数向量普通运算会回绕。保持标量与向量的溢出策略一致后比较逐点结果、尾部处理及吞吐。 |
| R4 持续计算 | `docs/REFERENCE.md:192,497–503` | canceled 可约束中途丢弃，total 对异步函数只保证单次 poll 结束。反例是永远 Pending。需独立记录取消后的迟到结果和饥饿。 |
| R5、R6 训练与 GPU | 在上游根执行 `rg -in -e cuda -e autograd -e tensor -e autodiff rattle/{library,compiler} -g '*.rt'`未命中 | 搜索范围有限，尚无可依赖的原生接口证据。先在 CPU 对单步手写梯度做中心差分校验。将来若接外部核，单列传输、同步与数值误差。 |
| R7 契约 | `docs/GUIDE.md:87–97`，`compiler/proving/statements/README.md` | requires 依靠调用方证明。让输入解析器先检查范围，别用仅在返回时成立的 ensures 推断响应必会到达。 |
| R8 中文 | [Tokens.antt 第 328–349 行](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/compiler/syntax/specs/Tokens.antt#L328-L349)，同文件第 150 行 | 普通裸词按 ASCII 字母、数字、下划线识别，连续高位字节进入 Unknown。中文标识符与中文字符串须分测。先保留中文原句和 ASCII 事件编号，拒绝未指定优先级的同刻冲突；扩展词法时需要一起更新 AnTT 规则、宏处理与证明。 |

### 独立复跑

在另一份固定提交检出中[再跑一次](phase1-rattle/recheck.txt)，调用集合仍相同，原版峰值 4，补丁版 1，分别耗时 0.440350 和 0.916886 秒。原版两轮峰值不同，说明调度与负载会影响观测。两次都仅为模拟任务。
