P1/R1/R2/R8 · 2027-01-02 UTC · anthropics/rattle@3237c1496bb7566637d2bacf51c67d8c984d4e56 · 云端 Debian 13 x86-64 AVX2

## 资源与执行范围

启动时 nproc=3，cgroup v2 cpu.max 为 200000/100000，即 2 核配额。memory.max 为 8589934592 字节，未启用交换空间。df -h /workspace 显示总量 7.9 GiB、可用 7.5 GiB。未发现 /dev/nvidia*、/dev/dri、/dev/kfd 或 nvidia-smi。网络策略为 unrestricted，Git HTTPS 可读取项目和上游，arXiv 首页返回 HTTP 200。ulimit -t 为 unlimited，平台未报告任务总墙钟上限。该结果不承诺会话可无限运行。

[工具链日志](toolchain/RATTLE.md) · [编译器限制和独立补丁](../../docs/phase1-rattle.md) · [预检结果](README.md)

## 复现

从本目录执行。先按工具链记录安装固定 Rust 版本、Bazel 及上游。输出目录必须是新路径。Python 3.10 以上，无第三方包。

```bash
export RUSTUP_HOME=/workspace/rt-rustup CARGO_HOME=/workspace/rt-cargo PATH=/workspace/rt-cargo/bin:$PATH
bash replay.sh /workspace/p1-check
for f in raw.csv readout.csv edit.csv; do cmp "results/$f" "/workspace/p1-check/$f" || exit 1; done
python3 regression.py
bash native.sh /workspace /workspace/p1-analysis --nobuild
bash native.sh /workspace /workspace/p1-native
```

[脉冲](pulse/src/main.rt)与[改口](edit/src/main.rt)的首行选择上游支持的 Rust 方言。最初考虑 .rs 文件，最终使用 .rt 显式标注方言，便于后续加入契约。脚本仅移除这一行交给 [rustc](results/compiler.txt)，启用溢出检查及 panic=abort。未替换算法或运行中调用其他语言。独立 Python 只负责计分和验证。临时路径无法覆盖 Rattle 的解析、借用、溢出语义、库与后端。待完成原生自举，用 native.sh 运行两个目标，逐文件比较 CSV 后以原生为主。

预期所有分量完全一致，日期在部分改口时保留。实测匹配，重复运行 CSV 完全相同。[负测](results/negative.txt)分别注入缺行、重复、末行一个定点单位的误差和错误日期，均被拒绝。最初缺行触发 KeyError，回归脚本预期 AssertionError，已增加缺键显式检查，未改数据。调度补丁仅在独立模拟中运行，本次预检使用未修改的上游。

[Bazel 分析](results/bazel-analysis.log)识别两个目标，配置 8299 个目标，执行动作数为 0。该步骤不检查 .rt 内容。

[原生构建](results/bazel-build.log)在上游 bootstrapped 规则处报告缺少 build/rattle，尚未进入源码编译。GitHub Releases 接口此次返回空列表。上游 [AnTT 参考编译路径](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/reference/stage0/README.md)单是解析 std 名称也标明需 17 GB，超过本机上限。未对本项目的程序完成形式证明。

R8 追加五条受控短语后用同一 replay.sh 复跑。三份 CSV 与提交 f7e0edf 的直接字段版一致。无效短语、字段冲突和同刻返回的断言由 rustc 路径执行。Bazel 分析和构建失败日志来自追加短语前，未声明原生语言支持中文标识符。
