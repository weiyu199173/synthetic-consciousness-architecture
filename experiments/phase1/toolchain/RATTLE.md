R1/R7 · 2027-01-02 · anthropics/rattle@3237c1496bb7566637d2bacf51c67d8c984d4e56 · 云端 Debian 13 x86_64 AVX2，CPU 配额 2 核、内存上限 8 GiB，无交换空间

双脉冲使用的预编译器及下载地址见[社区版记录](../foundation/README.md)。本页保留 Anthropic 原版工具链研究。

## 复现本次检查

在空的云端工作目录中检出上游；以下脚本从本目录依次运行。默认工作根目录为 /workspace，允许传入其他绝对路径。安装脚本面向新目录，会在该目录中写入下载文件、独立 Rust 环境和构建产物。

```bash
base=/workspace
git init "$base/rattle"
git -C "$base/rattle" fetch --depth 1 https://github.com/anthropics/rattle.git 3237c1496bb7566637d2bacf51c67d8c984d4e56
git -C "$base/rattle" checkout --detach FETCH_HEAD
bash install-rust.sh "$base"
bash bazel.sh "$base"
bash smoke.sh "$base"
bash stage0.sh "$base"
bash proof.sh "$base"
bash negative.sh "$base"
```

- [安装日志](install-rust.log)记录 AnTT 指定的 nightly-2026-08-15、musl 目标和 Cargo。rustup-init 取自动态地址，本次 SHA256 为 `dd881cd289f588cae10e098b675fe77e2dc66cba7246a2ef2381f33a0f363c13`。脚本按发布方在线清单校验，后续安装器可能更新。[Bazel](bazel.log) 使用 .bazelversion 中的 9.3.1，直接取官方二进制，只验证版本。
- [方言样例](smoke.log)使用 rustc 2024 版语义、溢出检查和 panic=abort 编译上游 compound_assignments，四个测试函数运行无断言失败。这只验证 Rust 参考路径。Rattle 前端、标准库、二进制与证明均未在此步骤验证。
- [首次构建失败](stage0-parallel.log)发生在安装脚本仍补装 clippy 时并行启动 Stage 0，两个 rustup 进程争用 cargo-clippy。复现方式为在安装脚本最后一行运行期间启动 stage0.sh。串行重试避免冲突，见[重试日志](stage0.log)。此处没有修改上游源码。Stage 0 调用上游 build_antt，将 release 配置调整为不启用 LTO、16 个代码生成单元、优化级别 0，保留上游溢出检查。未测与默认构建的性能差异。低优化增加递归栈风险，不适合直接据此推断完整自举性能。

## 后续自举

[上游说明](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/README.md#building-from-source)给出的自举参考为 12 核、32 GiB、4–6 小时，常规使用约 10 GB 磁盘和 16 GiB 内存。本机容量低于该范围。未启动阶段 1–5，尚不能断定一定发生内存不足。换至资源充足的云端后在干净源码副本按上游默认优化执行以下命令。bootstrap.sh 会清理该副本中的旧阶段产物。

```bash
export RUSTUP_HOME=$base/rt-rustup CARGO_HOME=$base/rt-cargo PATH=$base/rt-cargo/bin:$PATH
cd "$base/rattle/rattle"
./bootstrap.sh
echo hello | "$base/bazel-9.3.1-linux-x86_64" run //tests/programs/cat
```

阶段 4 与 5 比较通过、cat 回显 hello 后，再用 Rattle 对同源输入重跑，比较每一步状态、输出及退出码，独立记录证明情况。上游 bootstrap/steps.sh 中 compile_with_antt 按 /proc/meminfo 与 nproc 估算并行数，未直接读取 cgroup v2 限额。建议容器运行时按实际配额显式设置 JOBS，并预留内存给系统及其他进程。仅限制并行度不能保证单任务内存足够。

## 碰撞契约

[独立 AnTT 命题](src/Lib.antt)对任意状态类型 S、读出类型 Y 和确定函数 readout，给定从 a 到 b 的相等路径 p，逐点应用 readout，得到 readout(a) 和 readout(b) 的相等路径。若两段历史要求不同标签，完全相同的可见状态就无法让同一个确定读出同时答对。局部值相同不能推出完整状态相同。此命题不判断某个实现是否确实发生碰撞，不覆盖数值误差、模型训练或 Rattle 可执行文件。

[正例脚本](proof.sh)使用无缓存检查和独立打印。[负例脚本](negative.sh)把证明项替换为固定取 a 的路径，预期在第二个端点被拒绝。负例使用独立临时工程，避免污染正例。

实测 Stage 0 的 AnTT 可执行文件编译完成，用时 4 分 37 秒。只完成该工具的构建，未执行后续生成编译器源码的步骤。[正例](proof.log)接受 2 个声明、0 个空洞，已打印展开后的类型和证明项。[负例](negative.log)在端点 1 报 BoundaryMismatch，退出码 1，符合预期。使用 AnTT 默认快速内核，未以慢内核二次核验。

主智能体复核时，原脚本的 print 在第二次运行时提示复用了缓存，check 已指定 --no-cache。将 print 也设为 --no-cache 后再次[复核](recheck.log)，结果一致。[负测复跑](recheck-negative.log)也得到相同端点错误。
