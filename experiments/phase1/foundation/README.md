# 云端实验使用的 Rattle 编译器

P1 双脉冲程序使用 **Rattle Foundation 0.1.0** 的 Linux 预编译包。Rattle 由 [Anthropic](https://github.com/anthropics/rattle) 开源，[Rattle Foundation](https://github.com/rattle-foundation/rattle) 是独立维护的社区分支。本次运行直接使用社区发布的二进制文件，无需加入社区或从源码自举。

| 核对项 | 实际使用的版本 |
|---|---|
| 发布页 | [rattle-foundation/rattle · v0.1.0](https://github.com/rattle-foundation/rattle/releases/tag/v0.1.0) |
| 下载文件 | [rattle-x86_64-linux.tar.xz](https://github.com/rattle-foundation/rattle/releases/download/v0.1.0/rattle-x86_64-linux.tar.xz) |
| 源码提交 | [df87be9e853fe0140a8286f93207a58004025fd7](https://github.com/rattle-foundation/rattle/commit/df87be9e853fe0140a8286f93207a58004025fd7) |
| 目标平台 | Linux x86-64，AVX2 |
| 原生编译器 | `rattle 0.1.0` |
| 构建工具 | `cargo-rattle 0.1.0+df87be9e853f` |
| 压缩包 SHA-256 | `0c0d88eb9463ae985c1b6c8ad1cec70fd7b8b2e40870dc09d3365bae72830979` |
| 解包后 rattle SHA-256 | `fc861dd87d1caeae2048624b9422badc79258115c4b8a71292e6150e0cd8a3fd` |

已核对 Git 标签、包内 VERSION、BUILD-INFO.md 及[云端版本输出](version.txt)。哈希用于确认文件一致性，未独立重建发行包或审计编译器安全性。

## 复现双脉冲

从仓库根目录运行以下命令，参数指向新的云端目录。需要 Bash、curl、xz、GNU tar、sha256sum、bubblewrap 和 Python 3.11 以上。

```bash
bash experiments/phase1/foundation/check.sh /workspace/rt-new
```

[脚本](check.sh)固定下载上述版本，校验压缩包和解包后的工具，再在断网环境中编译[原始程序](../pulse/src/main.rt)。本次云端安装目录为 `/workspace/foundation/sdk`。复用该目录时可从仓库根目录核对版本和文件。

```bash
bash experiments/phase1/foundation/run.sh /workspace/foundation rattle --version
(cd /workspace/foundation/sdk && sha256sum -c -) < experiments/phase1/foundation/sdk.sha256
```

[原生运行](native.log)的 864 条状态记录和读出结果均与参考 CSV 逐字节相同。受磁盘限制，解包时跳过了 prove 目录，未对程序做形式化证明。此前的 [Anthropic 原版自举尝试和独立 AnTT 命题](../toolchain/RATTLE.md)以及 [rustc 预检](../RATTLE.md)分别保留，便于对照。
